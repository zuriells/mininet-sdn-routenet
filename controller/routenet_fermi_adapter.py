#!/usr/bin/env python3
"""
Adaptador de inferencia online para RouteNet-Fermi (BNN-UPC).

Usa los delay_model.py / jitter_model.py OFICIALES sin modificar: para cada
camino candidato arma una muestra de UN flujo que recorre L enlaces (una cola
FIFO por enlace, como OVS/Linux) con el formato exacto de RouteNet_Fermi.call().

Interfaz esperada por el controlador (MandatoryRouteNetFermiRuntime):
    class RouteNetFermiAdapter:
        def __init__(self, repo_path, model_path, logger): ...
        def predict_path_metrics(self, payload) -> {"D","J","Q","B","T"}

Variables de entorno:
  ROUTENET_FERMI_DELAY_CKPT_DIR   dir de checkpoints de delay (rel. al repo)
                                  default: scalability/delay/ckpt_dir (paper)
  ROUTENET_FERMI_DELAY_CKPT       checkpoint concreto (default: mejor del dir)
  ROUTENET_FERMI_DELAY_ZSCORES    pkl de z-scores propios (vacio = los del paper)
  ROUTENET_FERMI_JITTER_*         idem para jitter
  ROUTENET_FERMI_UNITS            'ms' (default) o 'us': escala de D/J
  ROUTENET_FERMI_WARMUP_HOPS      trazas precompiladas 1..N saltos (default 8)
  ROUTENET_FERMI_DEBUG_TRACE      ruta jsonl: si se define, registra por cada
                                  predict_path_metrics la entrada exacta que
                                  se le arma al modelo (capacidades, trafico,
                                  saltos) y el D/J devuelto. Para verificar
                                  que la construccion del hipergrafo es
                                  correcta (Experimento 1, ver experimentos.tex).

Nota sobre propagacion: los checkpoints *_prop se entrenan con la propagacion
estatica del acceso inet RESTADA del target; aqui NO se suma de vuelta (es
constante entre caminos candidatos del mismo flujo: no cambia cual gana).
"""

import json
import os
import re
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import pickle

import numpy as np
import tensorflow as tf

tf.get_logger().setLevel("ERROR")

_DELAY_DIR = os.environ.get("ROUTENET_FERMI_DELAY_CKPT_DIR", "scalability/delay/ckpt_dir")
_DELAY_CKPT = os.environ.get("ROUTENET_FERMI_DELAY_CKPT", "")
_DELAY_Z = os.environ.get("ROUTENET_FERMI_DELAY_ZSCORES", "")
_JITTER_DIR = os.environ.get("ROUTENET_FERMI_JITTER_CKPT_DIR", "scalability/jitter/ckpt_dir")
_JITTER_CKPT = os.environ.get("ROUTENET_FERMI_JITTER_CKPT", "")
_JITTER_Z = os.environ.get("ROUTENET_FERMI_JITTER_ZSCORES", "")
_UNITS = os.environ.get("ROUTENET_FERMI_UNITS", "ms").strip().lower()

_PKT_SIZE_BITS = float(os.environ.get("ROUTENET_FERMI_PKT_SIZE_BITS", "12000.0"))
_FIFO_POLICY = 3           # POLICIES = ['WFQ','SP','DRR','FIFO']
_DETERMINISTIC_T = 1       # CBR
_QUEUE_SIZE_BITS = 1.0e6   # tbf 100 Mbps x 10 ms
_PROBE_BPS = float(os.environ.get("ROUTENET_FERMI_PROBE_BPS", "500000"))  # sonda candidata
_DEBUG_TRACE_PATH = os.environ.get("ROUTENET_FERMI_DEBUG_TRACE", "").strip()
_debug_fh = open(_DEBUG_TRACE_PATH, "a", encoding="utf-8") if _DEBUG_TRACE_PATH else None


def _best_checkpoint(ckpt_dir):
    """Menor val_loss segun el sufijo del nombre epoca-valloss."""
    best, best_score = None, float("inf")
    for name in os.listdir(ckpt_dir):
        if not name.endswith(".index"):
            continue
        stem = name[:-len(".index")]
        m = re.search(r"-(\d+(?:\.\d+)?)$", stem)
        if not m:
            continue
        score = float(m.group(1))
        if score < best_score:
            best, best_score = stem, score
    if best is None:
        raise RuntimeError(f"Sin checkpoints en {ckpt_dir}")
    return best


class RouteNetFermiAdapter:
    def __init__(self, repo_path, model_path, logger):
        self.logger = logger
        self.repo_path = repo_path
        if not os.path.isdir(repo_path):
            raise RuntimeError(f"Repo RouteNet-Fermi invalido: {repo_path}")
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)

        from delay_model import RouteNet_Fermi as DelayModel      # noqa: E402
        from jitter_model import RouteNet_Fermi as JitterModel    # noqa: E402

        self.delay_model, d_ckpt = self._load(DelayModel, _DELAY_DIR, _DELAY_CKPT, _DELAY_Z)
        self.jitter_model, j_ckpt = self._load(JitterModel, _JITTER_DIR, _JITTER_CKPT, _JITTER_Z)
        self.logger.info("RouteNet-Fermi cargado (delay=%s, jitter=%s)", d_ckpt, j_ckpt)
        print(f"[RouteNet-Fermi] modelos cargados (delay={d_ckpt}, jitter={j_ckpt}, "
              f"units={_UNITS})", flush=True)
        self._warmup(int(os.environ.get("ROUTENET_FERMI_WARMUP_HOPS", "8")))

    def _load(self, cls, ckpt_dir_rel, ckpt_name, zscores_path):
        model = cls()
        if zscores_path:
            with open(os.path.join(self.repo_path, zscores_path)
                      if not os.path.isabs(zscores_path) else zscores_path, "rb") as fh:
                model.z_score = pickle.load(fh)
        ckpt_dir = os.path.join(self.repo_path, ckpt_dir_rel)
        name = ckpt_name or _best_checkpoint(ckpt_dir)
        model.load_weights(os.path.join(ckpt_dir, name)).expect_partial()
        return model, name

    def _warmup(self, max_hops):
        """Cada nº de saltos nuevo dispara un retrace de TF (~6 s); se paga aqui
        y no en el primer flujo en vivo de esa longitud."""
        for hops in range(1, max_hops + 1):
            try:
                sample = self._build_sample([1.0e8] * hops, 1.0e6, 1.0e6 / _PKT_SIZE_BITS)
                self.delay_model(sample, training=False)
                self.jitter_model(sample, training=False)
            except Exception as exc:
                self.logger.warning("warmup fermi L=%s fallo: %r", hops, exc)
        print(f"[RouteNet-Fermi] warm-up completo (1..{max_hops} saltos)", flush=True)

    @staticmethod
    def _build_sample(capacities_bps, traffic_bps, pkt_rate, bg_traffic_bps=None):
        """Muestra Fermi para el flujo candidato + carga de fondo POR ENLACE.

        Hallazgo 10: la versión anterior metía UN flujo con el throughput
        PROMEDIADO sobre todos los enlaces -> un enlace saturado (100Mbps) y un
        acceso vacío (0) se promediaban a 50 y la congestión se diluía. Como
        Fermi calcula la carga por enlace (Σ tráfico de flujos que lo cruzan /
        capacidad), la forma correcta --- y la misma con que se entrenó, con la
        matriz de flujos completa --- es añadir un flujo de FONDO por enlace,
        dimensionado por el tráfico medido en ESE enlace. Así la carga de cada
        enlace refleja su congestión real.

        bg_traffic_bps: lista de L valores (bps de fondo por enlace). Si es
        None, comportamiento anterior (sin fondo).
        """
        L = len(capacities_bps)
        f32 = lambda v: tf.constant(v, tf.float32)  # noqa: E731
        i32 = lambda v: tf.constant(v, tf.int32)    # noqa: E731
        bg = list(bg_traffic_bps) if bg_traffic_bps is not None else [0.0] * L
        # Flujo 0 = candidato (recorre los L enlaces). Flujos 1..L = fondo, cada
        # uno cruza SOLO su enlace, con el tráfico medido ahí.
        traffic = [[traffic_bps]] + [[max(0.0, b)] for b in bg]
        packets = [[pkt_rate]] + [[max(1.0, b) / _PKT_SIZE_BITS] for b in bg]
        F = 1 + L
        zeros = [[0.0]] * F
        length = [L] + [1] * L
        link_to_path = [list(range(L))] + [[i] for i in range(L)]
        queue_to_path = [list(range(L))] + [[i] for i in range(L)]
        # por enlace i: lo cruzan el candidato (flujo 0, posición i) y el fondo
        # i (flujo 1+i, posición 0)
        path_to_link = [[[0, i], [1 + i, 0]] for i in range(L)]
        path_to_queue = [[[0, i], [1 + i, 0]] for i in range(L)]
        return {
            "traffic": f32(traffic),
            "packets": f32(packets),
            "length": i32(length),
            "model": i32([_DETERMINISTIC_T] * F),
            "eq_lambda": f32(traffic),
            "avg_pkts_lambda": f32(packets),
            "exp_max_factor": f32(zeros),
            "pkts_lambda_on": f32(zeros),
            "avg_t_off": f32(zeros),
            "avg_t_on": f32(zeros),
            "ar_a": f32(zeros),
            "sigma": f32(zeros),
            "capacity": f32([[c] for c in capacities_bps]),
            "policy": i32([_FIFO_POLICY] * L),
            "queue_size": f32([[_QUEUE_SIZE_BITS]] * L),
            "priority": i32([0] * L),
            "weight": f32([[0.0]] * L),
            "link_to_path": tf.ragged.constant(link_to_path, dtype=tf.int32),
            "queue_to_path": tf.ragged.constant(queue_to_path, dtype=tf.int32),
            "queue_to_link": tf.ragged.constant([[i] for i in range(L)], dtype=tf.int32),
            "path_to_link": tf.ragged.constant(path_to_link, ragged_rank=1, dtype=tf.int32),
            "path_to_queue": tf.ragged.constant(path_to_queue, ragged_rank=1, dtype=tf.int32),
        }

    def predict_path_metrics(self, payload):
        telemetry = payload.get("telemetry", [])
        n_links = len(telemetry)
        if n_links == 0:
            return {"D": 0.0, "J": 0.0, "Q": 0.0, "B": 1000.0, "T": 0.0}

        capacities_bps = [max(1.0, float(link.get("capacity", 1000.0)) * 1e6) for link in telemetry]
        throughputs = [float(link.get("T", 0.0)) for link in telemetry]
        queues = [float(link.get("Q", 0.0)) for link in telemetry]
        free_bw = [float(link.get("B", 0.0)) for link in telemetry]

        # Carga de fondo POR ENLACE (Hallazgo 10): el tráfico real medido en
        # cada enlace, para que Fermi vea la congestión donde de verdad está y
        # no promediada. Se prefiere la utilización medida (satura correctamente
        # a ~1.0 en un enlace lleno); si no está, se cae al throughput.
        bg_traffic_bps = []
        for i, link in enumerate(telemetry):
            util = link.get("utilization")
            if util is None:
                bg = throughputs[i] * 1e6
            else:
                bg = float(util) * capacities_bps[i]
            bg_traffic_bps.append(bg)

        # El flujo candidato en sí aporta poco (es una sonda: "¿qué retardo
        # tendría un flujo que pase por aquí?"); la congestión la ponen los
        # flujos de fondo.
        traffic_bps = max(1.0, _PROBE_BPS)
        pkt_rate = traffic_bps / _PKT_SIZE_BITS

        fallback = False
        try:
            sample = self._build_sample(capacities_bps, traffic_bps, pkt_rate,
                                        bg_traffic_bps)
            delay_s = float(np.squeeze(self.delay_model(sample, training=False).numpy()).flatten()[0])
            jitter_s = float(np.squeeze(self.jitter_model(sample, training=False).numpy()).flatten()[0])
            unit_scale = 1e3 if _UNITS == "ms" else 1e6
            delay = 0.0 if not np.isfinite(delay_s) else max(0.0, min(100.0, delay_s * unit_scale))
            jitter = 0.0 if not np.isfinite(jitter_s) else max(0.0, min(20.0, jitter_s * unit_scale))
        except Exception as exc:
            self.logger.warning("Inferencia RouteNet-Fermi fallo (L=%s): %r; estimacion por saltos",
                                n_links, exc)
            delay = min(100.0, 5.0 * n_links)
            jitter = 0.0
            fallback = True

        if _debug_fh is not None:
            _debug_fh.write(json.dumps({
                "ts": time.time(),
                "n_links": n_links,
                "capacities_bps": capacities_bps,
                "bg_traffic_bps": bg_traffic_bps,
                "max_bg_mbps": max(bg_traffic_bps) / 1e6 if bg_traffic_bps else 0.0,
                "traffic_bps": traffic_bps,
                "pkt_rate": pkt_rate,
                "pkt_size_bits": _PKT_SIZE_BITS,
                "units": _UNITS,
                "delay": delay,
                "jitter": jitter,
                "fallback": fallback,
                "path": payload.get("path"),
            }) + "\n")
            _debug_fh.flush()

        return {
            "D": delay,
            "J": jitter,
            "Q": max(0.0, min(50.0, sum(queues) / n_links)),
            "B": max(0.0, min(1000.0, min(free_bw) if free_bw else 0.0)),
            "T": max(0.0, min(1000.0, sum(throughputs) / n_links)),
        }
