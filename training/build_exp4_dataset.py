#!/usr/bin/env python3
"""
Experimento 4: builder del dataset de entrenamiento a partir de la
recoleccion por escenarios (run_exp4_collect.py).

UNA MUESTRA POR ESCENARIO (Fermi es estacionario: cada escenario es una foto
en equilibrio). Por flujo:
  - traffic/packets: MEDIDOS en la ventana de medicion (no los nominales).
  - label_delay: retardo medio medido (media ponderada por paquetes de las
    ventanas dentro de la zona de medicion).
  - camino: la ultima decision del controlador para el par de switches con
    ts <= fin del escenario; el camino incluye los ENLACES DE ACCESO
    (h_src->s_src y s_dst->h_dst), para que la convergencia de flujos en el
    acceso del destino sea visible al modelo (leccion del Exp. 3: sin esto,
    un cuello en el acceso es congestion invisible).

Particion 70/15/15 POR ESCENARIO (evita fuga entre train y test); el reparto
se guarda en split_manifest.json para poder entrenar con subconjuntos
(curva de aprendizaje).

Uso (en el servidor, env routenet310):
  python build_exp4_dataset.py --collect-dir ~/exp4-build \
    --decisions ~/routenet-fermi-controller/datasets/exp4-collect/controller_decisions.jsonl \
    --out ~/fermi_data --name mininet_fermi_exp4
"""
import argparse
import json
import os
import random
import sys
from collections import defaultdict

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from build_fermi_dataset import build_sample  # noqa: E402

import tensorflow as tf  # noqa: E402

# Techo fisico del retardo (s): ~8 saltos x 10ms de buffer tbf + margen. Por
# encima = artefacto de saturacion de CPU (ver Hallazgo 9). Ventanas mas altas
# se descartan antes de estimar la etiqueta del flujo.
CEIL_S = float(os.environ.get("EXP4_DELAY_CEIL_S", "0.12"))
MIN_CLEAN_WINS = int(os.environ.get("EXP4_MIN_CLEAN_WINS", "5"))


def load_decisions(path):
    """pair(src_sw,dst_sw) -> lista ordenada [(ts, path)]. Indexa forward y
    reverse (el controlador instala bidireccional). Acepta el formato completo
    del controlador (forward_path/reverse_path) y el slim (fp/rp)."""
    idx = defaultdict(list)
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            ts = d.get("timestamp") or d.get("ts") or 0
            for key in ("forward_path", "reverse_path", "fp", "rp"):
                p = d.get(key)
                if p and len(p) >= 1:
                    idx[(p[0], p[-1])].append((ts, list(p)))
    for k in idx:
        idx[k].sort(key=lambda e: e[0])
    return idx


def stable_path(idx, pair, t_start, t_end):
    """Camino del par durante la ventana de medicion, o None si no hay
    decision o si la ruta CAMBIO dentro de la ventana (flujo contaminado:
    su etiqueta mezclaria dos rutas; se excluye)."""
    vigente = None
    for ts, p in idx.get(pair, []):
        if ts <= t_start:
            vigente = p
        elif ts <= t_end:
            if vigente is not None and p != vigente:
                return None            # cambio a mitad de la medicion
            vigente = p
        else:
            break
    return vigente


def scenario_flows(esc, probe_dir):
    """fid -> (bits_ps, pkts_ps, delay_s, jitter_s) medidos en la zona de
    medicion; None si el flujo no tiene ventanas validas."""
    w_ini = int(esc["warmup_s"])                     # ventanas de 1 s
    w_fin = int(esc["warmup_s"] + (esc["t_meas_end"] - esc["t_meas_start"]))
    per_flow = defaultdict(list)
    if not os.path.isdir(probe_dir):
        return {}
    for fn in os.listdir(probe_dir):
        if not fn.endswith(".jsonl"):
            continue
        with open(os.path.join(probe_dir, fn), encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if w_ini <= int(r["window"]) < w_fin and r["n_pkts"] > 0:
                    per_flow[r["flow_id"]].append(r)
    agg = {}
    span = float(w_fin - w_ini)
    for fid, recs in per_flow.items():
        pkts = sum(r["n_pkts"] for r in recs)
        bits = sum(r["bytes"] * 8.0 for r in recs)
        # LIMPIEZA DE ETIQUETAS (Hallazgo 9): bajo alta carga, la CPU de la
        # maquina de emulacion se satura y los procesos de sonda se planifican
        # tarde -> los timestamps se disparan y el owd medido llega a SEGUNDOS
        # (imposible con buffers de 10ms/salto). Esos picos son artefactos de
        # medicion, no retardo de red. Dos defensas:
        #  1. descartar ventanas por encima del techo fisico (CEIL_S).
        #  2. usar la MEDIANA de las ventanas limpias (robusta a los picos que
        #     sobreviven), no la media ponderada (que un pico domina).
        clean = [r for r in recs if r["delay_avg"] <= CEIL_S]
        if len(clean) < MIN_CLEAN_WINS:
            continue  # flujo sin suficientes ventanas fiables -> se descarta
        d_series = sorted(r["delay_avg"] for r in clean)
        j_series = sorted(r["jitter_avg"] for r in clean if r["jitter_avg"] <= CEIL_S)
        d_med = d_series[len(d_series) // 2]
        j_med = j_series[len(j_series) // 2] if j_series else 0.0
        agg[fid] = (bits / span, pkts / span, d_med, j_med)
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect-dir", required=True)
    ap.add_argument("--decisions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="mininet_fermi_exp4")
    ap.add_argument("--capacity-bps", type=float, default=1.0e8)
    ap.add_argument("--seed", type=int, default=4)
    args = ap.parse_args()

    escenarios = [json.loads(l) for l in
                  open(os.path.join(args.collect_dir, "scenarios.jsonl"), encoding="utf-8")
                  if l.strip()]
    idx = load_decisions(args.decisions)
    print(f"escenarios: {len(escenarios)} | pares con decision: {len(idx)}")

    samples, meta = [], []
    sin_camino = sin_datos = 0
    for esc in escenarios:
        probe_dir = os.path.join(args.collect_dir, "probe_logs", f"esc_{esc['k']:03d}")
        agg = scenario_flows(esc, probe_dir)
        flow_links, agg_ok = {}, {}
        for f in esc["flows"]:
            fid = f["flow_id"]
            if fid not in agg:
                sin_datos += 1
                continue
            # traffic/packets de ENTRADA = tasa OFRECIDA (nominal del manifest),
            # no la entregada: un enlace sobresuscrito entrega <=capacidad por
            # definicion, asi que con tasas entregadas el modelo ve load~0.99
            # identico para saturado-con-cola y lleno-sin-cola (entradas
            # iguales, etiquetas opuestas -> inaprendible). La tasa ofrecida es
            # ademas la semantica de AvgBw en el paper (generador de trafico).
            _bits_meas, _pkts_meas, d_med, j_med = agg[fid]
            agg[fid] = (float(f["rate_bps"]), float(f["pps"]), d_med, j_med)
            s_src, s_dst = "s" + f["src"][1:], "s" + f["dst"][1:]
            sw_path = stable_path(idx, (s_src, s_dst),
                                  esc["t_meas_start"], esc["t_meas_end"])
            if not sw_path or sw_path[0] != s_src or sw_path[-1] != s_dst:
                sin_camino += 1
                continue
            # camino completo con enlaces de acceso
            full = [f["src"]] + sw_path + [f["dst"]]
            flow_links[fid] = list(zip(full, full[1:]))
            agg_ok[fid] = agg[fid]
        if len(agg_ok) < 3:
            continue
        fids = sorted(agg_ok)
        samples.append(build_sample(fids, flow_links, agg_ok, {}, args.capacity_bps))
        meta.append({"k": esc["k"], "intensidad": esc["intensidad"],
                     "n_flows": len(fids)})

    print(f"muestras: {len(samples)} | flujos sin datos: {sin_datos} | "
          f"sin camino: {sin_camino}")

    orden = list(range(len(samples)))
    random.Random(args.seed).shuffle(orden)
    n = len(orden)
    n_tr, n_val = int(n * 0.7), int(n * 0.15)
    splits = {"training": orden[:n_tr],
              "validation": orden[n_tr:n_tr + n_val],
              "test": orden[n_tr + n_val:]}
    base = os.path.join(args.out, args.name)
    os.makedirs(base, exist_ok=True)
    for part, idxs in splits.items():
        items = [samples[i] for i in idxs]
        if not items:
            continue
        # NO usar from_generator: Dataset.save sobre un dataset con generador
        # se DEADLOCKEA en TF 2.10 (hilo del py_function + GIL; observado 8 h
        # dormido con 30 s de CPU). Concatenar from_tensors evita hilos.
        ds = tf.data.Dataset.from_tensors(items[0])
        for x in items[1:]:
            ds = ds.concatenate(tf.data.Dataset.from_tensors(x))
        tf.data.Dataset.save(ds, os.path.join(base, part), compression="GZIP")
        print(f"guardada particion {part}: {len(items)} muestras", flush=True)
    with open(os.path.join(base, "split_manifest.json"), "w", encoding="utf-8") as fh:
        json.dump({part: [meta[i] for i in idxs] for part, idxs in splits.items()},
                  fh, indent=2)
    print(json.dumps({p: len(i) for p, i in splits.items()}, indent=2))
    print("out:", base)


if __name__ == "__main__":
    main()
