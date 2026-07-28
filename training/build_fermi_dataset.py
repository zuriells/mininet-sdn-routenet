#!/usr/bin/env python3
"""
Genera un dataset en el formato de RouteNet-Fermi (delay_model.py oficial, sin
modificar) a partir de las mismas fuentes que el pipeline anterior:

  1. Mediciones de la sonda UDP  (probe_logs/*.jsonl: delay/jitter por flujo y ventana)
  2. Decisiones del controlador  (controller_decisions.jsonl: caminos switch a switch)
  3. meta/host_switch.json + meta/prop_delays.json

Diferencia clave con el formato Gauss: Fermi NO tiene ventanas temporales; cada
muestra es una foto estacionaria de la red. Aqui cada muestra agrega
--windows-per-sample ventanas de 1 s (default 1: una muestra por ventana).

Entidades por muestra (indices locales a la muestra):
  paths  = flujos activos (con paquetes en la ventana)
  links  = enlaces dirigidos switch->switch que cruzan esos flujos
  queues = una cola FIFO por enlace (OVS/Linux: un qdisc por puerto)

La propagacion estatica (meta/prop_delays.json) se RESTA del target de delay
igual que en el pipeline anterior (la rama de delay de Fermi es colas +
transmision, sin entrada de propagacion) y se guarda en 'flow_prop_delay'.

Reusa la carga/resolucion de caminos de build_gauss_dataset.py (mismo dir o
--gauss-dir).
"""

import argparse
import json
import os
import sys
from collections import defaultdict

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import tensorflow as tf

_HERE = os.path.dirname(os.path.abspath(__file__))
for cand in (_HERE, os.path.join(os.path.dirname(_HERE), "gauss_training"),
             os.path.expanduser("~/gauss_training")):
    if os.path.isfile(os.path.join(cand, "build_gauss_dataset.py")):
        sys.path.insert(0, cand)
        break
from build_gauss_dataset import (  # noqa: E402
    load_measurements, load_paths, load_host_switch, resolve_flow_path,
    parse_flow_id, load_prop_delays,
)

FIFO_POLICY = 3          # POLICIES = ['WFQ','SP','DRR','FIFO'] en el repo oficial
DETERMINISTIC_T = 1      # TimeDist de datanetAPI: sondas CBR (inter-paquete fijo)
QUEUE_SIZE_BITS = 1.0e6  # tbf: rate 100 Mbps x latency 10 ms = 1e6 bits de buffer
MIN_LABEL = 1e-6         # el generador oficial descarta y<=0; acotamos por debajo


def build_sample(fids, flow_links, agg, prop_delays, capacity_bps):
    """Una muestra Fermi: dict de entrada + labels. agg: fid -> (bits, pkts,
    delay_avg, jitter_avg) agregados de la(s) ventana(s)."""
    # indexado local de enlaces (el orden de aparicion define el idx)
    link_id, links = {}, []
    per_path_links = []
    for fid in fids:
        seq = []
        for ab in flow_links[fid]:
            if ab not in link_id:
                link_id[ab] = len(links)
                links.append(ab)
            seq.append(link_id[ab])
        per_path_links.append(seq)
    n_links = len(links)

    traffic, packets, length, prop = [], [], [], []
    label_delay, label_jitter = [], []
    path_to_link = [[] for _ in range(n_links)]
    for pi, fid in enumerate(fids):
        bits, pkts, d_avg, j_avg = agg[fid]
        src, dst = parse_flow_id(fid)
        p = prop_delays.get(src, 0.0) + prop_delays.get(dst, 0.0)
        traffic.append([bits])            # bps (ventanas de 1 s)
        packets.append([pkts])            # pps
        length.append(len(per_path_links[pi]))
        prop.append([p])
        label_delay.append(max(MIN_LABEL, d_avg - p))
        label_jitter.append(max(MIN_LABEL, j_avg))
        for pos, l in enumerate(per_path_links[pi]):
            path_to_link[l].append([pi, pos])

    def ragged(rows, rank1=False):
        if rank1:
            return tf.ragged.constant(rows, ragged_rank=1, dtype=tf.int32)
        return tf.ragged.constant(rows, dtype=tf.int32)

    zeros = [[0.0]] * len(fids)
    x = {
        "traffic": tf.constant(traffic, tf.float32),
        "packets": tf.constant(packets, tf.float32),
        "length": tf.constant(length, tf.int32),
        "model": tf.constant([DETERMINISTIC_T] * len(fids), tf.int32),
        "eq_lambda": tf.constant(traffic, tf.float32),      # CBR: tasa media
        "avg_pkts_lambda": tf.constant(packets, tf.float32),
        "exp_max_factor": tf.constant(zeros, tf.float32),
        "pkts_lambda_on": tf.constant(zeros, tf.float32),
        "avg_t_off": tf.constant(zeros, tf.float32),
        "avg_t_on": tf.constant(zeros, tf.float32),
        "ar_a": tf.constant(zeros, tf.float32),
        "sigma": tf.constant(zeros, tf.float32),
        # enlaces (bps) y colas (una FIFO por enlace)
        "capacity": tf.constant([[capacity_bps]] * n_links, tf.float32),
        "policy": tf.constant([FIFO_POLICY] * n_links, tf.int32),
        "queue_size": tf.constant([[QUEUE_SIZE_BITS]] * n_links, tf.float32),
        "priority": tf.constant([0] * n_links, tf.int32),
        "weight": tf.constant([[0.0]] * n_links, tf.float32),
        # mapeos (nota: en Fermi 'link_to_path' se indexa POR PATH)
        "link_to_path": ragged(per_path_links),
        "queue_to_path": ragged(per_path_links),          # cola i == enlace i
        "queue_to_link": ragged([[i] for i in range(n_links)]),
        "path_to_link": ragged(path_to_link, rank1=True),
        "path_to_queue": ragged(path_to_link, rank1=True),
        # extras (el modelo accede por clave; estos no los lee)
        "flow_prop_delay": tf.constant(prop, tf.float32),
        "label_delay": tf.constant(label_delay, tf.float32),
        "label_jitter": tf.constant(label_jitter, tf.float32),
    }
    return x


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--measurements", required=True)
    p.add_argument("--decisions", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--name", default="mininet_fermi")
    p.add_argument("--windows-per-sample", type=int, default=1, dest="wps",
                   help="ventanas de 1 s agregadas (media) por muestra estacionaria")
    p.add_argument("--link-capacity-bps", type=float, default=1.0e8,
                   dest="capacity_bps", help="capacidad de los enlaces tc (100 Mbps)")
    p.add_argument("--train-frac", type=float, default=0.7)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--host-switch", default=None)
    p.add_argument("--prop-delays", default=None)
    p.add_argument("--router-switch", default="s30")
    args = p.parse_args()

    flows = load_measurements(args.measurements)
    paths = load_paths(args.decisions)
    base_meas = args.measurements if os.path.isdir(args.measurements) else os.path.dirname(args.measurements)
    meta_dir = os.path.join(os.path.dirname(base_meas.rstrip("/")), "meta")
    hs_path = args.host_switch or os.path.join(meta_dir, "host_switch.json")
    host_switch = load_host_switch(args.decisions, hs_path if os.path.isfile(hs_path) else None)
    pd_path = args.prop_delays or os.path.join(meta_dir, "prop_delays.json")
    prop_delays = load_prop_delays(pd_path) if os.path.isfile(pd_path) else {}
    print(f"host->switch: {len(host_switch)} | propagacion: {prop_delays}")

    # caminos por flujo (secuencia de enlaces dirigidos (a,b))
    flow_links, skipped = {}, 0
    for fid in flows:
        src, dst = parse_flow_id(fid)
        sp = resolve_flow_path(src, dst, paths, host_switch, args.router_switch)
        if not sp or len(sp) < 2:
            skipped += 1
            continue
        flow_links[fid] = list(zip(sp, sp[1:]))

    # muestras: bloques consecutivos de wps ventanas
    all_wins = sorted({w for f in flows.values() for w in f})
    w_min, w_max = all_wins[0], all_wins[-1]
    samples = []
    start = w_min
    while start <= w_max:
        wins = range(start, start + args.wps)
        agg, fids = {}, []
        for fid in sorted(flow_links):
            recs = [flows[fid][w] for w in wins if w in flows[fid] and flows[fid][w]["n_pkts"] > 0]
            if not recs:
                continue
            n = len(recs)
            agg[fid] = (sum(r["bytes"] * 8.0 for r in recs) / (args.wps),
                        sum(r["n_pkts"] for r in recs) / float(args.wps),
                        sum(r["delay_avg"] for r in recs) / n,
                        sum(r["jitter_avg"] for r in recs) / n)
            fids.append(fid)
        if fids:
            samples.append(build_sample(fids, flow_links, agg, prop_delays,
                                        args.capacity_bps))
        start += args.wps

    n = len(samples)
    if not n:
        raise SystemExit("Sin muestras.")
    n_tr, n_val = int(n * args.train_frac), int(n * args.val_frac)
    base = os.path.join(args.out, args.name)
    parts = {"training": samples[:n_tr], "validation": samples[n_tr:n_tr + n_val],
             "test": samples[n_tr + n_val:]}
    for part, items in parts.items():
        if not items:
            continue
        def gen(items=items):
            for x in items:
                yield x
        spec = {k: tf.type_spec_from_value(v) for k, v in items[0].items()}
        ds = tf.data.Dataset.from_generator(gen, output_signature=spec)
        tf.data.Dataset.save(ds, os.path.join(base, part), compression="GZIP")

    print(json.dumps({
        "samples": n, "ventanas_por_muestra": args.wps,
        "flujos_con_camino": len(flow_links), "flujos_sin_camino": skipped,
        "particiones": {k: len(v) for k, v in parts.items()}, "out": base,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
