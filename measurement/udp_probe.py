#!/usr/bin/env python3
"""
Sonda UDP con timestamp para medir delay/jitter one-way en Mininet.

En Mininet todos los hosts comparten el reloj del kernel (CLOCK_REALTIME), así que
restar el timestamp de envío del de recepción da el one-way delay REAL por paquete.
La sonda agrega por (flujo, ventana temporal) los percentiles de delay y jitter, más
tráfico/paquetes/tamaño, que es exactamente el ground-truth y las features por
ventana que necesita RouteNet-Gauss.

Roles (stdlib pura, corre dentro del namespace de cada host):

  receiver  -> escucha UDP, calcula owd por paquete y al terminar escribe un jsonl
               con un registro por (flow_id, window): n_pkts, bytes y percentiles
               de delay/jitter.
  sender    -> emite paquetes UDP a tasa controlada, cada uno con (seq, send_ts) y
               el flow_id embebido.

El binning de ventanas usa un --epoch común (unix ts del arranque de la corrida)
para que todos los hosts caigan en las mismas ventanas.

Formato del payload: struct '!Qd' (seq uint64, send_ts float64) + flow_id utf-8,
rellenado con ceros hasta --pkt-size bytes.
"""

import argparse
import json
import os
import signal
import socket
import struct
import sys
import threading
import time

_HEADER = struct.Struct("!Qd")  # seq, send_ts
_HEADER_LEN = _HEADER.size


def _percentiles(values, pcts):
    """Percentiles tipo 'nearest-rank' sin numpy. values: lista de float."""
    if not values:
        return {p: 0.0 for p in pcts}
    s = sorted(values)
    n = len(s)
    out = {}
    for p in pcts:
        if n == 1:
            out[p] = s[0]
            continue
        rank = (p / 100.0) * (n - 1)
        lo = int(rank)
        hi = min(lo + 1, n - 1)
        frac = rank - lo
        out[p] = s[lo] * (1.0 - frac) + s[hi] * frac
    return out


# ----------------------------------------------------------------------------- receiver
def run_receiver(args):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
    sock.bind((args.bind, args.port))
    sock.settimeout(1.0)

    # buckets[(flow_id, window)] = {"owds": [...], "seqs": [...], "bytes": int}
    buckets = {}
    epoch = args.epoch
    win = args.window
    stop_at = time.time() + args.duration if args.duration > 0 else None
    running = {"v": True}

    def _stop(*_):
        running["v"] = False

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    while running["v"]:
        if stop_at is not None and time.time() > stop_at:
            break
        try:
            data, _ = sock.recvfrom(65535)
        except socket.timeout:
            continue
        recv_ts = time.time()
        if len(data) < _HEADER_LEN:
            continue
        seq, send_ts = _HEADER.unpack(data[:_HEADER_LEN])
        flow_id = data[_HEADER_LEN:].split(b"\x00", 1)[0].decode("utf-8", "replace")
        owd = recv_ts - send_ts
        window = int((send_ts - epoch) // win)
        if window < 0:
            window = 0
        key = (flow_id, window)
        b = buckets.get(key)
        if b is None:
            b = buckets[key] = {"owds": [], "seqs": [], "bytes": 0}
        b["owds"].append(owd)
        b["seqs"].append(seq)
        b["bytes"] += len(data)

    sock.close()
    _flush_receiver(buckets, args)


def _flush_receiver(buckets, args):
    pcts = [50, 90, 95, 99]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for (flow_id, window), b in sorted(buckets.items()):
            owds = b["owds"]
            n = len(owds)
            # jitter por paquete: |owd_i - owd_{i-1}| ordenando por seq (RFC3550-ish)
            order = sorted(range(n), key=lambda i: b["seqs"][i])
            jit = [abs(owds[order[i]] - owds[order[i - 1]]) for i in range(1, n)]
            d_pct = _percentiles(owds, pcts)
            j_pct = _percentiles(jit, pcts)
            rec = {
                "flow_id": flow_id,
                "window": window,
                "n_pkts": n,
                "bytes": b["bytes"],
                "delay_avg": sum(owds) / n if n else 0.0,
                "delay_p50": d_pct[50], "delay_p90": d_pct[90],
                "delay_p95": d_pct[95], "delay_p99": d_pct[99],
                "jitter_avg": (sum(jit) / len(jit)) if jit else 0.0,
                "jitter_p50": j_pct[50], "jitter_p90": j_pct[90],
                "jitter_p95": j_pct[95], "jitter_p99": j_pct[99],
            }
            fh.write(json.dumps(rec) + "\n")


# ------------------------------------------------------------------------------- sender
def _emit_flow(target, port, flow_id, pps, pkt_size, end_at):
    """Emite un flujo UDP (target, flow_id) a tasa pps hasta end_at (unix ts)."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 << 20)
    dst = (target, port)
    flow_bytes = flow_id.encode("utf-8")
    pad_len = max(0, pkt_size - _HEADER_LEN - len(flow_bytes))
    suffix = flow_bytes + (b"\x00" * pad_len)

    interval = 1.0 / pps if pps > 0 else 0.0
    seq = 0
    next_send = time.time()
    while time.time() < end_at:
        send_ts = time.time()
        pkt = _HEADER.pack(seq, send_ts) + suffix
        try:
            sock.sendto(pkt, dst)
        except OSError:
            pass
        seq += 1
        if interval > 0:
            next_send += interval
            sleep = next_send - time.time()
            if sleep > 0:
                time.sleep(sleep)
            else:
                next_send = time.time()
    sock.close()


def run_sender(args):
    end_at = time.time() + args.duration
    _emit_flow(args.target, args.port, args.flow_id, args.pps, args.pkt_size, end_at)


def run_multisender(args):
    """Emite VARIOS flujos desde un mismo host (un hilo por flujo). Evita lanzar
    un proceso por flujo: con ~400 flujos eso agotaria la RAM. --flows es una lista
    'target|flow_id;target|flow_id;...'. Todos comparten port/pps/pkt-size/duration."""
    end_at = time.time() + args.duration
    flows = []
    for spec in args.flows.split(";"):
        spec = spec.strip()
        if not spec:
            continue
        target, flow_id = spec.split("|", 1)
        flows.append((target, flow_id))
    threads = []
    for target, flow_id in flows:
        t = threading.Thread(
            target=_emit_flow,
            args=(target, args.port, flow_id, args.pps, args.pkt_size, end_at),
            daemon=True,
        )
        t.start()
        threads.append(t)
    for t in threads:
        t.join()


# --------------------------------------------------------------------------------- main
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="role", required=True)

    r = sub.add_parser("receiver", help="escucha y mide owd/jitter por ventana")
    r.add_argument("--bind", default="0.0.0.0")
    r.add_argument("--port", type=int, required=True)
    r.add_argument("--epoch", type=float, required=True, help="unix ts comun de inicio de la corrida")
    r.add_argument("--window", type=float, default=1.0, help="duracion de ventana en s")
    r.add_argument("--duration", type=float, default=0.0, help="0 = hasta SIGTERM")
    r.add_argument("--out", required=True, help="ruta del jsonl de salida")

    s = sub.add_parser("sender", help="emite paquetes UDP con timestamp")
    s.add_argument("--target", required=True)
    s.add_argument("--port", type=int, required=True)
    s.add_argument("--flow-id", required=True, dest="flow_id")
    s.add_argument("--pps", type=float, default=100.0, help="paquetes por segundo")
    s.add_argument("--pkt-size", type=int, default=200, dest="pkt_size", help="bytes por paquete")
    s.add_argument("--duration", type=float, required=True)

    ms = sub.add_parser("multisender", help="emite VARIOS flujos desde un host (un hilo por flujo)")
    ms.add_argument("--port", type=int, required=True)
    ms.add_argument("--flows", required=True,
                    help="lista 'target|flow_id;target|flow_id;...'")
    ms.add_argument("--pps", type=float, default=100.0, help="paquetes por segundo por flujo")
    ms.add_argument("--pkt-size", type=int, default=200, dest="pkt_size", help="bytes por paquete")
    ms.add_argument("--duration", type=float, required=True)
    return p.parse_args()


def main():
    args = parse_args()
    if args.role == "receiver":
        run_receiver(args)
    elif args.role == "multisender":
        run_multisender(args)
    else:
        run_sender(args)


if __name__ == "__main__":
    main()
