#!/usr/bin/env python3
"""
Experimento 2, Etapa A: fidelidad de las estimaciones SIN congestion.

Flujos CBR aislados y SECUENCIALES (uno a la vez, resto de la red ociosa) en
caminos de 1, 2, 3 y 4 saltos. Durante cada flujo se mide el retardo real con
ping (RTT/2) entre el mismo par de hosts, para comparar despues contra el D
que el modelo estimo para ese camino exacto (traza del adaptador).

Uso: sudo -E python3 run_exp2_etapa_a.py [--duration 30]
Resultados: exp2_etapa_a_results.json (mediciones reales + ventanas de tiempo)
"""
import argparse
import json
import re
import sys
import time

sys.path.insert(0, "$REPO_ROOT")
from mininet.log import setLogLevel

import topologia_30_anillo_central as topo

# (src, dst, saltos esperados) con hosts_per_switch=1 => hN esta en sN
PAIRS = [
    ("h1", "h2", 1),    # s1 -> s2 (enlace directo del grupo 0)
    ("h1", "h7", 2),    # s1 -> s30 -> s7 (via el conmutador central)
    ("h1", "h10", 3),   # s1 -> s30 -> s7 -> s10
    ("h2", "h16", 4),   # s2 -> ... -> s16 (4 saltos por BFS)
]

PING_RE = re.compile(r"rtt min/avg/max/mdev = ([\d.]+)/([\d.]+)/([\d.]+)/([\d.]+)")


def parse_ping(output):
    m = PING_RE.search(output)
    if not m:
        return None
    return {"rtt_min_ms": float(m.group(1)), "rtt_avg_ms": float(m.group(2)),
            "rtt_max_ms": float(m.group(3)), "rtt_mdev_ms": float(m.group(4))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=int, default=30, help="segundos por par")
    ap.add_argument("--rate-bps", type=float, default=500_000.0)
    ap.add_argument("--pkt-bytes", type=int, default=250)
    ap.add_argument("--controller-ip", default=os.environ.get("ROUTENET_CONTROLLER_IP", "127.0.0.1"))
    cli = ap.parse_args()

    argv_backup = sys.argv
    sys.argv = ["topologia_30_anillo_central.py", "--hosts-per-switch", "1",
                "--group3-hosts-per-switch", "1", "--tc-links",
                "--controller-ip", cli.controller_ip]
    args = topo.parse_args()
    sys.argv = argv_backup

    setLogLevel("info")
    print("*** Exp2-A: levantando topologia (hosts_per_switch=1, tc-links)")
    net, clients, servers, internet_hosts, router, switches, elapsed = topo.build_network(args)
    print(f"*** Topologia lista en {elapsed}s. Estabilizando...")
    time.sleep(15)

    host_by_name = {name: h for h, name, _ip in clients}
    ip_by_name = {name: ip.split("/")[0] for _h, name, ip in clients}

    results = []
    port = 5401
    for src_name, dst_name, hops in PAIRS:
        src, dst = host_by_name[src_name], host_by_name[dst_name]
        dst_ip = ip_by_name[dst_name]
        print(f"*** Par {src_name} -> {dst_name} ({hops} saltos esperados), "
              f"CBR {cli.rate_bps:,.0f} bps + ping, {cli.duration}s")
        t_start = time.time()
        dst.cmd(f"iperf -s -u -p {port} > /dev/null 2>&1 &")
        time.sleep(1)
        src.cmd(f"iperf -c {dst_ip} -u -p {port} -b {cli.rate_bps/1000.0}k "
                f"-l {cli.pkt_bytes} -t {cli.duration} > /dev/null 2>&1 &")
        # dejar que el camino se instale antes de medir
        time.sleep(5)
        n_pings = max(10, (cli.duration - 10) * 2)
        ping_out = src.cmd(f"ping -c {n_pings} -i 0.5 -q {dst_ip}")
        ping_stats = parse_ping(ping_out)
        # esperar a que el iperf termine
        remaining = cli.duration - (time.time() - t_start) + 3
        if remaining > 0:
            time.sleep(remaining)
        dst.cmd("pkill -f 'iperf -s' 2>/dev/null")
        t_end = time.time()
        rec = {"src": src_name, "dst": dst_name, "expected_hops": hops,
               "rate_bps": cli.rate_bps, "t_start": t_start, "t_end": t_end,
               "ping": ping_stats}
        results.append(rec)
        print(f"    ping: {ping_stats}")
        time.sleep(3)  # separacion entre pares
        port += 1

    with open("$REPO_ROOT/fermi_training/exp2_etapa_a_results.json",
              "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print("*** Resultados guardados. Deteniendo la red...")
    net.stop()
    print("*** Exp2-A: corrida completa.")


if __name__ == "__main__":
    main()
