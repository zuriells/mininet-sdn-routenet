#!/usr/bin/env python3
"""
Experimento 1, Etapa B: invariantes de correccion sobre la topologia COMPLETA
(30 switches), con varios flujos CBR concurrentes a tasas distintas entre
pares de hosts en grupos distintos (para generar carga desigual entre
enlaces). Sin HTTP, sin sondas: solo los flujos definidos aqui.

Uso: sudo -E python3 run_etapa_b.py [--hosts-per-switch 3] [--duration 90]
"""
import argparse
import sys
import time

sys.path.insert(0, "$REPO_ROOT")
from mininet.log import setLogLevel

import topologia_30_anillo_central as topo

# (host_a, host_b, tasa_bps, tamano_pkt_bytes) — pares en grupos distintos
# para que sus caminos crucen enlaces distintos y con distinta carga.
FLOWS = [
    ("h1", "h20", 300_000, 250),     # grupo0 -> grupo1, tasa baja
    ("h1", "h45", 3_000_000, 500),   # grupo0 -> grupo2, tasa alta (comparte tramo con el anterior via s1/s30)
    ("h7", "h22", 300_000, 250),     # grupo1 -> grupo2, tasa baja
    ("h14", "h2", 3_000_000, 500),   # grupo2 -> grupo0, tasa alta
    ("h3", "h4", 300_000, 250),      # mismo grupo, vecinos directos
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hosts-per-switch", type=int, default=3)
    ap.add_argument("--duration", type=int, default=90)
    ap.add_argument("--controller-ip", default=os.environ.get("ROUTENET_CONTROLLER_IP", "127.0.0.1"))
    cli_args = ap.parse_args()

    argv_backup = sys.argv
    sys.argv = [
        "topologia_30_anillo_central.py",
        "--hosts-per-switch", str(cli_args.hosts_per_switch),
        "--group3-hosts-per-switch", str(cli_args.hosts_per_switch),
        "--tc-links",
        "--controller-ip", cli_args.controller_ip,
    ]
    args = topo.parse_args()
    sys.argv = argv_backup

    setLogLevel("info")
    print("*** Etapa B: levantando topologia completa (30 switches, tc-links activo)")
    net, clients, servers, internet_hosts, router, switches, elapsed = topo.build_network(args)
    print(f"*** Topologia lista en {elapsed}s. Esperando estabilizacion...")
    time.sleep(15)

    host_by_name = {name: h for h, name, _ip in clients}
    ip_by_name = {name: ip for _h, name, ip in clients}
    missing = [pair[0] for pair in FLOWS if pair[0] not in host_by_name] + \
              [pair[1] for pair in FLOWS if pair[1] not in host_by_name]
    if missing:
        print(f"*** AVISO: hosts no encontrados con hosts-per-switch={cli_args.hosts_per_switch}: "
              f"{set(missing)}. Verifica que existan suficientes hosts.")

    port = 5301
    print(f"*** Lanzando {len(FLOWS)} flujos CBR concurrentes ({cli_args.duration}s)...")
    for src_name, dst_name, rate_bps, pkt_bytes in FLOWS:
        if src_name not in host_by_name or dst_name not in host_by_name:
            continue
        src, dst = host_by_name[src_name], host_by_name[dst_name]
        dst_ip = ip_by_name[dst_name].split("/")[0]
        dst.cmd(f"iperf -s -u -p {port} > /tmp/etapa_b_iperf_srv_{port}.log 2>&1 &")
        rate_kbps = rate_bps / 1000.0
        src.cmd(
            f"iperf -c {dst_ip} -u -p {port} -b {rate_kbps}k -l {pkt_bytes} "
            f"-t {cli_args.duration} > /tmp/etapa_b_iperf_cli_{port}.log 2>&1 &"
        )
        print(f"    {src_name} -> {dst_name} ({dst_ip}): {rate_bps:,.0f} bps, puerto {port}")
        port += 1

    print(f"*** Flujos corriendo {cli_args.duration}s...")
    time.sleep(cli_args.duration + 10)

    for h, name, _ip in clients:
        h.cmd("pkill -f iperf 2>/dev/null")

    print("*** Deteniendo la red...")
    net.stop()
    print("*** Etapa B: corrida completa.")


if __name__ == "__main__":
    main()
