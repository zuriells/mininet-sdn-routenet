#!/usr/bin/env python3
"""
Experimento 1, Etapa A: caso minimo aislado dentro de la topologia real.

Levanta la topologia de 30 switches (hosts_per_switch=1, tc-links activo:
enlaces reales de 100 Mbps), SIN ningun trafico automatico (ni HTTP, ni
iperf de fondo, ni sondas). Con hosts_per_switch=1, h1 queda en s1 y h2 en s2
(grupo 0, switches NO lentos): un unico flujo UDP a tasa fija (CBR) entre
ellos, mientras el resto de la red esta completamente ociosa.

Uso: sudo -E python3 run_etapa_a.py [--rate-bps 500000] [--duration 60]
"""
import argparse
import sys
import time

sys.path.insert(0, "$REPO_ROOT")
from mininet.log import setLogLevel

import topologia_30_anillo_central as topo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate-bps", type=float, default=500_000.0)
    ap.add_argument("--pkt-bytes", type=int, default=250)
    ap.add_argument("--duration", type=int, default=60)
    ap.add_argument("--controller-ip", default=os.environ.get("ROUTENET_CONTROLLER_IP", "127.0.0.1"))
    cli_args = ap.parse_args()

    argv_backup = sys.argv
    sys.argv = [
        "topologia_30_anillo_central.py",
        "--hosts-per-switch", "1",
        "--group3-hosts-per-switch", "1",
        "--tc-links",
        "--controller-ip", cli_args.controller_ip,
    ]
    args = topo.parse_args()
    sys.argv = argv_backup

    setLogLevel("info")
    print("*** Etapa A: levantando topologia (hosts_per_switch=1, tc-links activo)")
    net, clients, servers, internet_hosts, router, switches, elapsed = topo.build_network(args)
    print(f"*** Topologia lista en {elapsed}s. Esperando descubrimiento del controlador...")
    time.sleep(15)

    # con hosts_per_switch=1: h1 -> s1, h2 -> s2 (grupo0, switches no lentos)
    host_by_name = {name: h for h, name, _ip in clients}
    h1, h2 = host_by_name["h1"], host_by_name["h2"]
    ip1, ip2 = [ip for _h, name, ip in clients if name == "h1"][0], \
               [ip for _h, name, ip in clients if name == "h2"][0]
    print(f"*** Flujo de prueba: h1({ip1}, switch s1) -> h2({ip2}, switch s2)")

    rate_kbps = cli_args.rate_bps / 1000.0
    print(f"*** Lanzando iperf UDP: {cli_args.rate_bps:,.0f} bps, "
          f"paquetes de {cli_args.pkt_bytes} bytes, {cli_args.duration}s")
    h2.cmd("iperf -s -u -p 5301 > /tmp/etapa_a_iperf_server.log 2>&1 &")
    time.sleep(2)
    h1.cmd(
        f"iperf -c {ip2.split('/')[0]} -u -p 5301 -b {rate_kbps}k "
        f"-l {cli_args.pkt_bytes} -t {cli_args.duration} "
        f"> /tmp/etapa_a_iperf_client.log 2>&1"
    )
    print("*** Flujo terminado. Esperando 5s de margen...")
    time.sleep(5)
    h2.cmd("kill %iperf 2>/dev/null || pkill -f 'iperf -s' 2>/dev/null")

    print("*** Deteniendo la red...")
    net.stop()
    print("*** Etapa A: corrida completa.")


if __name__ == "__main__":
    main()
