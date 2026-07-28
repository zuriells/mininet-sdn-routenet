#!/usr/bin/env python3
"""Prueba empírica (Hallazgo 10): ¿qué señal revela la sobresuscripción de un
enlace? Levanta la topología, satura un enlace troncal con un elefante, y
compara en el enlace saturado:
  - OVS port stats: tx_bytes (throughput) y tx_dropped (descartes)
  - tc qdisc: backlog y drops del tbf
para decidir qué alimentar al modelo.
"""
import re
import sys
import time

sys.path.insert(0, "$REPO_ROOT")
from mininet.log import setLogLevel
import topologia_30_anillo_central as topo


def sw_stat(sw, port_hint):
    # dump-ports del switch, devuelve dict port->(tx_bytes, tx_dropped)
    out = sw.cmd(f"ovs-ofctl -O OpenFlow13 dump-ports {sw.name}")
    res = {}
    cur = None
    for line in out.splitlines():
        m = re.search(r'port\s+"?(\S+?)"?:', line)
        if m:
            cur = m.group(1)
        mt = re.search(r"tx pkts=(\d+), bytes=(\d+), drop=(\d+)", line)
        if mt and cur:
            res[cur] = (int(mt.group(2)), int(mt.group(3)))
    return res


def main():
    argv = sys.argv
    sys.argv = ["t", "--hosts-per-switch", "1", "--group3-hosts-per-switch", "1",
                "--tc-links", "--controller-ip", os.environ.get("ROUTENET_CONTROLLER_IP", "127.0.0.1")]
    args = topo.parse_args()
    sys.argv = argv
    setLogLevel("warning")
    net, clients, servers, inet, router, switches, _ = topo.build_network(args)
    time.sleep(12)
    H = {n: h for h, n, _ in clients}
    IP = {n: ip.split("/")[0] for _h, n, ip in clients}

    # elefante h3->h13 (cruza s2-s8), 120 Mbps sobre 100
    H["h13"].cmd("iperf -s -u -p 5701 >/dev/null 2>&1 &")
    time.sleep(1)
    H["h3"].cmd(f"iperf -c {IP['h13']} -u -p 5701 -b 120M -l 1400 -t 30 >/dev/null 2>&1 &")
    time.sleep(8)  # dejar que sature

    s2 = switches["s2"]
    # tc en la interfaz s2 hacia s8: buscar el par veth
    print("=== tc qdisc en s2 (backlog/drops del tbf) ===")
    tcout = s2.cmd("tc -s qdisc show")
    # mostrar bloques con backlog no-cero
    for blk in tcout.split("qdisc")[1:]:
        if "backlog" in blk:
            mb = re.search(r"backlog (\d+)b (\d+)p", blk)
            md = re.search(r"dropped (\d+)", blk)
            if mb and (int(mb.group(1)) > 0 or (md and int(md.group(1)) > 0)):
                iface = blk.split()[2] if len(blk.split()) > 2 else "?"
                print(f"  iface={iface}  backlog={mb.group(1)}B/{mb.group(2)}p  "
                      f"dropped={md.group(1) if md else '?'}")

    print("=== OVS port stats en s2 (tx_bytes / tx_drop), 2 lecturas a 3s ===")
    a = sw_stat(s2, "s8"); time.sleep(3); b = sw_stat(s2, "s8")
    for port in sorted(set(a) & set(b)):
        d_bytes = (b[port][0] - a[port][0]) * 8 / 3.0 / 1e6
        d_drop = (b[port][1] - a[port][1]) / 3.0
        if d_bytes > 1 or d_drop > 0:
            print(f"  port={port}  throughput={d_bytes:6.1f}Mbps  drops={d_drop:8.1f}pps")

    H["h13"].cmd("pkill -f iperf 2>/dev/null"); H["h3"].cmd("pkill -f iperf 2>/dev/null")
    net.stop()


if __name__ == "__main__":
    main()
