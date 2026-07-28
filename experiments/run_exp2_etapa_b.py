#!/usr/bin/env python3
"""
Experimento 2, Etapa B: fidelidad de las estimaciones CON congestion
controlada.

Diseno (hosts_per_switch=1 => hN en sN):
  - VICTIMA:  h6 -> h8, CBR 500 kbps. Camino mas corto: s6-s2-s8
              (cruza el enlace s2-s8).
  - ELEFANTE: h3 -> h8, UDP 80 Mbps. Camino mas corto: s3-s2-s8
              (satura el MISMO enlace s2-s8, ~80% de sus 100 Mbps).
  - CONTROL:  h4 -> h5, CBR 500 kbps. Camino s4-s5 (lejos del congestionado).

Fases:
  fase 1 (0-25s): victima y control corriendo, SIN elefante. Ping a ambos.
  fase 2 (25-70s): entra el elefante (45s). Ping a ambos de nuevo.

Que debe pasar si todo esta bien:
  - retardo real de la victima: sube en fase 2 (fisica).
  - retardo real del control: no cambia (aislamiento).
  - D estimado por el modelo para caminos que cruzan s2-s8: sube en fase 2
    (el modelo VE la congestion via telemetria fresca -> fix del sondeo).

Uso: sudo -E python3 run_exp2_etapa_b.py
Resultados: exp2_etapa_b_results.json
"""
import argparse
import json
import re
import sys
import time

sys.path.insert(0, "$REPO_ROOT")
from mininet.log import setLogLevel

import topologia_30_anillo_central as topo

PING_RE = re.compile(r"rtt min/avg/max/mdev = ([\d.]+)/([\d.]+)/([\d.]+)/([\d.]+)")


def parse_ping(output):
    m = PING_RE.search(output)
    if not m:
        return None
    return {"rtt_min_ms": float(m.group(1)), "rtt_avg_ms": float(m.group(2)),
            "rtt_max_ms": float(m.group(3)), "rtt_mdev_ms": float(m.group(4))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--elephant-mbps", type=float, default=80.0)
    ap.add_argument("--out-suffix", default="")
    cli = ap.parse_args()

    argv_backup = sys.argv
    sys.argv = ["topologia_30_anillo_central.py", "--hosts-per-switch", "1",
                "--group3-hosts-per-switch", "1", "--tc-links",
                "--controller-ip", os.environ.get("ROUTENET_CONTROLLER_IP", "127.0.0.1")]
    args = topo.parse_args()
    sys.argv = argv_backup

    setLogLevel("info")
    print("*** Exp2-B: levantando topologia (hosts_per_switch=1, tc-links)")
    net, clients, servers, internet_hosts, router, switches, elapsed = topo.build_network(args)
    print(f"*** Topologia lista en {elapsed}s. Estabilizando...")
    time.sleep(15)

    H = {name: h for h, name, _ip in clients}
    IP = {name: ip.split("/")[0] for _h, name, ip in clients}
    res = {"phases": {}}

    # receptores
    H["h8"].cmd("iperf -s -u -p 5501 > /dev/null 2>&1 &")   # victima
    H["h8"].cmd("iperf -s -u -p 5502 > /dev/null 2>&1 &")   # elefante
    H["h5"].cmd("iperf -s -u -p 5503 > /dev/null 2>&1 &")   # control
    time.sleep(1)

    # victima y control arrancan (largos: cubren ambas fases)
    total = 80
    H["h6"].cmd(f"iperf -c {IP['h8']} -u -p 5501 -b 500k -l 250 -t {total} > /dev/null 2>&1 &")
    H["h4"].cmd(f"iperf -c {IP['h5']} -u -p 5503 -b 500k -l 250 -t {total} > /dev/null 2>&1 &")

    print("*** FASE 1 (sin elefante): midiendo retardos base...")
    res["t_phase1_start"] = time.time()
    time.sleep(5)
    ping_v1 = H["h6"].cmd(f"ping -c 30 -i 0.5 -q {IP['h8']}")
    ping_c1 = H["h4"].cmd(f"ping -c 30 -i 0.5 -q {IP['h5']}")
    res["phases"]["fase1"] = {"victima": parse_ping(ping_v1), "control": parse_ping(ping_c1)}
    res["t_phase1_end"] = time.time()
    print(f"    victima (h6->h8): {res['phases']['fase1']['victima']}")
    print(f"    control (h4->h5): {res['phases']['fase1']['control']}")

    print(f"*** FASE 2: entra el ELEFANTE (h3 -> h8, {cli.elephant_mbps:g} Mbps por s2-s8)...")
    res["elephant_mbps"] = cli.elephant_mbps
    res["t_elephant_start"] = time.time()
    H["h3"].cmd(f"iperf -c {IP['h8']} -u -p 5502 -b {cli.elephant_mbps:g}M -l 1400 -t 45 > /dev/null 2>&1 &")
    time.sleep(8)  # dejar que la congestion se establezca y el sondeo la vea
    ping_v2 = H["h6"].cmd(f"ping -c 30 -i 0.5 -q {IP['h8']}")
    ping_c2 = H["h4"].cmd(f"ping -c 30 -i 0.5 -q {IP['h5']}")
    res["phases"]["fase2"] = {"victima": parse_ping(ping_v2), "control": parse_ping(ping_c2)}
    res["t_phase2_end"] = time.time()
    print(f"    victima (h6->h8): {res['phases']['fase2']['victima']}")
    print(f"    control (h4->h5): {res['phases']['fase2']['control']}")

    time.sleep(20)
    for name in ("h8", "h5", "h6", "h4", "h3"):
        H[name].cmd("pkill -f iperf 2>/dev/null")

    out = ("$REPO_ROOT/fermi_training/"
           f"exp2_etapa_b_results{cli.out_suffix}.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print("*** Resultados guardados. Deteniendo la red...")
    net.stop()
    print("*** Exp2-B: corrida completa.")


if __name__ == "__main__":
    main()
