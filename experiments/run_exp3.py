#!/usr/bin/env python3
"""
Experimento 3: comportamiento del lazo cerrado (¿el sistema ESQUIVA la
congestion gracias al modelo?).

Escenario comun (hosts_per_switch=1 => hN en sN):
  ELEFANTE: h3 -> h8, UDP 120 Mbps (sobresuscribe s2-s8, camino s3-s2-s8).
  VICTIMA:  h6 -> h8, CBR 500 kbps. Camino corto s6-s2-s8 (congestionado);
            camino limpio s6-s1-s30-s7-s8 (4 saltos, evita s2-s8).

Etapas:
  --etapa a  (flujo NUEVO bajo congestion): elefante primero, 12 s despues
             nace la victima. Si el lazo funciona, choose_path la manda por
             el camino limpio y su ping es ~0.1 ms.
             (La Etapa B es esta misma etapa corrida contra el controlador
             STP de linea base: la victima debe sufrir ~6.5 ms.)
  --etapa c  (flujo YA instalado): victima primero, luego el elefante 120 s;
             pings en 4 ventanas para detectar si la victima migra al camino
             limpio al expirar cache (30 s) y hard_timeout (30 s).

Uso: sudo -E python3 run_exp3.py --etapa a [--out-suffix _stp]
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


def build(controller_ip):
    argv_backup = sys.argv
    sys.argv = ["topologia_30_anillo_central.py", "--hosts-per-switch", "1",
                "--group3-hosts-per-switch", "1", "--tc-links",
                "--controller-ip", controller_ip]
    args = topo.parse_args()
    sys.argv = argv_backup
    setLogLevel("info")
    return topo.build_network(args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--etapa", choices=["a", "c"], required=True)
    ap.add_argument("--out-suffix", default="")
    ap.add_argument("--controller-ip", default=os.environ.get("ROUTENET_CONTROLLER_IP", "127.0.0.1"))
    ap.add_argument("--elephant-dst", default="h13",
                    help="destino del elefante. h13 (default): cruza s2-s8 pero "
                         "termina en OTRO host; h8: comparte el enlace de acceso "
                         "con la victima (confunde el experimento, ver nota "
                         "metodologica en experimentos.tex)")
    cli = ap.parse_args()

    print(f"*** Exp3 etapa {cli.etapa.upper()}: levantando topologia")
    net, clients, servers, internet_hosts, router, switches, elapsed = build(cli.controller_ip)
    print(f"*** Topologia lista en {elapsed}s. Estabilizando...")
    time.sleep(15)

    H = {name: h for h, name, _ip in clients}
    IP = {name: ip.split("/")[0] for _h, name, ip in clients}
    res = {"etapa": cli.etapa}

    H["h8"].cmd("iperf -s -u -p 5601 > /dev/null 2>&1 &")   # victima
    H[cli.elephant_dst].cmd("iperf -s -u -p 5602 > /dev/null 2>&1 &")  # elefante
    time.sleep(1)

    if cli.etapa == "a":
        print("*** ELEFANTE primero (h3->h8, 120 Mbps, 90s)...")
        res["t_elephant_start"] = time.time()
        H["h3"].cmd(f"iperf -c {IP[cli.elephant_dst]} -u -p 5602 -b 120M -l 1400 -t 90 > /dev/null 2>&1 &")
        print("*** Esperando 12s (telemetria fresca de la congestion)...")
        time.sleep(12)
        print("*** Nace la VICTIMA (h6->h8, CBR 500k, 45s) + ping...")
        res["t_victim_start"] = time.time()
        H["h6"].cmd(f"iperf -c {IP['h8']} -u -p 5601 -b 500k -l 250 -t 45 > /dev/null 2>&1 &")
        time.sleep(4)
        ping = H["h6"].cmd(f"ping -c 40 -i 0.5 -q {IP['h8']}")
        res["ping_victima"] = parse_ping(ping)
        res["t_ping_end"] = time.time()
        print(f"    victima: {res['ping_victima']}")
        time.sleep(30)

    else:  # etapa c
        total = 170
        print("*** VICTIMA primero (h6->h8, CBR 500k)...")
        res["t_victim_start"] = time.time()
        H["h6"].cmd(f"iperf -c {IP['h8']} -u -p 5601 -b 500k -l 250 -t {total} > /dev/null 2>&1 &")
        time.sleep(5)
        base = H["h6"].cmd(f"ping -c 16 -i 0.5 -q {IP['h8']}")
        res["ping_fase1"] = parse_ping(base)
        print(f"    fase1 (sin elefante): {res['ping_fase1']}")

        print("*** Entra el ELEFANTE (120 Mbps, 120s). Pings en ventanas...")
        res["t_elephant_start"] = time.time()
        H["h3"].cmd(f"iperf -c {IP[cli.elephant_dst]} -u -p 5602 -b 120M -l 1400 -t 120 > /dev/null 2>&1 &")
        res["ventanas"] = []
        for i in range(4):
            time.sleep(8)
            t0 = time.time() - res["t_elephant_start"]
            ping = H["h6"].cmd(f"ping -c 30 -i 0.5 -q {IP['h8']}")
            stats = parse_ping(ping)
            res["ventanas"].append({"t_rel_s": round(t0, 1), "ping": stats})
            print(f"    ventana {i+1} (t+{t0:.0f}s): {stats}")
        time.sleep(10)

    for name in ("h8", "h6", "h3", cli.elephant_dst):
        H[name].cmd("pkill -f iperf 2>/dev/null")

    out = f"$REPO_ROOT/fermi_training/exp3_etapa_{cli.etapa}{cli.out_suffix}.json"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print(f"*** Guardado {out}. Deteniendo la red...")
    net.stop()
    print("*** Exp3: corrida completa.")


if __name__ == "__main__":
    main()
