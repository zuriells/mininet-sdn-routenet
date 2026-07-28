#!/usr/bin/env python3
"""
Experimento 4: recoleccion de escenarios CBR para entrenar RouteNet-Fermi.

Cada ESCENARIO es una configuracion fija de flujos CBR (udp_probe: el flujo es
a la vez trafico y medicion, con timestamps de reloj compartido) que corre
DURACION_ESC segundos: WARMUP de estabilizacion + ventana de medicion. La
matriz de trafico es completamente conocida (nosotros definimos cada tasa) y
las rutas quedan fijas durante el escenario (hard_timeout del controlador >
duracion del escenario).

Niveles de intensidad por escenario (barren la curva de carga, que es donde
vive la informacion de calibracion que le falta al modelo):
  low : 10-20 ratones (100k-1M)
  med : 20-35 ratones + 1-2 elefantes (8-20M)
  high: 25-45 ratones + 2-4 elefantes (20-45M)
  over: como high + hotspot: 3 elefantes (35-50M) convergiendo al MISMO host
        destino (sobresuscribe su enlace de acceso, visible al modelo porque
        el builder incluye los enlaces de acceso en el camino).

Hosts: h1..h25 (se excluyen h26-h29: acceso de 10 Mbps de los switches lentos).

Uso: sudo -E python3 run_exp4_collect.py [--scenarios 150] [--seed 4]
Salida: datasets/exp4-collect/{scenarios.jsonl, probe_logs/esc_K/*.jsonl}
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, "$REPO_ROOT")
from mininet.log import setLogLevel

import topologia_30_anillo_central as topo

PROBE = "$REPO_ROOT/gauss_training/udp_probe.py"
PORT = 9100
WARMUP = 15.0
MEASURE = 30.0
DUR = WARMUP + MEASURE          # duracion de los senders
RX_DUR = DUR + 4.0              # receptores un poco mas largos
GAP = 4.0                       # separacion entre escenarios
HOSTS = [f"h{i}" for i in range(1, 26)]
MAX_PPS = 4500.0                # tope por proceso sender (python)

INTENSIDADES = ["low", "med", "high", "over", "deep", "cliff", "chain"]
PESOS = [0.20, 0.25, 0.15, 0.12, 0.08, 0.12, 0.08]


def make_flow(src, dst, rate_bps, big):
    pkt = random.randint(1200, 1400) if big else random.randint(250, 700)
    pps = min(MAX_PPS, rate_bps / (8.0 * pkt))
    return {"src": src, "dst": dst, "port": PORT, "pps": round(pps, 1),
            "pkt_size": pkt, "rate_bps": round(pps * pkt * 8),
            "flow_id": f"{src}->{dst}:{PORT}"}


def gen_scenario(k):
    intensidad = random.choices(INTENSIDADES, PESOS)[0]
    flows = []
    used_pairs = set()

    def pick_pair():
        while True:
            s, d = random.sample(HOSTS, 2)
            if (s, d) not in used_pairs:
                used_pairs.add((s, d))
                return s, d

    if intensidad == "low":
        n_mice, elefantes = random.randint(10, 20), []
    elif intensidad == "med":
        n_mice = random.randint(20, 35)
        elefantes = [random.uniform(8e6, 20e6) for _ in range(random.randint(1, 2))]
    elif intensidad == "high":
        n_mice = random.randint(25, 45)
        elefantes = [random.uniform(20e6, 45e6) for _ in range(random.randint(2, 4))]
    elif intensidad == "over":
        n_mice = random.randint(20, 35)
        elefantes = [random.uniform(20e6, 45e6) for _ in range(2)]
    elif intensidad == "deep":
        # congestion severa SIN saturar la CPU: pocos flujos, todos elefantes
        # con paquetes grandes (pocos pps por bit -> baja CPU).
        n_mice = random.randint(3, 8)
        elefantes = []
    else:  # cliff / chain: ver bloques dedicados mas abajo
        n_mice = random.randint(4, 10)
        elefantes = []

    for _ in range(n_mice):
        s, d = pick_pair()
        flows.append(make_flow(s, d, random.uniform(1e5, 2e6), big=False))
    for rate in elefantes:
        s, d = pick_pair()
        flows.append(make_flow(s, d, rate, big=True))
    if intensidad == "over":
        for _ in range(random.randint(1, 2)):
            hot = random.choice(HOSTS)
            n_srcs = random.randint(3, 4)
            total = random.uniform(1.05, 2.0) * 100e6   # sobresuscripcion 105%-200%
            srcs = random.sample([h for h in HOSTS if h != hot], n_srcs)
            for s in srcs:
                if (s, hot) not in used_pairs:
                    used_pairs.add((s, hot))
                    flows.append(make_flow(s, hot, total / n_srcs, big=True))
    if intensidad == "deep":
        # 3-4 elefantes convergiendo a UN hotspot: llenan buffers de varios
        # saltos -> retardo real de decenas de ms, con pocos pps -> CPU
        # tranquila -> etiquetas fiables.
        hot = random.choice(HOSTS)
        n_srcs = random.randint(3, 4)
        srcs = random.sample([h for h in HOSTS if h != hot], n_srcs)
        for src in srcs:
            if (src, hot) not in used_pairs:
                used_pairs.add((src, hot))
                flows.append(make_flow(src, hot, random.uniform(35e6, 50e6), big=True))

    if intensidad == "cliff":
        # BARRIDO FINO DEL ESCALON: el retardo salta de ~0 a ~11ms (un buffer)
        # justo cuando la carga cruza 1.0. El modelo necesita MUCHAS muestras
        # alrededor de ese borde para aprender DONDE esta y que es un escalon,
        # no una rampa. Carga objetivo sorteada en [0.85, 1.30].
        hot = random.choice(HOSTS)
        target_load = random.uniform(0.85, 1.30)
        total = target_load * 100e6
        n_srcs = random.randint(2, 4)
        srcs = random.sample([h for h in HOSTS if h != hot], n_srcs)
        for src in srcs:
            if (src, hot) not in used_pairs:
                used_pairs.add((src, hot))
                flows.append(make_flow(src, hot, total / n_srcs, big=True))
        # sondas ligeras que CRUZAN el hotspot para medir el escalon
        for probe_src in random.sample([h for h in HOSTS if h != hot], 3):
            if (probe_src, hot) not in used_pairs:
                used_pairs.add((probe_src, hot))
                flows.append(make_flow(probe_src, hot, random.uniform(2e5, 8e5), big=False))

    if intensidad == "chain":
        # MULTI-SATURADO: 2-3 hotspots distintos, para que existan flujos que
        # crucen VARIOS enlaces saturados y el retardo se acumule (~22ms, ~33ms).
        # Es el regimen del que casi no habia ejemplos (6-7 flujos en todo el test).
        hots = random.sample(HOSTS, random.randint(2, 3))
        for hot in hots:
            n_srcs = random.randint(3, 4)
            srcs = random.sample([h for h in HOSTS if h != hot and h not in hots], n_srcs)
            for src in srcs:
                if (src, hot) not in used_pairs:
                    used_pairs.add((src, hot))
                    flows.append(make_flow(src, hot, random.uniform(30e6, 45e6), big=True))
        # sondas entre los propios hotspots: su camino cruza varios saturados
        for a in hots:
            for b in hots:
                if a != b and (a, b) not in used_pairs:
                    used_pairs.add((a, b))
                    flows.append(make_flow(a, b, random.uniform(2e5, 8e5), big=False))
    return {"k": k, "intensidad": intensidad, "flows": flows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", type=int, default=150)
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--k-offset", type=int, default=0,
                    help="offset de numeracion (para lotes de refuerzo que se anexan)")
    ap.add_argument("--pesos", default=None,
                    help="pesos low,med,high,over (p.ej. 0,0.1,0.3,0.6 para lote congestionado)")
    ap.add_argument("--controller-ip", default=os.environ.get("ROUTENET_CONTROLLER_IP", "127.0.0.1"))
    ap.add_argument("--out-dir", default="$REPO_ROOT/datasets/exp4-collect")
    cli = ap.parse_args()
    random.seed(cli.seed)
    global PESOS
    if cli.pesos:
        PESOS = [float(x) for x in cli.pesos.split(",")]

    out = Path(cli.out_dir)
    (out / "probe_logs").mkdir(parents=True, exist_ok=True)
    manifest = open(out / "scenarios.jsonl", "a", encoding="utf-8")

    argv_backup = sys.argv
    sys.argv = ["topologia_30_anillo_central.py", "--hosts-per-switch", "1",
                "--group3-hosts-per-switch", "1", "--tc-links",
                "--controller-ip", cli.controller_ip]
    args = topo.parse_args()
    sys.argv = argv_backup
    setLogLevel("info")

    print(f"*** Exp4: levantando topologia para {cli.scenarios} escenarios")
    net, clients, servers, internet_hosts, router, switches, elapsed = topo.build_network(args)
    print(f"*** Topologia lista en {elapsed}s. Estabilizando...")
    time.sleep(15)
    H = {name: h for h, name, _ip in clients}
    IP = {name: ip.split("/")[0] for _h, name, ip in clients}

    t_total0 = time.time()
    for k in range(cli.k_offset, cli.k_offset + cli.scenarios):
        esc = gen_scenario(k)
        esc_dir = out / "probe_logs" / f"esc_{k:03d}"
        esc_dir.mkdir(parents=True, exist_ok=True)
        epoch = time.time()
        dsts = sorted({f["dst"] for f in esc["flows"]})

        # receptores: uno por host destino (demultiplexa por flow_id)
        for d in dsts:
            H[d].cmd(f"python3 {PROBE} receiver --port {PORT} --epoch {epoch} "
                     f"--window 1.0 --duration {RX_DUR} "
                     f"--out {esc_dir}/{d}.jsonl > /dev/null 2>&1 &")
        time.sleep(1.0)
        # emisores CBR
        for f in esc["flows"]:
            H[f["src"]].cmd(
                f"python3 {PROBE} sender --target {IP[f['dst']]} --port {PORT} "
                f"--flow-id '{f['flow_id']}' --pps {f['pps']} "
                f"--pkt-size {f['pkt_size']} --duration {DUR} > /dev/null 2>&1 &")

        esc.update({"epoch": epoch, "warmup_s": WARMUP,
                    "t_meas_start": epoch + WARMUP, "t_meas_end": epoch + DUR})
        manifest.write(json.dumps(esc) + "\n")
        manifest.flush()
        elefantes = sum(1 for f in esc["flows"] if f["pkt_size"] >= 1200)
        print(f"*** esc {k:03d}/{cli.scenarios} [{esc['intensidad']:<4}] "
              f"{len(esc['flows'])} flujos ({elefantes} elefantes) "
              f"t={time.time()-t_total0:.0f}s", flush=True)
        time.sleep(RX_DUR + GAP)
        # limpieza defensiva de procesos rezagados
        for name in set([f["src"] for f in esc["flows"]] + dsts):
            H[name].cmd("pkill -f udp_probe 2>/dev/null")

    manifest.close()
    print("*** Recoleccion completa. Deteniendo la red...")
    net.stop()
    print("*** Exp4-collect: FIN")


if __name__ == "__main__":
    main()
