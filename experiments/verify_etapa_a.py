#!/usr/bin/env python3
"""
Experimento 1, Etapa A: verifica a mano la traza de depuracion del adaptador
Fermi para un caso minimo aislado (un solo flujo CBR entre dos hosts cercanos,
sin ningun otro trafico en la red).

Para cada entrada de la traza que corresponde al camino real entre las dos
switches del caso de prueba:
  1. Reconstruye el camino esperado con el MISMO grafo estatico que usa el
     controlador (topologia_30_anillo_central_layout.SWITCH_LINKS), via BFS.
  2. Verifica que capacities_bps registradas coinciden con la capacidad
     nominal real (100 Mbps por enlace, sin switches lentos).
  3. Calcula el retardo de transmision EXACTO (aritmetica, sin red neuronal):
     pkt_size_bits * sum(1/capacidad_i), y verifica que el D devuelto por el
     modelo es >= ese minimo (la ocupacion de cola nunca es negativa).
  4. Como el flujo esta aislado (sin contencion), verifica que D esta CERCA
     del minimo de transmision (la cola deberia estar casi vacia).
  5. Verifica que traffic_bps de la traza se aproxima a la tasa real inyectada
     con iperf (confirma que telemetria->adaptador refleja el flujo real).

Uso:
  python3 verify_etapa_a.py --trace <ruta.jsonl> --src s1 --dst s2 \
      --iperf-rate-bps 500000 --pkt-size-bits 12000
"""
import argparse
import json
import sys
from collections import defaultdict, deque

sys.path.insert(0, ".")
from _layout_ref import SWITCH_LINKS  # noqa: E402


def build_graph(switch_links):
    g = defaultdict(set)
    for a, b in switch_links:
        g[a].add(b)
        g[b].add(a)
    return g


def bfs_shortest_path(graph, src, dst):
    if src == dst:
        return [src]
    visited = {src}
    parent = {}
    q = deque([src])
    while q:
        u = q.popleft()
        for v in graph[u]:
            if v not in visited:
                visited.add(v)
                parent[v] = u
                if v == dst:
                    path = [v]
                    while path[-1] != src:
                        path.append(parent[path[-1]])
                    return list(reversed(path))
                q.append(v)
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trace", required=True)
    p.add_argument("--src", required=True, help="switch origen (p.ej. s1)")
    p.add_argument("--dst", required=True, help="switch destino (p.ej. s2)")
    p.add_argument("--iperf-rate-bps", type=float, required=True)
    p.add_argument("--pkt-size-bits", type=float, default=12000.0)
    p.add_argument("--nominal-capacity-bps", type=float, default=1.0e8)
    args = p.parse_args()

    graph = build_graph(SWITCH_LINKS)
    expected_path = bfs_shortest_path(graph, args.src, args.dst)
    expected_hops = len(expected_path) - 1 if expected_path else None
    print(f"Camino mas corto esperado ({args.src} -> {args.dst}), via BFS sobre "
          f"el mismo grafo estatico del controlador: {expected_path} "
          f"({expected_hops} saltos)")

    entries = []
    with open(args.trace, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    print(f"Traza total: {len(entries)} llamadas a predict_path_metrics")

    checks = {"capacidad_ok": 0, "capacidad_mal": 0,
              "bound_ok": 0, "bound_violado": 0,
              "cerca_del_minimo": 0, "lejos_del_minimo": 0,
              "fallback": 0}
    by_hops = defaultdict(list)

    for e in entries:
        n = e["n_links"]
        caps = e["capacities_bps"]
        by_hops[n].append(e)
        if e.get("fallback"):
            checks["fallback"] += 1
            continue

        # 2) capacidad nominal
        if all(abs(c - args.nominal_capacity_bps) < 1.0 for c in caps):
            checks["capacidad_ok"] += 1
        else:
            checks["capacidad_mal"] += 1
            print(f"  [!] capacidad inesperada en llamada de {n} saltos: {caps}")

        # 3) cota fisica: D >= retardo de transmision exacto
        pkt_bits = e.get("pkt_size_bits", args.pkt_size_bits)
        trans_delay_s = pkt_bits * sum(1.0 / c for c in caps)
        unit_scale = 1e3 if e.get("units") == "ms" else 1e6
        trans_delay_scaled = trans_delay_s * unit_scale
        d = e["delay"]
        if d >= trans_delay_scaled - 1e-9:
            checks["bound_ok"] += 1
        else:
            checks["bound_violado"] += 1
            print(f"  [!] D={d:.6f} < retardo de transmision minimo "
                  f"{trans_delay_scaled:.6f} (saltos={n}) -- imposible fisicamente")

        # 4) sin contencion, D deberia estar cerca del minimo
        excess = d - trans_delay_scaled
        if excess <= max(0.5 * trans_delay_scaled, 0.05):
            checks["cerca_del_minimo"] += 1
        else:
            checks["lejos_del_minimo"] += 1

    print("\n--- resumen de verificaciones ---")
    for k, v in checks.items():
        print(f"  {k}: {v}")

    print("\n--- llamadas agrupadas por num. de saltos (monotonia) ---")
    for n in sorted(by_hops):
        ds = [e["delay"] for e in by_hops[n] if not e.get("fallback")]
        if ds:
            print(f"  {n} saltos: n={len(ds)}  D medio={sum(ds)/len(ds):.4f}  "
                  f"min={min(ds):.4f}  max={max(ds):.4f}")

    if expected_hops is not None and expected_hops in by_hops:
        print(f"\n--- verificacion de tasa (camino esperado, {expected_hops} saltos) ---")
        rates = [e["traffic_bps"] for e in by_hops[expected_hops] if not e.get("fallback")]
        if rates:
            mean_rate = sum(rates) / len(rates)
            rel_err = abs(mean_rate - args.iperf_rate_bps) / args.iperf_rate_bps
            print(f"  tasa inyectada (iperf): {args.iperf_rate_bps:,.0f} bps")
            print(f"  tasa media en traza:    {mean_rate:,.0f} bps")
            print(f"  error relativo:         {rel_err*100:.1f}%")

    print("\n--- CONCLUSION ---")
    ok = (checks["bound_violado"] == 0 and checks["capacidad_mal"] == 0
          and checks["fallback"] == 0)
    print("TODAS LAS VERIFICACIONES ESTRUCTURALES PASARON" if ok
          else "HAY VERIFICACIONES FALLIDAS, revisar arriba")


if __name__ == "__main__":
    main()
