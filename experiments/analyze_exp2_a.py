#!/usr/bin/env python3
"""
Experimento 2, Etapa A — analisis: estimacion del modelo vs retardo real.

Para cada par (src,dst) de la corrida:
  - camino esperado por BFS (mismo grafo estatico del controlador)
  - retardo real medido: RTT/2 del ping concurrente al flujo CBR
  - estimacion del modelo: entradas de la traza cuyo 'path' coincide EXACTO
    con el camino esperado y cuyo timestamp cae dentro de la ventana del par

Nota de honestidad metodologica (documentada tambien en experimentos.tex):
el D del modelo asume paquetes de 12000 bits (=_PKT_SIZE_BITS del adaptador),
mientras el ping usa paquetes de ~672 bits: el componente de transmision de
ambos NO es directamente comparable. Por eso se reporta ademas el D "sin
transmision" (D - pkt*sum(1/C)), que aisla el componente de colas estimado.
"""
import json
from collections import defaultdict, deque

from _layout_ref import SWITCH_LINKS

g = defaultdict(set)
for a, b in SWITCH_LINKS:
    g[a].add(b)
    g[b].add(a)


def bfs_path(src, dst):
    if src == dst:
        return [src]
    parent, seen, q = {}, {src}, deque([src])
    while q:
        u = q.popleft()
        for v in sorted(g[u]):
            if v not in seen:
                seen.add(v)
                parent[v] = u
                if v == dst:
                    path = [v]
                    while path[-1] != src:
                        path.append(parent[path[-1]])
                    return list(reversed(path))
                q.append(v)
    return None


def main():
    results = json.load(open("exp2_etapa_a_results.json", encoding="utf-8"))
    trace = [json.loads(l) for l in open("exp2_a_trace.jsonl", encoding="utf-8") if l.strip()]

    print(f"{'par':<12}{'saltos':<8}{'RTT/2 (ms)':<12}{'D modelo (ms)':<15}"
          f"{'D sin transm.':<15}{'n traza':<8}")
    print("-" * 70)
    rows = []
    for r in results:
        src_sw = "s" + r["src"][1:]
        dst_sw = "s" + r["dst"][1:]
        expected = bfs_path(src_sw, dst_sw)
        matches = [e for e in trace
                   if e.get("path") == expected
                   and r["t_start"] - 5 <= e["ts"] <= r["t_end"] + 5
                   and not e.get("fallback")]
        one_way_ms = r["ping"]["rtt_avg_ms"] / 2.0
        if matches:
            ds = [e["delay"] for e in matches]
            d_mean = sum(ds) / len(ds)
            # componente de transmision que el modelo asume (pkt 12000 bits)
            e0 = matches[0]
            trans_ms = e0["pkt_size_bits"] * sum(1.0 / c for c in e0["capacities_bps"]) * 1e3
            d_queue = d_mean - trans_ms
        else:
            d_mean = d_queue = float("nan")
        print(f"{r['src']}->{r['dst']:<7}{r['expected_hops']:<8}"
              f"{one_way_ms:<12.4f}{d_mean:<15.4f}{d_queue:<15.4f}{len(matches):<8}")
        rows.append({"pair": f"{r['src']}->{r['dst']}", "hops": r["expected_hops"],
                     "path": expected, "one_way_ms": one_way_ms,
                     "d_model_ms": d_mean, "d_queue_ms": d_queue,
                     "n_trace": len(matches),
                     "rtt": r["ping"]})
    with open("exp2_etapa_a_analysis.json", "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2)
    print("\nGuardado: exp2_etapa_a_analysis.json")


if __name__ == "__main__":
    main()
