#!/usr/bin/env python3
"""
Experimento 1, Etapa B: invariantes de correccion sobre la traza completa
(topologia de 30 switches, varios flujos CBR concurrentes con distinta carga).

No verifica decisiones una por una (a escala es inviable); verifica
PROPIEDADES que deben cumplirse siempre si el adaptador esta bien construido:

  1. Cero fallbacks (ninguna excepcion silenciosa armando el tensor).
  2. Capacidad nominal correcta en todas las llamadas (100 Mbps).
  3. Cota fisica: D >= retardo de transmision exacto (aritmetica pura).
  4. Monotonia: la media de D no baja al aumentar el numero de saltos.
  5. Cuantifica cuantas llamadas usan el valor de respaldo sintetico de
     utilizacion (hallazgo de Etapa A: sondeo de OVS poco frecuente).

Uso: python3 verify_etapa_b.py --trace etapa_b_trace.jsonl
"""
import argparse
import json
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--pkt-size-bits", type=float, default=12000.0)
    ap.add_argument("--nominal-capacity-bps", type=float, default=1.0e8)
    args = ap.parse_args()

    entries = [json.loads(l) for l in open(args.trace, encoding="utf-8") if l.strip()]
    print(f"Traza total: {len(entries)} llamadas a predict_path_metrics")

    checks = {"fallback": 0, "capacidad_ok": 0, "capacidad_mal": 0,
              "bound_ok": 0, "bound_violado": 0}
    by_hops = defaultdict(list)
    fallback_util_hits = 0  # llamadas cuyo traffic_bps coincide con un valor
                             # de respaldo sintetico tipico (multiplos "redondos"
                             # de utilizacion * 100 Mbps: 30-42 Mbps aprox.)

    for e in entries:
        n = e["n_links"]
        by_hops[n].append(e)
        if e.get("fallback"):
            checks["fallback"] += 1
            continue

        caps = e["capacities_bps"]
        if all(abs(c - args.nominal_capacity_bps) < 1.0 for c in caps):
            checks["capacidad_ok"] += 1
        else:
            checks["capacidad_mal"] += 1
            print(f"  [!] capacidad inesperada ({n} saltos): {caps}")

        pkt_bits = e.get("pkt_size_bits", args.pkt_size_bits)
        trans_delay_s = pkt_bits * sum(1.0 / c for c in caps)
        unit_scale = 1e3 if e.get("units") == "ms" else 1e6
        trans_delay_scaled = trans_delay_s * unit_scale
        d = e["delay"]
        if d >= trans_delay_scaled - 1e-9:
            checks["bound_ok"] += 1
        else:
            checks["bound_violado"] += 1
            print(f"  [!] D={d:.6f} < minimo fisico {trans_delay_scaled:.6f} ({n} saltos)")

        mtp = e.get("mean_throughput_mbps", 0.0)
        if 25.0 <= mtp <= 45.0:  # rango tipico de min(0.9, 0.3+n*0.02)*100 para n=0..7 vecinos aprox
            fallback_util_hits += 1

    print("\n--- resumen de verificaciones estructurales ---")
    for k, v in checks.items():
        print(f"  {k}: {v}")

    total_no_fb = sum(len(v) for v in by_hops.values()) - checks["fallback"]
    print(f"\n--- posibles lecturas de respaldo sintetico (0.38 aprox.) ---")
    print(f"  {fallback_util_hits}/{total_no_fb} llamadas "
          f"({100*fallback_util_hits/max(1,total_no_fb):.1f}%) con throughput en "
          f"[25,45] Mbps -- rango del valor de respaldo, no de nuestras tasas "
          f"reales (300 Kbps / 3 Mbps)")

    print("\n--- monotonia: D medio por numero de saltos ---")
    prev_mean = None
    monotonic = True
    for n in sorted(by_hops):
        ds = [e["delay"] for e in by_hops[n] if not e.get("fallback")]
        if not ds:
            continue
        mean_d = sum(ds) / len(ds)
        flag = ""
        if prev_mean is not None and mean_d < prev_mean:
            monotonic = False
            flag = "  <-- baja respecto al anterior"
        print(f"  {n} saltos: n={len(ds)}  D medio={mean_d:.4f}  "
              f"min={min(ds):.4f}  max={max(ds):.4f}{flag}")
        prev_mean = mean_d

    print("\n--- CONCLUSION ---")
    struct_ok = (checks["fallback"] == 0 and checks["capacidad_mal"] == 0
                and checks["bound_violado"] == 0)
    print(f"Correccion estructural (fallback/capacidad/cota fisica): "
          f"{'PASA' if struct_ok else 'FALLA'}")
    print(f"Monotonia D vs saltos: {'SI' if monotonic else 'NO estrictamente'}")
    print(f"Trafico en vivo confiable: "
          f"{'NO' if fallback_util_hits/max(1,total_no_fb) > 0.1 else 'SI'} "
          f"(ver hallazgo de Etapa A sobre sondeo de OVS)")


if __name__ == "__main__":
    main()
