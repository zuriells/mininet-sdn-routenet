#!/usr/bin/env bash
# Bucle iperf ligero (reemplaza iperf_worker.py). Un proceso bash (~4 MB, casi
# todo compartido) en vez de un interprete Python (~17 MB).
#
# Realismo:
#  - PROTO=tcp  (default): flujos iperf3 TCP con tasa acotada (-b como pacing).
#    El trafico real es ~90% TCP y reacciona a la congestion; el UDP CBR de
#    2-20 Mbps del worker anterior no existe en redes reales.
#  - PROTO=voip: flujos UDP pequenos a 64-128 kbps con paquetes de 200 B
#    (perfil tipo RTP/VoIP), duracion de "llamada" mas larga.
#  - Pausas entre flujos con Pareto acotada (cola pesada) en vez de uniforme:
#    el agregado ON/OFF de cola pesada produce trafico autosimilar (Willinger).
#
# Uso: iperf_loop.sh NAME TARGETS BWMIN_KBPS BWMAX_KBPS FLOWDUR INTMIN INTMAX JITTER LOGFILE [PROTO]
set +e
NAME="$1"; TARGETS="$2"; BWMIN="$3"; BWMAX="$4"; FLOWDUR="$5"
INTMIN="$6"; INTMAX="$7"; JITTER="$8"; LOG="$9"; PROTO="${10:-tcp}"

IFS=',' read -ra ARR <<< "$TARGETS"
NT=${#ARR[@]}
[ "$NT" -eq 0 ] && exit 0

# jitter de arranque (fraccional) para desincronizar el thundering herd
sleep "$(awk -v j="$JITTER" 'BEGIN{srand(); print rand()*j}')"
echo "iperf_start name=$NAME proto=$PROTO targets=$NT" >> "$LOG" 2>/dev/null

# Pareto acotada: xm * u^(-1/alpha), recortada a cap. alpha=1.2 => cola pesada.
pareto_sleep() {
  awk -v xm="$1" -v cap="$2" 'BEGIN{srand(); u=rand(); if(u<1e-9)u=1e-9;
    x=xm*exp(log(u)*(-1/1.2)); if(x>cap)x=cap; print x}'
}

while true; do
  T="${ARR[$((RANDOM % NT))]}"
  if [ "$PROTO" = "voip" ]; then
    BW=$((64 + RANDOM % 65))          # 64-128 kbps tipo RTP
    DUR=$((30 + RANDOM % 91))         # llamadas de 30-120 s
    iperf3 -c "$T" -p 5201 -u -b "${BW}k" -l 200 -t "$DUR" \
      --connect-timeout 10000 >/dev/null 2>&1
  else
    if [ "$BWMAX" -gt "$BWMIN" ]; then
      BW=$((BWMIN + RANDOM % (BWMAX - BWMIN + 1)))
    else
      BW="$BWMIN"
    fi
    # TCP con pacing -b: crea congestion realista sin saturar la CPU del host
    iperf3 -c "$T" -p 5201 -b "${BW}k" -t "$FLOWDUR" \
      --connect-timeout 10000 >/dev/null 2>&1
  fi
  echo "$(date +%s) $NAME proto=$PROTO target=$T bw_kbps=${BW:-na}" >> "$LOG" 2>/dev/null
  # pausa de cola pesada (Pareto acotada a 10x el maximo nominal)
  sleep "$(pareto_sleep "$INTMIN" "$(awk -v m="$INTMAX" 'BEGIN{print m*10}')")"
done
