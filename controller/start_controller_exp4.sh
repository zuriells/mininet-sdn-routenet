#!/bin/bash
# Arranca el controlador con el modelo Fermi ENTRENADO con datos propios
# (Experimento 4): delay con log-MSE + limpieza de etiquetas, jitter propio.
# Escala 'ms' porque los modelos entrenados predicen milisegundos (los del
# paper predecian microsegundos).
#
# Uso (en el servidor): ./start_controller_exp4.sh [run_id]
#   Elige automaticamente el mejor checkpoint de delay disponible:
#   delay_exp4_v3 (limpio+deep) > delay_exp4_logmse2 > delay_exp4.
set -eu
RUN_ID="${1:-exp4-live}"
CDIR="$HOME/routenet-fermi-controller"
REPO="$HOME/RouteNet-Fermi-sparse"
CKPT="$REPO/ckpt/mininet/RouteNetFermi"

for cand in delay_exp4_v3 delay_exp4_logmse2 delay_exp4; do
  if [ -d "$CKPT/$cand" ] && ls "$CKPT/$cand"/*.index >/dev/null 2>&1; then
    DELAY_ID="mininet/RouteNetFermi/$cand"; break
  fi
done
[ -n "${DELAY_ID:-}" ] || { echo "sin checkpoint de delay entrenado"; exit 1; }
JITTER_ID="mininet/RouteNetFermi/jitter_exp4"
echo "delay=$DELAY_ID  jitter=$JITTER_ID"

cd "$CDIR"
(./stop_controller.sh || true)
mkdir -p "$CDIR/datasets/$RUN_ID"
ROUTENET_FERMI_DELAY_CKPT_DIR="ckpt/$DELAY_ID" \
ROUTENET_FERMI_DELAY_ZSCORES="normalization/$DELAY_ID/z_scores.pkl" \
ROUTENET_FERMI_JITTER_CKPT_DIR="ckpt/$JITTER_ID" \
ROUTENET_FERMI_JITTER_ZSCORES="normalization/$JITTER_ID/z_scores.pkl" \
ROUTENET_FERMI_UNITS="ms" \
ROUTENET_DATASET_ENABLED=1 ROUTENET_RUN_ID="$RUN_ID" \
ROUTENET_DATASET_DIR="$CDIR/datasets/$RUN_ID" \
ROUTENET_ROUTE_FLOW_HARD_TIMEOUT=30 \
./start_controller.sh
sleep 3
./status_controller.sh
