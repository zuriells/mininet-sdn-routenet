# RouteNet-Fermi-Mininet

**Enrutamiento SDN guiado por RouteNet-Fermi**

Sistema de enrutamiento definido por software (SDN) que utiliza el modelo de
redes neuronales de grafos **RouteNet-Fermi** como función de costo para decidir
las rutas de los flujos, sobre una red emulada en Mininet de 30 conmutadores.

El modelo se **entrena con datos medidos en la propia red** —no con datos de
simulación— y su estimación de retardo es lo único que guía la decisión de
enrutamiento: sin heurísticas ni reglas escritas a mano.

## Resultados principales

| Métrica (escenarios no vistos) | Resultado |
|---|---|
| Error de estimación de retardo (MAPE) | **5.7 %** |
| Error de estimación de *jitter* (MAPE) | **0.59 %** |
| Retardo del flujo bajo congestión, frente a camino más corto | **~70× menor** |

## Estructura del proyecto

| Directorio | Contenido |
|---|---|
| `controller/` | Controlador SDN (os-ken, OpenFlow 1.3) y el adaptador de inferencia que conecta RouteNet-Fermi al lazo de decisión |
| `topology/` | Topología Mininet de 30 conmutadores y los generadores de tráfico de fondo |
| `measurement/` | Sonda UDP: mide el retardo real que sirve de verdad de entrenamiento |
| `training/` | Recolección de escenarios, construcción del *dataset*, entrenamiento y evaluación |
| `experiments/` | Experimentos de verificación del sistema |

## Inicio rápido

```bash
# 1. Dependencias
pip install -r requirements.txt

# 2. Arrancar el controlador (en la máquina que lo aloja)
export ROUTENET_FERMI_REPO=/ruta/a/RouteNet-Fermi
cd controller && ./start_controller_exp4.sh

# 3. Levantar la topología y recolectar escenarios (en la máquina Mininet)
export CONTROLLER_HOST=usuario@ip-del-controlador
sudo python3 topology/topologia_30_anillo_central.py --hosts-per-switch 1 --tc-links

# 4. Entrenar con los datos recolectados
python3 training/build_exp4_dataset.py --collect-dir <datos> --out <salida>
python3 training/train_fermi_mininet.py --data-path <salida> --metric delay --loss log_mse
```

## Configuración

El sistema se configura por variables de entorno; no hay credenciales ni rutas
absolutas en el código:

| Variable | Descripción |
|---|---|
| `ROUTENET_CONTROLLER_IP` | IP del controlador SDN al que se conectan los conmutadores |
| `ROUTENET_FERMI_REPO` | Ruta al repositorio oficial de RouteNet-Fermi |
| `ROUTENET_FERMI_DELAY_CKPT_DIR` | Directorio de *checkpoints* del modelo de retardo |
| `ROUTENET_MAX_CANDIDATE_PATHS` | Número de caminos candidatos a evaluar (por defecto 8) |
| `ROUTENET_CONGESTION_PENALTY` | Penalización heurística opcional (0 = solo decide el modelo) |

## Modelo

Este trabajo utiliza el modelo oficial **RouteNet-Fermi** sin modificar su
arquitectura, publicado por el Barcelona Neural Networking Center (UPC):

- Repositorio: <https://github.com/BNN-UPC/RouteNet-Fermi>

```
@article{ferriol2022routenet,
  title={RouteNet-Fermi: Network Modeling with Graph Neural Networks},
  author={Ferriol-Galmés, Miquel and Paillisse, Jordi and Suárez-Varela, José
          and Rusek, Krzysztof and Xiao, Shihan and Shi, Xiang and Cheng, Xiangle
          and Barlet-Ros, Pere and Cabellos-Aparicio, Albert},
  journal={arXiv preprint arXiv:2212.12070},
  year={2022}
}
```

## Licencia

Apache License 2.0 — véase [LICENSE](LICENSE).
