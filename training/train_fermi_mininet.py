#!/usr/bin/env python3
"""
Entrena RouteNet-Fermi (delay_model.py / jitter_model.py OFICIALES, sin
modificar) sobre el dataset generado por build_fermi_dataset.py.

Los z-scores vienen incrustados en el __init__ del modelo (calculados con los
datasets de simulacion del repo); aqui se recalculan con los datos propios y se
SOBREESCRIBE el atributo model.z_score antes de la primera traza — el archivo
oficial queda intacto. Se guardan en normalization/<id>/z_scores.pkl para que
el adaptador de inferencia use los mismos.

Perdida: MAPE con piso (mismo remedio que en el pipeline anterior: los targets
diminutos —host-host en microsegundos— explotan la MAPE estandar).

Uso:
  python train_fermi_mininet.py --repo ~/RouteNet-Fermi-sparse \
    --data-path ~/fermi_data --name mininet_fermi_real1h --metric delay \
    --model-id mininet/RouteNetFermi/delay_real1h --epochs 100 --loss-floor 0.001
"""

import argparse
import inspect
import os
import pickle
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np

Z_FIELDS = ["traffic", "packets", "eq_lambda", "avg_pkts_lambda",
            "exp_max_factor", "pkts_lambda_on", "avg_t_off", "avg_t_on",
            "ar_a", "sigma", "capacity", "queue_size"]


def compute_z_scores(ds, max_samples=400):
    acc = {f: [] for f in Z_FIELDS}
    for i, x in enumerate(ds):
        if i >= max_samples:
            break
        for f in Z_FIELDS:
            acc[f].append(np.asarray(x[f]).reshape(-1))
    z = {}
    for f, chunks in acc.items():
        vals = np.concatenate(chunks) if chunks else np.zeros(1, np.float32)
        std = float(np.std(vals))
        # std=0 (features constantes: colas identicas, params CBR en 0) -> 1.0
        z[f] = [float(np.mean(vals)), std if std > 0 else 1.0]
    return z


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default=os.path.expanduser("~/RouteNet-Fermi-sparse"))
    p.add_argument("--data-path", required=True)
    p.add_argument("--name", default="mininet_fermi")
    p.add_argument("--metric", choices=["delay", "jitter"], default="delay")
    p.add_argument("--model-id", default=None)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--loss-floor", type=float, default=0.001, dest="loss_floor")
    p.add_argument("--loss", choices=["mape_floor", "log_mse"], default="mape_floor",
                   help="mape_floor: MAPE con piso (dominado por targets pequenos). "
                        "log_mse: MSE en espacio log (balancea escalas: cada orden de "
                        "magnitud pesa igual -> captura la cola congestionada).")
    p.add_argument("--resume-ckpt", default=None, dest="resume_ckpt")
    p.add_argument("--initial-epoch", type=int, default=0, dest="initial_epoch")
    args = p.parse_args()

    sys.path.insert(0, args.repo)
    os.chdir(args.repo)
    import tensorflow as tf
    if args.metric == "delay":
        from delay_model import RouteNet_Fermi
    else:
        from jitter_model import RouteNet_Fermi

    tf.random.set_seed(1)
    np.random.seed(1)
    model_id = args.model_id or f"mininet/RouteNetFermi/{args.metric}"
    label_key = f"label_{args.metric}"

    def to_xy(x):
        return x, x[label_key]

    base = os.path.join(args.data_path, args.name)
    ds_train = tf.data.Dataset.load(os.path.join(base, "training"), compression="GZIP")
    z_scores = compute_z_scores(ds_train)
    ds_train = ds_train.map(to_xy).shuffle(1000, seed=1, reshuffle_each_iteration=True).repeat()
    try:
        ds_val = tf.data.Dataset.load(os.path.join(base, "validation"), compression="GZIP").map(to_xy)
        next(iter(ds_val))
    except Exception:
        ds_val = None
        print("AVISO: sin validacion.")

    norm_dir = os.path.join("normalization", model_id)
    os.makedirs(norm_dir, exist_ok=True)
    with open(os.path.join(norm_dir, "z_scores.pkl"), "wb") as fh:
        pickle.dump(z_scores, fh)
    print("z_scores propios:", z_scores)

    model = RouteNet_Fermi()
    model.z_score = z_scores      # override ANTES de la primera traza; archivo intacto

    floor = float(args.loss_floor)
    if args.loss == "log_mse":
        # MSE en espacio log: da IGUAL peso a cada orden de magnitud del target.
        # Con MAPE-con-piso, un flujo congestionado (58 ms) que se predice como 0
        # genera gradiente ~1/58ms (diminuto) mientras un flujo ligero genera
        # ~1/1ms; el 85% de flujos son ligeros -> la cola congestionada se
        # ignora (Hallazgo 8). En log-space, predecir 0 para 58 ms produce un
        # error enorme (log(58/eps)) igual que predecir 0.001 para 0.04 ms:
        # las escalas se equilibran. eps = piso para acotar el log por abajo.
        eps = max(floor, 1e-6)
        def loss_fn(y_true, y_pred):
            yt = tf.maximum(y_true, 0.0) + eps
            yp = tf.maximum(y_pred, 0.0) + eps
            return tf.reduce_mean(tf.square(tf.math.log(yt) - tf.math.log(yp)))
    elif floor > 0:
        def loss_fn(y_true, y_pred):
            denom = tf.maximum(tf.abs(y_true), floor)
            return 100.0 * tf.reduce_mean(tf.abs(y_true - y_pred) / denom)
    else:
        loss_fn = tf.keras.losses.MeanAbsolutePercentageError()
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr, clipnorm=1.0),
                  loss=loss_fn)
    if args.resume_ckpt:
        model.load_weights(args.resume_ckpt).expect_partial()
        print("Reanudando pesos desde:", args.resume_ckpt, "| epoca inicial:", args.initial_epoch)

    ckpt_dir = os.path.join("ckpt", model_id)
    os.makedirs(ckpt_dir, exist_ok=True)
    steps = 200
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(ckpt_dir, "{epoch:02d}-{val_loss:.4f}")
            if ds_val is not None else os.path.join(ckpt_dir, "{epoch:02d}-{loss:.4f}"),
            save_weights_only=True, save_freq="epoch", verbose=1),
        tf.keras.callbacks.TerminateOnNaN(),
        tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=10, cooldown=3,
                                             monitor="loss", mode="min", verbose=1),
    ]
    if ds_val is not None:
        es_kwargs = dict(monitor="val_loss", patience=args.patience,
                         restore_best_weights=True)
        if "start_from_epoch" in inspect.signature(
                tf.keras.callbacks.EarlyStopping.__init__).parameters:
            es_kwargs["start_from_epoch"] = 4
        callbacks.append(tf.keras.callbacks.EarlyStopping(**es_kwargs))

    model.fit(ds_train, epochs=args.epochs, steps_per_epoch=steps,
              initial_epoch=args.initial_epoch,
              validation_data=ds_val, callbacks=callbacks, verbose=2)
    print("ENTRENAMIENTO COMPLETO. ckpt en:", ckpt_dir, " z_scores en:", norm_dir)


if __name__ == "__main__":
    main()
