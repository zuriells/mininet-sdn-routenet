#!/usr/bin/env python3
"""Experimento 4 — evaluacion sobre la particion de test (escenarios nunca
vistos): pesos publicados del repo (fuera de distribucion) vs entrenados con
nuestros escenarios CBR. Sin propagacion que reconstruir (enlaces internos,
prop=0): comparacion directa contra label_delay/label_jitter."""
import argparse
import json
import os
import pickle
import re
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np

REPO = os.path.expanduser("~/RouteNet-Fermi-sparse")
DATA = os.path.expanduser("~/fermi_data")
FLOOR = 1e-3
sys.path.insert(0, REPO)
os.chdir(REPO)
import tensorflow as tf  # noqa: E402


def best_ckpt(ckpt_dir):
    best, score = None, float("inf")
    for n in os.listdir(ckpt_dir):
        if n.endswith(".index"):
            m = re.search(r"-(\d+(?:\.\d+)?)$", n[:-6])
            if m and float(m.group(1)) < score:
                best, score = n[:-6], float(m.group(1))
    return best


def evaluate(name, metric, ckpt_dir, zscores, tag):
    if metric == "delay":
        from delay_model import RouteNet_Fermi
    else:
        from jitter_model import RouteNet_Fermi
    model = RouteNet_Fermi()
    if zscores:
        model.z_score = pickle.load(open(zscores, "rb"))
    ckpt = best_ckpt(ckpt_dir)
    model.load_weights(os.path.join(ckpt_dir, ckpt)).expect_partial()
    ds = tf.data.Dataset.load(os.path.join(DATA, name, "test"), compression="GZIP")
    yt, yp = [], []
    for x in ds:
        pred = np.asarray(model(x, training=False)).reshape(-1).astype("float64")
        label = np.asarray(x[f"label_{metric}"]).reshape(-1).astype("float64")
        yt.append(label)
        yp.append(pred)
    yt, yp = np.concatenate(yt), np.concatenate(yp)
    err = np.abs(yt - yp)
    return dict(tag=tag, metric=metric, ckpt=ckpt, n=int(yt.size),
                mae_ms=float(err.mean() * 1e3),
                mape_floor=float(100 * np.mean(err / np.maximum(np.abs(yt), FLOOR))),
                ytrue_mean_ms=float(yt.mean() * 1e3),
                ypred_mean_ms=float(yp.mean() * 1e3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="mininet_fermi_exp4")
    args = ap.parse_args()
    CONFIGS = [
        ("delay", "scalability/delay/ckpt_dir", None, "publicado"),
        ("delay", "ckpt/mininet/RouteNetFermi/delay_exp4",
         "normalization/mininet/RouteNetFermi/delay_exp4/z_scores.pkl", "entrenado"),
        ("jitter", "scalability/jitter/ckpt_dir", None, "publicado"),
        ("jitter", "ckpt/mininet/RouteNetFermi/jitter_exp4",
         "normalization/mininet/RouteNetFermi/jitter_exp4/z_scores.pkl", "entrenado"),
    ]
    for metric, ckpt_dir, z, tag in CONFIGS:
        try:
            print("RESULT " + json.dumps(evaluate(args.name, metric, ckpt_dir, z, tag)),
                  flush=True)
        except Exception as exc:
            print(f"SKIP {tag}/{metric}: {exc!r}", flush=True)
