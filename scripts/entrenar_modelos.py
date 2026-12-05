# -*- coding: utf-8 -*-
"""
entrenar_modelos.py - HT-02: Entrenamiento y evaluacion de dos modelos.

Arquitecturas:
  A) Sequential  : backbone MobileNetV2 (transfer learning, congelado)
                   + GlobalAveragePooling + Dense(128) + Dropout + Dense(3)
  B) Functional  : mismo backbone MobileNetV2 + cabeza mas profunda
                   (GlobalAveragePooling + Dense(64) + Dropout + Dense(32)
                    + Dropout + Dense(3))

Mismo dataset, mismo preprocesamiento (resize 224, [0,1] -> [-1,1]),
mismo orden de etiquetas CLASES = [papel, plastico, metal], semillas fijas.

Uso:
  python scripts/entrenar_modelos.py --root datos --inventario resultados/metricas/inventario_datos.csv
  python scripts/entrenar_modelos.py --root datos_prueba --inventario resultados/metricas/inventario_datos.csv --epocas 15
"""

import argparse
import json
import platform
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from keras import layers
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Configuracion global
# ---------------------------------------------------------------------------
CLASES = ["papel", "plastico", "metal"]
CLASE_A_IDX = {c: i for i, c in enumerate(CLASES)}
TAMANO_ENTRADA = (224, 224)
SEMILLA = 42
BATCH_SIZE = 16
EPOCAS = 30
PACIENCIA = 8
LR = 1e-3

RAIZ = Path(__file__).resolve().parent.parent
MODELOS_DIR = RAIZ / "modelos" / "keras"
GRAFICOS_DIR = RAIZ / "resultados" / "graficos"
METRICAS_DIR = RAIZ / "resultados" / "metricas"
PREDICCIONES_DIR = RAIZ / "resultados" / "predicciones"

COLOR_CLASE = {"papel": "#1B4965", "plastico": "#2A9D8F", "metal": "#6D6875"}
COLOR_TEXTO = "#14213D"


def configurar_semillas(semilla=SEMILLA):
    random.seed(semilla)
    np.random.seed(semilla)
    tf.random.set_seed(semilla)


def configurar_estilo():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#D8D8D2", "axes.labelcolor": COLOR_TEXTO,
        "axes.titlecolor": COLOR_TEXTO, "xtick.color": COLOR_TEXTO,
        "ytick.color": COLOR_TEXTO, "text.color": COLOR_TEXTO,
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.labelsize": 10, "legend.frameon": False,
        "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
    })


# ---------------------------------------------------------------------------
# Carga de datos
# ---------------------------------------------------------------------------
def cargar_inventario(csv_path: Path, root: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["ruta_absoluta"] = df["ruta_relativa"].apply(lambda r: str(root / r))
    faltan = [r for r in df["ruta_absoluta"] if not Path(r).exists()]
    if faltan:
        print(f"ADVERTENCIA: {len(faltan)} rutas del inventario no existen.")
        df = df[~df["ruta_absoluta"].isin(faltan)]
    return df


def _cargar_imagen(ruta, etiqueta):
    """Lee imagen con OpenCV (robusto ante jpg/png/webp), devuelve tensor."""
    img_bytes = tf.io.read_file(ruta)
    img = tf.io.decode_image(img_bytes, channels=3, expand_animations=False)
    img = tf.image.resize(img, TAMANO_ENTRADA)
    img = tf.cast(img, tf.float32) / 255.0
    # MobileNetV2 espera [-1, 1]; se aplica a AMBOS modelos (mismo preproc.)
    img = img * 2.0 - 1.0
    return img, tf.cast(etiqueta, tf.int32)


def _aumentar(img, etiqueta):
    """Aumento de datos SOLO para entrenamiento (geometrico + fotometrico)."""
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_brightness(img, max_delta=0.08)
    img = tf.image.random_contrast(img, lower=0.85, upper=1.15)
    img = tf.clip_by_value(img, -1.0, 1.0)
    return img, etiqueta


def crear_datasets(df: pd.DataFrame):
    """Devuelve (train_ds, val_ds, test_ds). La validacion se separa del
    conjunto de entrenamiento (80/20 estratificado); el test nunca se toca."""
    rng = np.random.default_rng(SEMILLA)
    rutas, etiquetas = df["ruta_absoluta"].tolist(), \
        df["clase"].map(CLASE_A_IDX).to_numpy()

    # split train/val estratificado desde el grupo 'entrenamiento'
    mascara_train = (df["grupo"] == "entrenamiento").to_numpy()
    rutas_tr = np.array(rutas)[mascara_train]
    eti_tr = etiquetas[mascara_train]
    rutas_te = np.array(rutas)[~mascara_train]
    eti_te = etiquetas[~mascara_train]

    idx = np.arange(len(rutas_tr))
    idx = idx[rng.permutation(len(idx))]
    # 20% validacion estratificada aproximada por clase
    val_idx = []
    for c in range(len(CLASES)):
        idx_c = idx[eti_tr[idx] == c]
        n_val = max(1, int(round(len(idx_c) * 0.2)))
        val_idx.extend(idx_c[:n_val].tolist())
    val_idx = set(val_idx)
    tr_idx = [i for i in idx if i not in val_idx]

    rutas_tr_f = rutas_tr[tr_idx]; eti_tr_f = eti_tr[tr_idx]
    rutas_val = rutas_tr[list(val_idx)]; eti_val = eti_tr[list(val_idx)]

    ds_tr = tf.data.Dataset.from_tensor_slices((rutas_tr_f, eti_tr_f))
    ds_tr = ds_tr.map(_cargar_imagen,
                      num_parallel_calls=tf.data.AUTOTUNE)
    ds_tr = ds_tr.map(_aumentar, num_parallel_calls=tf.data.AUTOTUNE)
    ds_tr = ds_tr.shuffle(len(rutas_tr_f), seed=SEMILLA,
                          reshuffle_each_iteration=True)
    ds_tr = ds_tr.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    ds_val = tf.data.Dataset.from_tensor_slices((rutas_val, eti_val))
    ds_val = ds_val.map(_cargar_imagen,
                        num_parallel_calls=tf.data.AUTOTUNE)
    ds_val = ds_val.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    ds_te = tf.data.Dataset.from_tensor_slices((rutas_te, eti_te))
    ds_te = ds_te.map(_cargar_imagen,
                      num_parallel_calls=tf.data.AUTOTUNE)
    ds_te = ds_te.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    print(f"Train: {len(rutas_tr_f)} | Val: {len(rutas_val)} | Test: {len(rutas_te)}")
    return ds_tr, ds_val, ds_te


# ---------------------------------------------------------------------------
# Arquitecturas
# ---------------------------------------------------------------------------
def _backbone_mobilenet():
    base = keras.applications.MobileNetV2(
        weights="imagenet", include_top=False,
        input_shape=(*TAMANO_ENTRADA, 3))
    base.trainable = False  # congelada inicialmente
    return base


def construir_sequential():
    modelo = keras.Sequential([
        keras.Input(shape=(*TAMANO_ENTRADA, 3)),
        _backbone_mobilenet(),
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(len(CLASES), activation="softmax", name="salida"),
    ], name="sequential_mobilenetv2")
    return modelo


def construir_functional():
    entrada = keras.Input(shape=(*TAMANO_ENTRADA, 3), name="entrada")
    x = _backbone_mobilenet()(entrada)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(64, activation="relu", name="dense_64")(x)
    x = layers.Dropout(0.3, name="dropout_1")(x)
    x = layers.Dense(32, activation="relu", name="dense_32")(x)
    x = layers.Dropout(0.2, name="dropout_2")(x)
    salida = layers.Dense(len(CLASES), activation="softmax", name="salida")(x)
    return keras.Model(entrada, salida, name="functional_mobilenetv2")


CONSTRUCTORES = {
    "sequential": construir_sequential,
    "functional": construir_functional,
}


# ---------------------------------------------------------------------------
# Entrenamiento y evaluacion
# ---------------------------------------------------------------------------
def entrenar(nombre, constructor, ds_tr, ds_val, epocas, fine_tuning=False):
    modelo = constructor()
    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=PACIENCIA, restore_best_weights=True,
            verbose=1),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5,
            verbose=1),
    ]
    historial = modelo.fit(
        ds_tr, validation_data=ds_val, epochs=epocas,
        callbacks=callbacks, verbose=1,
    )
    if fine_tuning:
        # fine-tuning: descongelar ultimas capas del backbone
        # el backbone es la sub-capa que es un keras.Model (MobileNetV2)
        base = next(l for l in modelo.layers if isinstance(l, keras.Model))
        base.trainable = True
        # congelar todo excepto las ultimas 30 capas
        for capa in base.layers[:-30]:
            capa.trainable = False
        modelo.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-4),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"])
        historial_ft = modelo.fit(
            ds_tr, validation_data=ds_val, epochs=max(5, epocas // 3),
            callbacks=callbacks, verbose=1)
        for k, v in historial_ft.history.items():
            historial.history.setdefault("ft_" + k, []).extend(v)
    return modelo, historial


def predecir(modelo, ds_te):
    y_true, y_prob = [], []
    for imgs, etiquetas in ds_te:
        probs = modelo.predict(imgs, verbose=0)
        y_prob.append(probs)
        y_true.append(etiquetas.numpy())
    return np.concatenate(y_true), np.concatenate(y_prob)


def metricas_test(y_true, y_prob):
    y_pred = np.argmax(y_prob, axis=1)
    acc = float(np.mean(y_pred == y_true))
    prec = precision_score(y_true, y_pred, average=None,
                           labels=list(range(len(CLASES))), zero_division=0)
    rec = recall_score(y_true, y_pred, average=None,
                       labels=list(range(len(CLASES))), zero_division=0)
    f1 = f1_score(y_true, y_pred, average=None,
                  labels=list(range(len(CLASES))), zero_division=0)
    f1_macro = float(f1_score(y_true, y_pred, average="macro",
                              labels=list(range(len(CLASES))),
                     zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASES))))
    reporte = classification_report(
        y_true, y_pred, target_names=CLASES, labels=list(range(len(CLASES))),
        zero_division=0, output_dict=True)
    return {
        "accuracy_test": acc,
        "precision_por_clase": dict(zip(CLASES, prec.tolist())),
        "recall_por_clase": dict(zip(CLASES, rec.tolist())),
        "f1_por_clase": dict(zip(CLASES, f1.tolist())),
        "f1_macro": f1_macro,
        "matriz_confusion": cm.tolist(),
        "reporte_clasificacion": reporte,
        "y_true": y_true.tolist(),
        "y_pred": y_pred.tolist(),
        "y_prob": np.round(y_prob, 6).tolist(),
    }


# ---------------------------------------------------------------------------
# Graficos
# ---------------------------------------------------------------------------
def graficar_historial(nombre, historial, salida):
    hist = {k: v for k, v in historial.history.items()
            if not k.startswith("ft_")}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(hist["accuracy"], label="Entrenamiento", color="#1B4965")
    axes[0].plot(hist["val_accuracy"], label="Validacion", color="#E76F51")
    axes[0].set_title(f"Accuracy - {nombre}")
    axes[0].set_xlabel("Epoca"); axes[0].set_ylabel("Accuracy")
    axes[0].legend(); axes[0].grid(alpha=0.25)
    axes[1].plot(hist["loss"], label="Entrenamiento", color="#1B4965")
    axes[1].plot(hist["val_loss"], label="Validacion", color="#E76F51")
    axes[1].set_title(f"Perdida - {nombre}")
    axes[1].set_xlabel("Epoca"); axes[1].set_ylabel("Loss")
    axes[1].legend(); axes[1].grid(alpha=0.25)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(salida / f"ht02_curvas_{nombre}.png")
    plt.close(fig)


def graficar_cm(nombre, cm, salida):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASES)), [c.capitalize() for c in CLASES])
    ax.set_yticks(range(len(CLASES)), [c.capitalize() for c in CLASES])
    ax.set_xlabel("Predicha"); ax.set_ylabel("Real")
    ax.set_title(f"Matriz de confusion - {nombre}")
    vmax = cm.max() if cm.max() > 0 else 1
    for i in range(len(CLASES)):
        for j in range(len(CLASES)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > vmax * 0.6 else COLOR_TEXTO,
                    fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(salida / f"ht02_matriz_confusion_{nombre}.png")
    plt.close(fig)
    pd.DataFrame(cm, index=CLASES, columns=CLASES).to_csv(
        METRICAS_DIR / f"matriz_confusion_{nombre}.csv",
        encoding="utf-8-sig")


def graficar_comparacion(resultados, salida):
    nombres = list(resultados.keys())
    # accuracy global
    fig, ax = plt.subplots(figsize=(6, 4))
    vals = [resultados[n]["accuracy_test"] for n in nombres]
    barras = ax.bar(nombres, [v * 100 for v in vals],
                    color=["#1B4965", "#2A9D8F"], width=0.5)
    for b, v in zip(barras, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 100 + 1,
                f"{v*100:.1f}%", ha="center", fontweight="bold")
    ax.axhline(85, color="#E76F51", linestyle="--", linewidth=1.2,
               label="Meta 85%")
    ax.set_ylabel("Accuracy en prueba (%)")
    ax.set_title("Comparacion de accuracy entre modelos")
    ax.set_ylim(0, 105); ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(salida / "ht02_comparacion_accuracy.png")
    plt.close(fig)

    # precision/recall/f1 por clase: barras agrupadas modelo x metrica
    metricas = ["precision_por_clase", "recall_por_clase", "f1_por_clase"]
    etiquetas = ["Precision", "Recall", "F1"]
    colores = {"sequential": "#1B4965", "functional": "#2A9D8F"}
    fig, ax = plt.subplots(figsize=(10, 5))
    n_barras = len(nombres) * len(etiquetas)
    x = np.arange(len(CLASES))
    w = 0.8 / n_barras
    k = 0
    for n in nombres:
        for m, lab in enumerate(etiquetas):
            vals = [resultados[n][metricas[m]][c] * 100 for c in CLASES]
            offset = (k - (n_barras - 1) / 2) * w
            ax.bar(x + offset, vals, w * 0.92, color=colores.get(n, "#888"),
                   label=f"{n} - {lab}", alpha=0.9 if m == 2 else 0.65)
            k += 1
    ax.set_xticks(x, [c.capitalize() for c in CLASES])
    ax.set_ylabel("Score (%)")
    ax.set_title("Precision, Recall y F1-score por clase")
    ax.set_ylim(0, 105)
    ax.legend(ncol=3, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(salida / "ht02_metricas_por_clase.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--inventario",
                   default=str(METRICAS_DIR / "inventario_datos.csv"))
    p.add_argument("--epocas", type=int, default=EPOCAS)
    p.add_argument("--solo", choices=list(CONSTRUCTORES) + ["ambos"],
                   default="ambos")
    p.add_argument("--fine-tuning", action="store_true")
    args = p.parse_args()

    configurar_semillas()
    configurar_estilo()
    t0 = time.time()
    MODELOS_DIR.mkdir(parents=True, exist_ok=True)
    GRAFICOS_DIR.mkdir(parents=True, exist_ok=True)
    METRICAS_DIR.mkdir(parents=True, exist_ok=True)
    PREDICCIONES_DIR.mkdir(parents=True, exist_ok=True)

    root = Path(args.root)
    df = cargar_inventario(Path(args.inventario), root)
    if df.empty:
        print("ERROR: inventario vacio o rutas inexistentes.")
        sys.exit(1)

    ds_tr, ds_val, ds_te = crear_datasets(df)

    objetivos = list(CONSTRUCTORES) if args.solo == "ambos" else [args.solo]
    resultados = {}
    for nombre in objetivos:
        print(f"\n===== Entrenando modelo '{nombre}' =====")
        modelo, historial = entrenar(nombre, CONSTRUCTORES[nombre],
                                     ds_tr, ds_val, args.epocas,
                                     fine_tuning=args.fine_tuning)
        ruta_modelo = MODELOS_DIR / f"{nombre}.keras"
        modelo.save(str(ruta_modelo))
        print(f"Modelo guardado: {ruta_modelo}")

        y_true, y_prob = predecir(modelo, ds_te)
        met = metricas_test(y_true, y_prob)
        met["modelo"] = nombre
        met["epocas_ejecutadas"] = len(historial.history["loss"])
        resultados[nombre] = met

        (METRICAS_DIR / f"metricas_{nombre}.json").write_text(
            json.dumps({k: v for k, v in met.items()
                        if k not in ("y_true", "y_pred", "y_prob")},
                       indent=2, ensure_ascii=False), encoding="utf-8")
        pd.DataFrame({"real": [CLASES[i] for i in met["y_true"]],
                      "predicha": [CLASES[i] for i in met["y_pred"]],
                      **{f"prob_{c}": [row[CLASE_A_IDX[c]] for row in
                                       met["y_prob"]] for c in CLASES}}
                     ).to_csv(PREDICCIONES_DIR / f"predicciones_{nombre}.csv",
                              index=False, encoding="utf-8-sig")

        graficar_historial(nombre, historial, GRAFICOS_DIR)
        graficar_cm(nombre, met["matriz_confusion"], GRAFICOS_DIR)
        print(f"Accuracy test: {met['accuracy_test']*100:.1f}% | "
              f"Macro F1: {met['f1_macro']*100:.1f}%")

    if len(resultados) > 1:
        graficar_comparacion(resultados, GRAFICOS_DIR)

    config = {
        "clases": CLASES,
        "tamano_entrada": list(TAMANO_ENTRADA),
        "preprocesamiento": "resize 224x224, /255, luego x*2-1 (rango [-1,1])",
        "aumento_datos": "flip horizontal, brillo, contraste (solo train)",
        "backbone": "MobileNetV2 imagenet, congelado",
        "semilla": SEMILLA, "batch_size": BATCH_SIZE,
        "epocas_max": args.epocas, "paciencia": PACIENCIA, "lr": LR,
        "fine_tuning": args.fine_tuning,
        "tensorflow": tf.__version__, "keras": keras.__version__,
        "dispositivo": "CPU",
    }
    (METRICAS_DIR / "config_entrenamiento.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    resumen = {n: {"accuracy": r["accuracy_test"], "f1_macro": r["f1_macro"]}
               for n, r in resultados.items()}
    (METRICAS_DIR / "resumen_modelos.json").write_text(
        json.dumps(resumen, indent=2), encoding="utf-8")
    print(f"\nResumen: {json.dumps(resumen, indent=2)}")
    print(f"Tiempo total: {time.time()-t0:.1f} s")


if __name__ == "__main__":
    import os
    main()
