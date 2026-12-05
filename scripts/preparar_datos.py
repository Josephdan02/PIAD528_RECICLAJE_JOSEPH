# -*- coding: utf-8 -*-
"""
preparar_datos.py - HT-01: Inventario y preparacion del dataset.

Genera:
  - CSV de inventario en resultados/metricas/inventario_datos.csv
  - Graficos en resultados/graficos/ht01_*.png
  - Reporte de ejecucion en consola y resultados/metricas/reporte_ht01.txt

Uso:
  python scripts/preparar_datos.py [--root datos] [--semilla 42]
"""

import argparse
import hashlib
import json
import os
import platform
import socket
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Configuracion
# ---------------------------------------------------------------------------
CLASES = ["papel", "plastico", "metal"]  # orden fijo de etiquetas
EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SEMILLA_DEFECTO = 42
PROPORCION_PRUEBA = 0.25  # 5 de 20 = 25%

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
GRAFICOS_DIR = RAIZ_PROYECTO / "resultados" / "graficos"
METRICAS_DIR = RAIZ_PROYECTO / "resultados" / "metricas"

# Paleta institucional RECYCLE VISION AI
COLOR_CLASE = {"papel": "#1B4965", "plastico": "#2A9D8F", "metal": "#6D6875"}
COLOR_FONDO = "#F7F7F5"
COLOR_TEXTO = "#14213D"


def configurar_estilo_graficos():
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#D8D8D2",
            "axes.labelcolor": COLOR_TEXTO,
            "axes.titlecolor": COLOR_TEXTO,
            "xtick.color": COLOR_TEXTO,
            "ytick.color": COLOR_TEXTO,
            "text.color": COLOR_TEXTO,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.frameon": False,
            "figure.dpi": 150,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
        }
    )


def hash_archivo(ruta: Path, bloque=65536) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        while True:
            datos = f.read(bloque)
            if not datos:
                break
            h.update(datos)
    return h.hexdigest()


def inspeccionar_imagen(ruta: Path):
    """Devuelve dict con metadatos o None si el archivo no es imagen valida."""
    try:
        img = cv2.imread(str(ruta), cv2.IMREAD_UNCHANGED)
        if img is None:
            return None
        alto, ancho = img.shape[:2]
        canales = img.shape[2] if img.ndim == 3 else 1
        formato = ruta.suffix.lower().lstrip(".")
        return {
            "ancho": int(ancho),
            "alto": int(alto),
            "canales": int(canales),
            "formato": formato,
            "bytes": ruta.stat().st_size,
        }
    except Exception:
        return None


def particionar(df: pd.DataFrame, semilla: int) -> pd.DataFrame:
    """Division reproducible 75/25 por clase (entrenamiento/prueba)."""
    rng = np.random.default_rng(semilla)
    asignaciones = {}
    for clase in CLASES:
        idx = df.index[df["clase"] == clase].to_numpy()
        idx = idx[rng.permutation(len(idx))]
        n = len(idx)
        n_prueba = int(round(n * PROPORCION_PRUEBA))
        n_prueba = max(1, min(n_prueba, n - 1)) if n > 1 else 0
        prueba = set(idx[:n_prueba].tolist())
        for i in idx:
            asignaciones[i] = "prueba" if i in prueba else "entrenamiento"
    return df.index.map(asignaciones)


def generar_graficos(df: pd.DataFrame, salida: Path):
    salida.mkdir(parents=True, exist_ok=True)

    # 1. Distribucion por clase
    conteo_clase = df["clase"].value_counts().reindex(CLASES)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    barras = ax.bar(
        [c.capitalize() for c in CLASES],
        conteo_clase.values,
        color=[COLOR_CLASE[c] for c in CLASES],
        width=0.55,
    )
    for b, v in zip(barras, conteo_clase.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.4, str(v),
                ha="center", fontweight="bold")
    ax.set_title("Distribucion de imagenes por clase")
    ax.set_ylabel("Numero de imagenes")
    ax.set_ylim(0, max(conteo_clase.values) * 1.15)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(salida / "ht01_distribucion_clases.png")
    plt.close(fig)

    # 2. Entrenamiento vs prueba por clase
    tabla = df.pivot_table(index="clase", columns="grupo", values="archivo",
                           aggfunc="count", fill_value=0)
    tabla = tabla.reindex(CLASES)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(len(CLASES))
    w = 0.35
    ax.bar(x - w / 2, tabla.get("entrenamiento", 0), w,
           label="Entrenamiento", color="#1B4965")
    ax.bar(x + w / 2, tabla.get("prueba", 0), w,
           label="Prueba", color="#E76F51")
    for xi, (tr, te) in enumerate(zip(tabla.get("entrenamiento", 0),
                                      tabla.get("prueba", 0))):
        ax.text(xi - w / 2, tr + 0.2, str(tr), ha="center", fontweight="bold")
        ax.text(xi + w / 2, te + 0.2, str(te), ha="center", fontweight="bold")
    ax.set_xticks(x, [c.capitalize() for c in CLASES])
    ax.set_title("Division entrenamiento / prueba por clase")
    ax.set_ylabel("Numero de imagenes")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(salida / "ht01_split_entrenamiento_prueba.png")
    plt.close(fig)

    # 3. Dimensiones de las imagenes (ancho vs alto)
    fig, ax = plt.subplots(figsize=(7, 5))
    for clase in CLASES:
        sub = df[df["clase"] == clase]
        ax.scatter(sub["ancho"], sub["alto"], s=28, alpha=0.75,
                   label=clase.capitalize(), color=COLOR_CLASE[clase],
                   edgecolors="white", linewidth=0.4)
    ax.set_xlabel("Ancho (px)")
    ax.set_ylabel("Alto (px)")
    ax.set_title("Dimensiones de las fotografias")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.savefig(salida / "ht01_dimensiones.png")
    plt.close(fig)

    # 4. Distribucion general del dataset
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    areas = df["ancho"] * df["alto"]
    canales = df["canales"].astype(str)
    axes[0].hist(areas / 1e6, bins=12, color="#1B4965", edgecolor="white")
    axes[0].set_xlabel("Area de la imagen (MP)")
    axes[0].set_ylabel("Frecuencia")
    axes[0].set_title("Resolucion en megapixeles")
    ejes_x = np.arange(len(canales.unique()))
    vals = canales.value_counts().reindex(canales.unique()).values
    axes[1].bar(ejes_x, vals, color="#2A9D8F", width=0.5)
    axes[1].set_xticks(ejes_x, [f"{c} canal(es)" for c in canales.unique()])
    axes[1].set_ylabel("Frecuencia")
    axes[1].set_title("Canales de color")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Distribucion general del dataset", fontweight="bold", y=1.02)
    fig.savefig(salida / "ht01_distribucion_general.png", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(RAIZ_PROYECTO / "datos"))
    parser.add_argument("--semilla", type=int, default=SEMILLA_DEFECTO)
    args = parser.parse_args()

    t0 = time.time()
    GRAFICOS_DIR.mkdir(parents=True, exist_ok=True)
    METRICAS_DIR.mkdir(parents=True, exist_ok=True)
    configurar_estilo_graficos()

    root = Path(args.root)
    filas, errores, duplicados = [], [], []
    hashes_vistos = {}

    for clase in CLASES:
        carpeta = root / clase
        if not carpeta.is_dir():
            errores.append(f"Carpeta inexistente: {carpeta}")
            continue
        for ruta in sorted(carpeta.iterdir()):
            if ruta.suffix.lower() not in EXTENSIONES:
                continue
            meta = inspeccionar_imagen(ruta)
            rel = ruta.relative_to(root).as_posix()
            if meta is None:
                errores.append(f"Imagen invalida/corrupta: {rel}")
                continue
            h = hash_archivo(ruta)
            if h in hashes_vistos:
                duplicados.append(
                    f"{rel} duplicado de {hashes_vistos[h]} (md5/sha256)")
            else:
                hashes_vistos[h] = rel
            filas.append({
                "clase": clase,
                "archivo": ruta.name,
                "ruta_relativa": rel,
                "ancho": meta["ancho"],
                "alto": meta["alto"],
                "canales": meta["canales"],
                "formato": meta["formato"],
                "bytes": meta["bytes"],
                "sha256": h[:16],
            })

    df = pd.DataFrame(filas)
    if df.empty:
        print("ERROR: no se encontraron imagenes validas.")
        sys.exit(1)

    df["grupo"] = particionar(df, args.semilla)
    df = df.sort_values(["clase", "grupo", "archivo"]).reset_index(drop=True)

    csv_path = METRICAS_DIR / "inventario_datos.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    generar_graficos(df, GRAFICOS_DIR)

    # ---------------- Reporte ----------------
    lineas = []
    lineas.append("=" * 64)
    lineas.append("RECYCLE VISION AI - HT-01: REPORTE DE PREPARACION DE DATOS")
    lineas.append("=" * 64)
    lineas.append(f"Fecha/hora      : {datetime.now().isoformat(timespec='seconds')}")
    lineas.append(f"Sistema         : {platform.system()} {platform.release()}")
    lineas.append(f"Procesador      : {platform.processor()}")
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices("GPU")
        lineas.append(f"GPU (TF)        : {gpus if gpus else 'no disponible (CPU)'}")
    except Exception:
        lineas.append("GPU (TF)        : no consultable")
    try:
        import psutil  # opcional
        vm = psutil.virtual_memory()
        lineas.append(f"RAM total/dispo : {vm.total/1e9:.1f} GB / {vm.available/1e9:.1f} GB")
    except Exception:
        lineas.append("RAM             : no consultable (instalar psutil)")
    lineas.append(f"Semilla split   : {args.semilla}")
    lineas.append(f"Tiempo ejecucion: {time.time()-t0:.2f} s")
    lineas.append("")
    lineas.append("RESUMEN POR CLASE")
    lineas.append(df.pivot_table(index="clase", columns="grupo",
                                 values="archivo", aggfunc="count",
                                 fill_value=0).reindex(CLASES).to_string())
    lineas.append("")
    lineas.append(f"Total imagenes validas : {len(df)}")
    lineas.append(f"Total entrenamiento   : {(df['grupo']=='entrenamiento').sum()}")
    lineas.append(f"Total prueba          : {(df['grupo']=='prueba').sum()}")
    lineas.append("")
    lineas.append("DISTRIBUCION PORCENTUAL")
    pct = df["clase"].value_counts(normalize=True).reindex(CLASES) * 100
    for c, v in pct.items():
        lineas.append(f"  {c:<10}: {v:5.1f}%")
    if duplicados:
        lineas.append("")
        lineas.append("DUPLICADOS DETECTADOS (se conservan, revisar):")
        lineas.extend(f"  {d}" for d in duplicados)
    if errores:
        lineas.append("")
        lineas.append("ERRORES / ARCHIVOS INVALIDOS:")
        lineas.extend(f"  {e}" for e in errores)
    lineas.append("=" * 64)
    reporte = "\n".join(lineas)
    print(reporte)
    (METRICAS_DIR / "reporte_ht01.txt").write_text(reporte, encoding="utf-8")
    print(f"\nCSV    : {csv_path}")
    print(f"Report : {METRICAS_DIR / 'reporte_ht01.txt'}")
    print(f"Graficos: {GRAFICOS_DIR}")


if __name__ == "__main__":
    main()
