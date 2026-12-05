# -*- coding: utf-8 -*-
"""
seleccionar_dataset.py - Seleccion reproducible y SIN FUGA del dataset.

Entrada : resultados/metricas/inventario_datos.csv (generado por
         preparar_datos.py sobre --root datos).
Salida  : resultados/metricas/inventario_seleccionado.csv
          + graficos actualizados + reporte_seleccion.txt

Que hace:
  1. Calcula un dHash (64 bits) por imagen para detectar fotografias
     casi identicas (misma escena, rafagas, duplicados con otro nombre).
  2. Agrupa imagenes en clusters por distancia de Hamming <= UMBRAL.
  3. Selecciona POR GRUPOS (semilla 42) hasta N_POR_CLASE imagenes por
     clase, de modo que un grupo nunca se parta.
  4. Asigna grupos enteros a prueba hasta acercarse a N_PRUEBA por clase;
     el resto va a entrenamiento. Conteos finales reales en el reporte.

Uso:
  python scripts/seleccionar_dataset.py
"""

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
INVENTARIO = RAIZ / "resultados" / "metricas" / "inventario_datos.csv"
SALIDA_CSV = RAIZ / "resultados" / "metricas" / "inventario_seleccionado.csv"
REPORTE = RAIZ / "resultados" / "metricas" / "reporte_seleccion.txt"
GRAFICOS = RAIZ / "resultados" / "graficos"

CLASES = ["papel", "plastico", "metal"]
SEMILLA = 42
N_POR_CLASE = 100        # fotografias seleccionadas por clase
N_PRUEBA = 20            # objetivo de imagenes de prueba por clase
UMBRAL_HASH = 8          # distancia de Hamming maxima para "casi identica"


# ---------------------------------------------------------------------------
# dHash + clustering
# ---------------------------------------------------------------------------
def dhash(ruta: Path) -> int:
    img = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return -1
    img = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA)
    diff = img[:, 1:] > img[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(b)
    return bits


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


class UnionFind:
    def __init__(self, n):
        self.padre = list(range(n))

    def find(self, x):
        while self.padre[x] != x:
            self.padre[x] = self.padre[self.padre[x]]
            x = self.padre[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.padre[rb] = ra


def clusterizar(df_clase: pd.DataFrame, root: Path) -> pd.DataFrame:
    """Devuelve df con columna 'cluster_id' (grupos anti-fuga)."""
    hashes = []
    for r in df_clase["ruta_relativa"]:
        hashes.append(dhash(root / r))
    n = len(df_clase)
    uf = UnionFind(n)
    for i in range(n):
        for j in range(i + 1, n):
            if hashes[i] >= 0 and hashes[j] >= 0 and \
                    hamming(hashes[i], hashes[j]) <= UMBRAL_HASH:
                uf.union(i, j)
    raices = {}
    ids = []
    for i in range(n):
        r = uf.find(i)
        if r not in raices:
            raices[r] = len(raices)
        ids.append(raices[r])
    df_clase = df_clase.copy()
    df_clase["cluster_id"] = ids
    return df_clase


# ---------------------------------------------------------------------------
# Seleccion por grupos
# ---------------------------------------------------------------------------
def seleccionar_clase(df_clase: pd.DataFrame, rng: np.random.Generator):
    """Devuelve indices seleccionados (100) y asignacion train/test."""
    grupos = [g for _, g in df_clase.groupby("cluster_id")]
    # orden aleatorio reproducible de grupos
    orden = rng.permutation(len(grupos))
    seleccionados, total = [], 0
    for gi in orden:
        tam = len(grupos[gi])
        if total + tam <= N_POR_CLASE or total == 0:
            seleccionados.extend(grupos[gi].index.tolist())
            total += tam
        if total >= N_POR_CLASE:
            break
    # si nos pasamos o quedamos cortos, ajustar no es posible sin romper
    # grupos; se toma lo acumulado y se reporta.
    sel = df_clase.loc[seleccionados].copy()

    # reparto por grupos: grupos enteros a prueba hasta ~N_PRUEBA imagenes
    g_sel = [g for _, g in sel.groupby("cluster_id")]
    orden2 = rng.permutation(len(g_sel))
    prueba_idx, n_prueba = [], 0
    for gi in orden2:
        tam = len(g_sel[gi])
        # añadir si no excede demasiado el objetivo (tolerancia: 1 grupo)
        if n_prueba < N_PRUEBA:
            prueba_idx.extend(g_sel[gi].index.tolist())
            n_prueba += tam
    prueba_set = set(prueba_idx)
    sel["grupo"] = ["prueba" if i in prueba_set else "entrenamiento"
                    for i in sel.index]
    return sel


# ---------------------------------------------------------------------------
# Graficos del dataset seleccionado (reusa estilo de preparar_datos)
# ---------------------------------------------------------------------------
def graficar(df: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    COLOR_CLASE = {"papel": "#1B4965", "plastico": "#2A9D8F", "metal": "#6D6875"}
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#D8D8D2", "font.size": 10,
        "axes.titlesize": 12, "axes.titleweight": "bold",
        "legend.frameon": False, "figure.dpi": 150,
        "savefig.dpi": 200, "savefig.bbox": "tight",
    })
    GRAFICOS.mkdir(parents=True, exist_ok=True)

    conteo = df["clase"].value_counts().reindex(CLASES)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    barras = ax.bar([c.capitalize() for c in CLASES], conteo.values,
                    color=[COLOR_CLASE[c] for c in CLASES], width=0.55)
    for b, v in zip(barras, conteo.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 1, str(v),
                ha="center", fontweight="bold")
    ax.set_title("Dataset definitivo - imagenes por clase (seleccion)")
    ax.set_ylabel("Numero de imagenes")
    ax.set_ylim(0, max(conteo.values) * 1.15)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(GRAFICOS / "ht01_distribucion_clases.png")
    plt.close(fig)

    tabla = df.pivot_table(index="clase", columns="grupo", values="archivo",
                           aggfunc="count", fill_value=0).reindex(CLASES)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(len(CLASES)); w = 0.35
    ax.bar(x - w / 2, tabla.get("entrenamiento", 0), w,
           label="Entrenamiento", color="#1B4965")
    ax.bar(x + w / 2, tabla.get("prueba", 0), w,
           label="Prueba", color="#E76F51")
    for xi, (tr, te) in enumerate(zip(tabla.get("entrenamiento", 0),
                                      tabla.get("prueba", 0))):
        ax.text(xi - w / 2, tr + 0.5, str(tr), ha="center", fontweight="bold")
        ax.text(xi + w / 2, te + 0.5, str(te), ha="center", fontweight="bold")
    ax.set_xticks(x, [c.capitalize() for c in CLASES])
    ax.set_title("Division entrenamiento / prueba (grupos anti-fuga)")
    ax.set_ylabel("Numero de imagenes")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(GRAFICOS / "ht01_split_entrenamiento_prueba.png")
    plt.close(fig)


def main():
    t0 = time.time()
    root = RAIZ / "datos"
    df = pd.read_csv(INVENTARIO)
    print(f"Inventario base: {len(df)} imagenes validas")

    rng = np.random.default_rng(SEMILLA)
    seleccionadas = []
    lineas = []
    lineas.append("=" * 64)
    lineas.append("SELECCION DEFINITIVA DEL DATASET - RECYCLE VISION AI")
    lineas.append("=" * 64)
    lineas.append(f"Fecha/hora : {datetime.now().isoformat(timespec='seconds')}")
    lineas.append(f"Semilla    : {SEMILLA}")
    lineas.append(f"Objetivo   : {N_POR_CLASE}/clase, ~{N_PRUEBA} prueba/clase")
    lineas.append(f"Anti-fuga  : clusters dHash hamming <= {UMBRAL_HASH}")
    lineas.append("")

    for clase in CLASES:
        sub = df[df["clase"] == clase].copy()
        print(f"\n>>> {clase}: {len(sub)} candidatas - calculando dHash y "
              f"clusters ...")
        sub = clusterizar(sub, root)
        n_clusters = sub["cluster_id"].nunique()
        tam_max = sub.groupby("cluster_id").size().max()
        print(f"    clusters: {n_clusters} | grupo mas grande: {tam_max} imgs")
        sel = seleccionar_clase(sub, rng)
        n_tr = (sel["grupo"] == "entrenamiento").sum()
        n_te = (sel["grupo"] == "prueba").sum()
        seleccionadas.append(sel)
        lineas.append(f"{clase:<10}: seleccionadas={len(sel)} "
                      f"(clusters usados={sel['cluster_id'].nunique()}) | "
                      f"train={n_tr} test={n_te} | "
                      f"clusters totales={n_clusters}")
        if len(sel) < N_POR_CLASE:
            lineas.append(f"  AVISO: solo {len(sel)} imagenes disponibles "
                          f"en grupos independientes (se agrupo por "
                          f"casi-duplicados).")

    df_sel = pd.concat(seleccionadas, ignore_index=True)
    df_sel = df_sel.sort_values(["clase", "grupo", "archivo"]
                                ).reset_index(drop=True)
    df_sel.to_csv(SALIDA_CSV, index=False, encoding="utf-8-sig")
    lineas.append("")
    lineas.append(f"TOTAL seleccion: {len(df_sel)} imagenes")
    lineas.append(df_sel.pivot_table(index="clase", columns="grupo",
                                     values="archivo", aggfunc="count",
                                     fill_value=0).reindex(CLASES).to_string())
    lineas.append("")
    lineas.append(f"CSV    : {SALIDA_CSV}")
    lineas.append(f"Tiempo : {time.time()-t0:.1f} s")
    lineas.append("=" * 64)
    reporte = "\n".join(lineas)
    print("\n" + reporte)
    REPORTE.write_text(reporte, encoding="utf-8")

    graficar(df_sel)
    print(f"Graficos actualizados en {GRAFICOS}")


if __name__ == "__main__":
    main()
