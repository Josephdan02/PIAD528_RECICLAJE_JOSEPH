# -*- coding: utf-8 -*-
"""
regresion_lineal.py - HT-02: Regresion lineal simple (independiente del
clasificador de imagenes).

Variable independiente (X): numero de hojas de papel.
Variable dependiente  (y): peso en gramos.

Uso:
  python scripts/regresion_lineal.py --csv resultados/metricas/mediciones_hojas_peso.csv

Si el CSV no existe, se crea una PLANTILLA con instrucciones. Completa filas
reales (mediciones propias) y vuelve a ejecutar. Nunca inventes datos.
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parent.parent
CSV_DEFECTO = RAIZ / "resultados" / "metricas" / "mediciones_hojas_peso.csv"
GRAFICOS_DIR = RAIZ / "resultados" / "graficos"
METRICAS_DIR = RAIZ / "resultados" / "metricas"

PLANTILLA = """hojas,peso_g
# Escribe una medicion por linea: hojas = numero de hojas de papel,
# peso_g = peso total en gramos medido con balanza.
# Ejemplo (BORRAR antes de usar con datos reales): 10,52.3
"""


def asegurar_csv(ruta: Path) -> bool:
    if ruta.exists():
        return True
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(PLANTILLA, encoding="utf-8")
    print(f"Se creo la plantilla: {ruta}")
    print("Completa el archivo con MEDICIONES REALES (una por linea)")
    print("y vuelve a ejecutar este script. No uses datos inventados.")
    return False


def cargar_mediciones(ruta: Path) -> pd.DataFrame:
    df = pd.read_csv(ruta, comment="#")
    df = df.dropna()
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.rename(columns={df.columns[0]: "hojas",
                            df.columns[1]: "peso_g"})
    df["hojas"] = pd.to_numeric(df["hojas"], errors="coerce")
    df["peso_g"] = pd.to_numeric(df["peso_g"], errors="coerce")
    return df.dropna()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=str(CSV_DEFECTO))
    p.add_argument("--test-size", type=float, default=0.25)
    p.add_argument("--semilla", type=int, default=42)
    args = p.parse_args()

    csv_path = Path(args.csv)
    if not asegurar_csv(csv_path):
        sys.exit(0)

    df = cargar_mediciones(csv_path)
    if len(df) < 4:
        print(f"ERROR: se necesitan al menos 4 mediciones validas; "
              f"hay {len(df)}. Completa el CSV.")
        sys.exit(1)

    X = df[["hojas"]].to_numpy()
    y = df["peso_g"].to_numpy()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=args.test_size, random_state=args.semilla)

    modelo = LinearRegression().fit(X_tr, y_tr)
    y_pred_tr = modelo.predict(X_tr)
    y_pred_te = modelo.predict(X_te)

    mse_tr = mean_squared_error(y_tr, y_pred_tr)
    mse_te = mean_squared_error(y_te, y_pred_te)
    rmse_tr, rmse_te = np.sqrt(mse_tr), np.sqrt(mse_te)
    r2_tr = modelo.score(X_tr, y_tr)
    r2_te = modelo.score(X_te, y_te)

    m, b = modelo.coef_[0], modelo.intercept_
    print(f"\nRegresion lineal: peso_g = {m:.4f} * hojas + {b:.4f}")
    print(f"Entrenamiento ({len(X_tr)} pts): MSE={mse_tr:.3f} "
          f"RMSE={rmse_tr:.3f} R2={r2_tr:.4f}")
    print(f"Prueba        ({len(X_te)} pts): MSE={mse_te:.3f} "
          f"RMSE={rmse_te:.3f} R2={r2_te:.4f}")

    resultados = {
        "pendiente": float(m), "intercepto": float(b),
        "ecuacion": f"peso_g = {m:.4f} * hojas + {b:.4f}",
        "mse_entrenamiento": float(mse_tr), "rmse_entrenamiento": float(rmse_tr),
        "r2_entrenamiento": float(r2_tr),
        "mse_prueba": float(mse_te), "rmse_prueba": float(rmse_te),
        "r2_prueba": float(r2_te),
        "n_entrenamiento": int(len(X_tr)), "n_prueba": int(len(X_te)),
    }
    METRICAS_DIR.mkdir(parents=True, exist_ok=True)
    GRAFICOS_DIR.mkdir(parents=True, exist_ok=True)
    import json
    (METRICAS_DIR / "regresion_lineal.json").write_text(
        json.dumps(resultados, indent=2, ensure_ascii=False),
        encoding="utf-8")

    # Grafico de dispersion
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#D8D8D2", "font.size": 10,
        "axes.titlesize": 12, "axes.titleweight": "bold",
        "legend.frameon": False, "figure.dpi": 150,
        "savefig.dpi": 200, "savefig.bbox": "tight",
    })
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(X_tr, y_tr, s=60, color="#1B4965", label="Entrenamiento",
               edgecolors="white", zorder=3)
    ax.scatter(X_te, y_te, s=70, color="#E76F51", marker="s",
               label="Prueba", edgecolors="white", zorder=3)
    xs = np.linspace(X.min() * 0.9, X.max() * 1.1, 100).reshape(-1, 1)
    ax.plot(xs, modelo.predict(xs), color="#2A9D8F", linewidth=2,
            label=f"Regresion: y = {m:.3f}x + {b:.3f}")
    ax.set_xlabel("Hojas de papel (unidades)")
    ax.set_ylabel("Peso (g)")
    ax.set_title("Regresion lineal: hojas vs peso")
    ax.legend()
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.5, -0.02,
             f"R² prueba = {r2_te:.3f} | RMSE prueba = {rmse_te:.3f} g",
             ha="center", fontsize=9, color="#555")
    fig.savefig(GRAFICOS_DIR / "ht02_regresion_lineal.png")
    plt.close(fig)
    print(f"Grafico: {GRAFICOS_DIR / 'ht02_regresion_lineal.png'}")
    print(f"Metricas: {METRICAS_DIR / 'regresion_lineal.json'}")


if __name__ == "__main__":
    main()
