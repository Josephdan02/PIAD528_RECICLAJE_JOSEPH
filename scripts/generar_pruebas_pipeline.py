# -*- coding: utf-8 -*-
"""
generar_pruebas_pipeline.py - SOLO PRUEBA TECNICA del pipeline.

Genera imagenes sinteticas en datos_prueba/{papel,plastico,metal} para validar
que los scripts funcionan (inventario, graficos, split). NO forman parte del
dataset academico: no son fotografias reales de materiales y no deben usarse
para el modelo definitivo ni presentarse como evidencia del dataset.

Uso: python scripts/generar_pruebas_pipeline.py
"""

import cv2
import numpy as np
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent / "datos_prueba"
POR_CLASE = 8  # minimo para ver split 75/25 (6 train / 2 test)


def fondo_aleatorio(rng, h=480, w=640):
    color = rng.integers(30, 230, size=3)
    img = np.full((h, w, 3), color, dtype=np.uint8)
    # ruido suave para simular textura
    ruido = rng.normal(0, 6, img.shape).astype(np.int16)
    return np.clip(img.astype(np.int16) + ruido, 0, 255).astype(np.uint8)


def objeto_papel(img, rng):
    h, w = img.shape[:2]
    x, y = rng.integers(40, w - 260), rng.integers(40, h - 340)
    bw, bh = rng.integers(180, 280), rng.integers(220, 340)
    img[y:y + bh, x:x + bw] = tuple(rng.integers(215, 250, size=3))
    # "lineas de texto"
    for _ in range(rng.integers(4, 9)):
        ly = y + rng.integers(20, bh - 20)
        lx = x + rng.integers(15, bw - 90)
        cv2.line(img, (lx, ly), (lx + rng.integers(60, min(140, bw - 15)), ly),
                 (90, 90, 95), 2)
    return img


def objeto_plastico(img, rng):
    h, w = img.shape[:2]
    color = tuple(int(c) for c in rng.choice(
        [[40, 120, 220], [220, 60, 60], [60, 180, 80], [230, 180, 40],
         [150, 60, 200]], axis=0))
    cx, cy = rng.integers(160, w - 160), rng.integers(160, h - 160)
    bw, bh = rng.integers(90, 150), rng.integers(200, 320)
    pts = np.array([[cx - bw // 2, cy - bh // 2], [cx + bw // 2, cy - bh // 2],
                    [cx + bw // 3, cy + bh // 2], [cx - bw // 3, cy + bh // 2]])
    cv2.fillPoly(img, [pts], color)
    cv2.rectangle(img, (cx - bw // 4, cy - bh // 2 - 12),
                  (cx + bw // 4, cy - bh // 2 + 4), color, -1)
    return img


def objeto_metal(img, rng):
    h, w = img.shape[:2]
    x, y = rng.integers(40, w - 300), rng.integers(40, h - 200)
    bw, bh = rng.integers(200, 300), rng.integers(120, 180)
    gris = int(rng.integers(120, 200))
    img[y:y + bh, x:x + bw] = (gris, gris, gris)
    # brillo especular
    cv2.line(img, (x + 10, y + 15), (x + bw - 10, y + 15),
             (min(255, gris + 60),) * 3, 3)
    cv2.rectangle(img, (x, y), (x + bw, y + bh), (60, 60, 65), 3)
    return img


GENERADORES = {"papel": objeto_papel, "plastico": objeto_plastico,
               "metal": objeto_metal}


def main():
    rng = np.random.default_rng(7)
    for clase, gen in GENERADORES.items():
        carpeta = RAIZ / clase
        carpeta.mkdir(parents=True, exist_ok=True)
        for i in range(POR_CLASE):
            img = fondo_aleatorio(rng)
            img = gen(img, rng)
            # variaciones de iluminacion/angulo simuladas
            ang = rng.uniform(-8, 8)
            M = cv2.getRotationMatrix2D((img.shape[1] / 2, img.shape[0] / 2), ang, 1.0)
            img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]),
                                 borderValue=(128, 128, 128))
            cv2.imwrite(str(carpeta / f"sintetico_{clase}_{i:02d}.jpg"), img,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"Generadas {POR_CLASE} imagenes sinteticas por clase en {RAIZ}")
    print("AVISO: son SOLO para prueba tecnica del pipeline, no dataset real.")


if __name__ == "__main__":
    main()
