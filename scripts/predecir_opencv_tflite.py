# -*- coding: utf-8 -*-
"""
predecir_opencv_tflite.py - HT-04: Inferencia local con OpenCV + TFLite.

Uso:
  python scripts/predecir_opencv_tflite.py ruta/a/imagen.jpg
  python scripts/predecir_opencv_tflite.py --lote datos_prueba/papel

Preprocesamiento identico al entrenamiento:
  BGR->RGB -> resize 224x224 -> /255 -> *2-1 ([-1,1]) -> float32 [1,224,224,3]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
MODELO_TFLITE = RAIZ / "modelos" / "tflite" / "recycle_vision_model.tflite"
CLASES = ["papel", "plastico", "metal"]
TAMANO = (224, 224)


def cargar_modelo():
    if not MODELO_TFLITE.exists():
        print(f"ERROR: no existe el modelo {MODELO_TFLITE}")
        print("Ejecuta primero scripts/convertir_modelos.py")
        sys.exit(1)
    try:
        import tensorflow as tf
    except ImportError:
        print("ERROR: TensorFlow no esta instalado en este entorno.")
        sys.exit(1)
    interp = tf.lite.Interpreter(model_path=str(MODELO_TFLITE))
    interp.allocate_tensors()
    return interp


def predecir(interp, ruta_imagen: Path):
    if not ruta_imagen.exists():
        return {"error": f"Imagen inexistente: {ruta_imagen}"}
    img = cv2.imread(str(ruta_imagen))  # BGR
    if img is None:
        return {"error": f"Imagen corrupta o formato no soportado: {ruta_imagen}"}

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_rgb = cv2.resize(img_rgb, TAMANO, interpolation=cv2.INTER_LINEAR)
    img_rgb = img_rgb.astype(np.float32) / 255.0
    img_rgb = img_rgb * 2.0 - 1.0                      # [-1,1]
    entrada = np.expand_dims(img_rgb, axis=0)          # [1,224,224,3]

    detalles_in = interp.get_input_details()
    detalles_out = interp.get_output_details()
    esperado = detalles_in[0]["shape"]
    if tuple(entrada.shape) != tuple(esperado):
        # ajuste defensivo si el modelo espera otra forma
        entrada = np.reshape(entrada, esperado)
    entrada = entrada.astype(detalles_in[0]["dtype"])

    t0 = time.perf_counter()
    interp.set_tensor(detalles_in[0]["index"], entrada)
    interp.invoke()
    t1 = time.perf_counter()
    probs = interp.get_tensor(detalles_out[0]["index"])[0]

    idx = int(np.argmax(probs))
    return {
        "imagen": str(ruta_imagen),
        "clase_predicha": CLASES[idx] if idx < len(CLASES) else str(idx),
        "confianza": float(probs[idx]),
        "probabilidades": {c: float(probs[i]) for i, c in enumerate(CLASES)},
        "tiempo_inferencia_ms": round((t1 - t0) * 1000, 2),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("imagen", nargs="?", help="Ruta a una imagen")
    p.add_argument("--lote", help="Carpeta con imagenes (todas se predicen)")
    p.add_argument("--salida", default=str(RAIZ / "resultados" / "predicciones"
                                          / "pruebas_tflite.json"))
    args = p.parse_args()

    interp = cargar_modelo()
    resultados = []

    if args.lote:
        carpeta = Path(args.lote)
        imagenes = sorted(c for c in carpeta.iterdir()
                          if c.suffix.lower() in
                          {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
        if not imagenes:
            print(f"ERROR: no hay imagenes en {carpeta}")
            sys.exit(1)
        for img in imagenes:
            r = predecir(interp, img)
            resultados.append(r)
            if "error" in r:
                print(f"  [ERROR] {r['error']}")
            else:
                print(f"  {img.name}: {r['clase_predicha']} "
                      f"({r['confianza']*100:.1f}%) "
                      f"{r['tiempo_inferencia_ms']} ms")
    elif args.imagen:
        r = predecir(interp, Path(args.imagen))
        resultados.append(r)
        print(json.dumps(r, indent=2, ensure_ascii=False))
    else:
        p.print_help()
        sys.exit(1)

    salida = Path(args.salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(json.dumps(resultados, indent=2, ensure_ascii=False),
                      encoding="utf-8")
    print(f"\nResultados guardados en: {salida}")


if __name__ == "__main__":
    main()
