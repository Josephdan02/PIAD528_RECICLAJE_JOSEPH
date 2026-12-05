# -*- coding: utf-8 -*-
"""
convertir_modelos.py - HT-03/HT-04: Exportacion del modelo seleccionado.

Keras 3 no guarda .h5 y tf_keras 2.x no carga el formato .keras de Keras 3.
Por eso este script:
  1. Carga el modelo .keras con Keras 3.
  2. Reconstruye la MISMA arquitectura con tf_keras (Keras 2.x) y copia
     los pesos capa a capa.
  3. VERIFICA que ambos modelos producen salidas identicas (allclose).
  4. Exporta HDF5 (.h5), SavedModel, TensorFlow.js (tfjs-converter via
     Node.js) y TensorFlow Lite.
  5. Escribe web/modelo/labels.json y model.json + shards.

Uso:
  python scripts/convertir_modelos.py --modelo sequential
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
MODELOS = RAIZ / "modelos"
Keras_DIR = MODELOS / "keras"
TFJS_DIR = MODELOS / "tensorflowjs"
TFLITE_DIR = MODELOS / "tflite"
WEB_MODELO = RAIZ / "web" / "modelo"
METRICAS_DIR = RAIZ / "resultados" / "metricas"

CLASES = ["papel", "plastico", "metal"]
TAMANO = (224, 224, 3)


# ---------------------------------------------------------------------------
# Reconstruccion en tf_keras + copia de pesos
# ---------------------------------------------------------------------------
def _copiar_pesos(origen_layers, destino_layers, ruta=""):
    """Copia pesos recursivamente entre listas de capas alineadas."""
    ok = mal = 0
    for i, (lo, ld) in enumerate(zip(origen_layers, destino_layers)):
        wo = lo.get_weights() if hasattr(lo, "get_weights") else []
        wd = ld.get_weights() if hasattr(ld, "get_weights") else []
        if wo and wd and len(wo) == len(wd) and \
                all(a.shape == b.shape for a, b in zip(wo, wd)):
            ld.set_weights(wo)
            ok += 1
        elif wo or wd:
            mal += 1
            print(f"  AVISO pesos no copiados en {ruta}/{lo.name} -> {ld.name}")
        # sub-modelos (p.ej. backbone MobileNetV2)
        so = getattr(lo, "layers", None)
        sd = getattr(ld, "layers", None)
        if so and sd:
            ok2, mal2 = _copiar_pesos(so, sd, f"{ruta}/{lo.name}")
            ok += ok2; mal += mal2
    return ok, mal


def reconstruir_tfkeras(nombre: str, n_clases: int = 3):
    """Devuelve un modelo tf_keras equivalente al .keras de Keras 3."""
    import tf_keras as tk

    entrada = tk.Input(shape=TAMANO)
    backbone = tk.applications.MobileNetV2(
        weights=None, include_top=False, input_shape=TAMANO)
    backbone.trainable = False
    x = backbone(entrada)
    x = tk.layers.GlobalAveragePooling2D()(x)
    if nombre == "sequential":
        x = tk.layers.Dense(128, activation="relu")(x)
        x = tk.layers.Dropout(0.4)(x)
    else:  # functional
        x = tk.layers.Dense(64, activation="relu", name="dense_64")(x)
        x = tk.layers.Dropout(0.3, name="dropout_1")(x)
        x = tk.layers.Dense(32, activation="relu", name="dense_32")(x)
        x = tk.layers.Dropout(0.2, name="dropout_2")(x)
    salida = tk.layers.Dense(n_clases, activation="softmax", name="salida")(x)
    return tk.Model(entrada, salida, name=f"{nombre}_tfkeras")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modelo", default="sequential",
                   choices=["sequential", "functional"])
    p.add_argument("--sin-tfjs", action="store_true")
    p.add_argument("--sin-tflite", action="store_true")
    args = p.parse_args()

    ruta_keras = Keras_DIR / f"{args.modelo}.keras"
    if not ruta_keras.exists():
        print(f"ERROR: no existe {ruta_keras}. Ejecuta entrenar_modelos.py.")
        sys.exit(1)

    import tensorflow as tf
    import keras as k3
    import tf_keras as tk

    print(f"Cargando {ruta_keras} con Keras {k3.__version__} ...")
    modelo_k3 = k3.models.load_model(str(ruta_keras))

    print("Reconstruyendo arquitectura equivalente en tf_keras ...")
    modelo = reconstruir_tfkeras(args.modelo, len(CLASES))
    # backbone k3 es la primera "capa" (un Model)
    backbone_k3 = next(l for l in modelo_k3.layers
                       if isinstance(l, keras_model_type(k3)))
    backbone_tk = next(l for l in modelo.layers
                       if isinstance(l, tk.Model))
    # copiar pesos del backbone y de la cabeza por separado
    ok_b, mal_b = _copiar_pesos(backbone_k3.layers, backbone_tk.layers,
                                "backbone")
    # cabeza: capas con pesos despues del backbone (mismo orden en ambos)
    cabeza_k3 = [l for l in modelo_k3.layers
                 if l is not backbone_k3 and getattr(l, "weights", None)]
    cabeza_tk = [l for l in modelo.layers
                 if l is not backbone_tk and getattr(l, "weights", None)]
    ok_c, mal_c = _copiar_pesos(cabeza_k3, cabeza_tk, "cabeza")
    print(f"Pesos copiados: backbone {ok_b} capas ({mal_b} avisos), "
          f"cabeza {ok_c} capas ({mal_c} avisos)")
    if mal_b + mal_c > 0:
        print("ADVERTENCIA: algunas capas no alinearon; "
              "se verifica la salida igualmente.")

    # ---- Verificacion: mismas predicciones ----
    rng = np.random.default_rng(0)
    x_prueba = rng.uniform(-1, 1, size=(1, *TAMANO)).astype(np.float32)
    y_k3 = modelo_k3.predict(x_prueba, verbose=0)
    y_tk = modelo.predict(x_prueba, verbose=0)
    dif = float(np.max(np.abs(y_k3 - y_tk)))
    print(f"Verificacion k3 vs tf_keras: max diff = {dif:.3e}")
    if dif > 1e-3:
        print("ERROR: los modelos no producen salidas equivalentes.")
        sys.exit(1)

    # ---- 1. HDF5 ----
    Keras_DIR.mkdir(parents=True, exist_ok=True)
    ruta_h5 = Keras_DIR / "recycle_vision_model.h5"
    modelo.save(str(ruta_h5))
    print(f"HDF5 guardado: {ruta_h5} "
          f"({ruta_h5.stat().st_size/1e6:.2f} MB)")

    # ---- 2. SavedModel ----
    sm_dir = Keras_DIR / "_saved_model_tmp"
    if sm_dir.exists():
        shutil.rmtree(sm_dir)
    tf.saved_model.save(modelo, str(sm_dir))
    print(f"SavedModel: {sm_dir}")

    metadatos = {
        "modelo_origen": args.modelo,
        "clases": CLASES,
        "tamano_entrada": [224, 224],
        "canales": 3,
        "preprocesamiento": "resize 224x224, /255, luego x*2-1 -> [-1,1]",
        "version_tensorflow": tf.__version__,
        "version_keras": k3.__version__,
        "version_tf_keras": getattr(tk, "__version__", "?"),
    }
    METRICAS_DIR.mkdir(parents=True, exist_ok=True)
    (METRICAS_DIR / "modelo_exportado.json").write_text(
        json.dumps(metadatos, indent=2, ensure_ascii=False),
        encoding="utf-8")

    # ---- 3. TensorFlow.js ----
    if not args.sin_tfjs:
        TFJS_DIR.mkdir(parents=True, exist_ok=True)
        # tensorflowjs_converter (pip) con input keras_h5 -> tfjs_graph_model.
        # NOTA: el paquete pip 'tensorflowjs' no resuelve con TF 2.22 por
        # tensorflow-decision-forests; se instala con --no-deps y se usa
        # scripts/tfjs_convertir.py que evita ese modulo innecesario.
        sys.path.insert(0, str(RAIZ / "scripts"))
        import tfjs_convertir
        print(f"Conversor: keras_h5 -> tfjs_graph_model "
              f"({ruta_h5} -> {TFJS_DIR})")
        tfjs_convertir.convertir(str(ruta_h5), str(TFJS_DIR))
        (TFJS_DIR / "labels.json").write_text(
            json.dumps({"labels": CLASES}, ensure_ascii=False),
            encoding="utf-8")
        model_json = json.loads((TFJS_DIR / "model.json").read_text(
            encoding="utf-8"))
        faltan = []
        for grupo in model_json.get("weightsManifest", []):
            for artefacto in grupo.get("paths", []):
                if not (TFJS_DIR / artefacto).exists():
                    faltan.append(artefacto)
        if faltan:
            print("ERROR: model.json referencia archivos inexistentes:", faltan)
            sys.exit(1)
        WEB_MODELO.mkdir(parents=True, exist_ok=True)
        for f in TFJS_DIR.iterdir():
            shutil.copy2(f, WEB_MODELO / f.name)
        print(f"TensorFlow.js exportado -> {TFJS_DIR} y {WEB_MODELO}")

    # ---- 4. TFLite ----
    if not args.sin_tflite:
        TFLITE_DIR.mkdir(parents=True, exist_ok=True)
        ruta_tflite = TFLITE_DIR / "recycle_vision_model.tflite"
        try:
            conv = tf.lite.TFLiteConverter.from_keras_model(modelo)
            tflite_model = conv.convert()
        except Exception as e:
            print(f"from_keras_model fallo ({e}); probando from_saved_model")
            conv = tf.lite.TFLiteConverter.from_saved_model(str(sm_dir))
            tflite_model = conv.convert()
        ruta_tflite.write_bytes(tflite_model)
        print(f"TFLite guardado: {ruta_tflite} "
              f"({len(tflite_model)/1e6:.2f} MB)")

        interp = tf.lite.Interpreter(model_path=str(ruta_tflite))
        interp.allocate_tensors()
        entradas = interp.get_input_details()
        salidas = interp.get_output_details()
        info = {
            "archivo": ruta_tflite.name,
            "tamaño_bytes": len(tflite_model),
            "entradas": [{"nombre": e["name"],
                          "forma": [int(d) for d in e["shape"]],
                          "tipo": str(e["dtype"])} for e in entradas],
            "salidas": [{"nombre": s["name"],
                         "forma": [int(d) for d in s["shape"]],
                         "tipo": str(s["dtype"])} for s in salidas],
            "cuantizacion": "ninguna (float32)",
        }
        (METRICAS_DIR / "tflite_info.json").write_text(
            json.dumps(info, indent=2, ensure_ascii=False),
            encoding="utf-8")
        print(json.dumps(info, indent=2, ensure_ascii=False))

    shutil.rmtree(sm_dir, ignore_errors=True)
    print("\nConversion completada.")


def keras_model_type(k3_module):
    return k3_module.Model


if __name__ == "__main__":
    main()
