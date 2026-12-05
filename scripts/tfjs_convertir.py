# -*- coding: utf-8 -*-
"""
tfjs_convertir.py - Wrapper del tensorflowjs_converter (pip).

El paquete 'tensorflowjs' (pip) importa 'tensorflow_decision_forests' en
un modulo que solo se usa para modelos Tabular (TDF). Como TF-DF 1.8.1 no es
compatible con TensorFlow 2.22 en Windows, simulamos el modulo para poder
usar el conversor keras_h5 -> tfjs_graph_model, que no lo necesita.

Uso directo:
  python scripts/tfjs_convertir.py modelos/keras/recycle_vision_model.h5 modelos/tensorflowjs
"""

import sys
import types
from pathlib import Path


class _StubModulo(types.ModuleType):
    def __getattr__(self, nombre):
        # Cualquier atributo devuelve un callable inofensivo; solo se usa
        # en rutas de conversion que este proyecto no ejecuta (TDF / Hub).
        return lambda *a, **k: None


def _stub_decision_forests():
    for nombre in ("tensorflow_decision_forests", "tensorflow_hub"):
        if nombre not in sys.modules:
            sys.modules[nombre] = _StubModulo(nombre)
    # jax_conversion solo se usa para convertir modelos JAX; no aplica aqui
    # y 'jax' no esta instalado. Se simula el submodulo del conversor.
    clave = "tensorflowjs.converters.jax_conversion"
    if clave not in sys.modules:
        mod = _StubModulo(clave)
        mod.convert_jax = lambda *a, **k: (_ for _ in ()).throw(
            NotImplementedError("Conversion JAX no soportada en este proyecto"))
        sys.modules[clave] = mod


def convertir(h5_path: str, salida_dir: str):
    _stub_decision_forests()
    from tensorflowjs.converters.converter import convert
    # 'keras' = modelo Keras en formato HDF5 (.h5)
    convert([
        "--input_format=keras",
        "--output_format=tfjs_graph_model",
        str(h5_path), str(salida_dir),
    ])


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Uso: python scripts/tfjs_convertir.py <modelo.h5> <dir_salida>")
        sys.exit(1)
    convertir(sys.argv[1], sys.argv[2])
