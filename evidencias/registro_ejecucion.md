# Registro de ejecución — RECYCLE VISION AI (PIAD-528)

## FASE 0 — Auditoría (2026-12-05)
- Directorio vacío; sin proyecto previo.
- Windows, Python 3.12.10, Node v22.23.2, 32 GB RAM, disco D: 358 GB libres.
- GPU: no detectada. TF 2.22 en Windows nativo = solo CPU (documentado).
- Paquetes globales ya incluían TF/Keras/OpenCV/pandas/sklearn; faltaban
  matplotlib, python-docx, psutil → instalados en `.venv`.

## FASE 1 — Entorno
- Estructura de carpetas creada según especificación.
- `.venv` creado; `requirements.txt` con versiones probadas.
- Conflicto detectado: `tensorflowjs` (pip) exige
  `tensorflow-decision-forests 1.8.1` → `tensorflow~=2.15` ≠ TF 2.22.
  Solución: `pip install tensorflowjs tensorflow-hub --no-deps` + wrapper
  `scripts/tfjs_convertir.py` que evita los módulos no usados.
- Keras 3 no guarda `.h5` → conversión vía `tf_keras` con copia de pesos
  verificada (max diff 7.15e-07).

## FASE 2 — HT-01 (prueba técnica del pipeline)
- `datos_prueba/` : 24 imágenes SINTÉTICAS (8/clase) generadas por
  `scripts/generar_pruebas_pipeline.py`. Solo validación técnica.
- `preparar_datos.py --root datos_prueba` → 18 train / 6 test,
  CSV + 4 gráficos + reporte generados correctamente.

## FASE 3 — HT-02 (prueba técnica)
- `entrenar_modelos.py` sobre datos sintéticos: Sequential y Functional,
  ambos 100 % accuracy test (esperable: clases trivialmente separables).
  Modelos guardados en `modelos/keras/*.keras`.
- `regresion_lineal.py`: plantilla CSV creada; validado con CSV demo
  sintético (R² prueba 0.969). Pendiente CSV de mediciones reales.

## FASE 4 — HT-03
- `convertir_modelos.py --modelo sequential`:
  - H5: `modelos/keras/recycle_vision_model.h5` (10.02 MB)
  - TFJS: `modelos/tensorflowjs/` + `web/modelo/` (model.json + 3 shards)
  - TFLite: `modelos/tflite/recycle_vision_model.tflite` (9.53 MB, float32)
- Web: `web/` con tf.min.js local (sin CDN). Servidor `python -m http.server 8000`.
- Verificación Node.js: `tf.loadGraphModel` carga y predice (suma probs = 1).

## FASE 5 — HT-04
- `predecir_opencv_tflite.py --lote datos_prueba/papel`:
  8/8 predichas "papel", confianza 85–99.9 %, ~7 ms por imagen.
  Resultados en `resultados/predicciones/pruebas_tflite.json`.

## FASE 6 — Dataset real y entrenamiento definitivo (2026-12-05)

- Inventario real: 1381 fotos válidas (papel 594, plástico 377, metal 410),
  0 corruptas, 0 duplicados exactos.
- `seleccionar_dataset.py` (semilla 42, dHash hamming ≤8, separación por
  grupos): 300 seleccionadas → 100/clase, 80 train + 20 test por clase.
  Clusters: papel 452, plástico 373, metal 320 (sin fuga entre train/test).
- `entrenar_modelos.py --inventario inventario_seleccionado.csv --epocas 20`:
  - Sequential: accuracy test 95.0 %, macro F1 0.9504 (192 train / 48 val / 60 test)
  - Functional: accuracy test 95.0 %, macro F1 0.9496
  - Seleccionado: Sequential (empate en accuracy, mejor macro F1, más simple).
- `convertir_modelos.py --modelo sequential`: H5 + TFJS + TFLite regenerados
  desde el modelo real (verificación pesos k3↔tf_keras: diff 6.6e-07).
- TFLite evaluado sobre las 60 imágenes de prueba: accuracy 95.0 %,
  tiempo medio 8.4 ms/imagen (resultados/predicciones/pruebas_tflite.json).
- Web actualizada con el modelo real en web/modelo/.

## Pendiente
- Pruebas web manuales con fotos reales (una por clase) por el estudiante.
- Regresión lineal: CSV de mediciones reales aún no registrado
  (resultados/metricas/mediciones_hojas_peso.csv es solo plantilla).
- Datos del estudiante y enlace GitHub en el .docx.

## Problemas resueltos
1. tensorflowjs pip incompatible con TF 2.22 → --no-deps + stubs.
2. tf_keras no carga .keras de Keras 3 → reconstrucción + copia de pesos.
3. npx @tensorflow/tfjs-converter sin binario ejecutable → conversor pip.
4. JSON no serializaba shape ndarray → corregido.
