# RECYCLE VISION AI

**Clasificador de materiales reciclables con Machine Learning** — Trabajo integrador **PIAD-528**.

Clasifica fotografías de objetos en tres clases: **papel**, **plástico** y **metal**.
Incluye entrenamiento con TensorFlow/Keras (transfer learning con MobileNetV2),
exportación a **TensorFlow.js** (aplicación web en el navegador) y a
**TensorFlow Lite** (inferencia local con OpenCV).

- Carrera: Ingeniería de Software con Inteligencia Artificial — 5.º semestre
- Institución: SENATI
- Instructor: Ing. Darwin Uzuriaga Claudio
- Curso: Taller de Desarrollo de Aplicaciones con Machine Learning

---

## Tecnologías

| Capa | Tecnología |
|---|---|
| Lenguaje | Python 3.12 |
| DL / Entrenamiento | TensorFlow 2.22, Keras 3.15, tf-keras 2.22 (MobileNetV2, ImageNet) |
| Visión | OpenCV 4.12 |
| Datos / Métricas | NumPy, Pandas, scikit-learn, Matplotlib |
| Web | HTML5, CSS3, JavaScript, TensorFlow.js 4.22 |
| Empaquetado | HDF5 (`.h5`), SavedModel, TFLite (`.tflite`), TFJS (`model.json` + shards) |

> **GPU**: TensorFlow en Windows nativo (≥2.11) no utiliza GPU; todo el
> entrenamiento se ejecutó en **CPU**. Para GPU en Windows usar WSL2 o
> TensorFlow-DirectML.

---

## Estructura del proyecto

```
RECYCLE-VISION-AI/
├── datos/                  # Dataset real: papel/ plastico/ metal/
├── datos_prueba/           # Imágenes SINTÉTICAS solo para prueba del pipeline
├── resultados/
│   ├── graficos/           # Gráficos HT-01 y HT-02 (PNG)
│   ├── metricas/           # CSV inventario, JSON métricas, reportes
│   └── predicciones/       # Predicciones por imagen
├── modelos/
│   ├── keras/              # sequential.keras, functional.keras, recycle_vision_model.h5
│   ├── tensorflowjs/       # model.json + shards + labels.json
│   └── tflite/             # recycle_vision_model.tflite
├── web/
│   ├── index.html
│   ├── css/styles.css
│   ├── js/app.js
│   ├── js/vendor/tf.min.js # TensorFlow.js 4.22 (local, sin CDN)
│   ├── modelo/             # model.json, shards, labels.json (copia web)
│   └── package.json        # solo para obtener tf.min.js
├── scripts/
│   ├── preparar_datos.py          # HT-01 inventario + gráficos
│   ├── entrenar_modelos.py        # HT-02 Sequential vs Functional
│   ├── regresion_lineal.py        # HT-02 regresión hojas vs peso
│   ├── convertir_modelos.py       # H5 + TFJS + TFLite
│   ├── tfjs_convertir.py         # wrapper tensorflowjs_converter
│   ├── predecir_opencv_tflite.py  # HT-04 inferencia local
│   └── generar_pruebas_pipeline.py# imágenes sintéticas de prueba técnica
├── informes/               # Documento Word del informe
├── evidencias/             # Capturas y registros de ejecución
├── requirements.txt
└── README.md
```

---

## Instalación (Windows PowerShell)

```powershell
# 1. Crear y activar el entorno virtual
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Paquetes extra SOLO para la conversión TFJS (ver nota abajo)
pip install "tensorflowjs==4.22.0" "tensorflow-hub>=0.16.1" --no-deps
```

> **Nota TFJS**: el paquete pip `tensorflowjs` declara dependencia de
> `tensorflow-decision-forests`, que en su única versión (1.8.1) exige
> `tensorflow~=2.15` e incompatible con TF 2.22. Se instala con `--no-deps`
> y `scripts/tfjs_convertir.py` evita los módulos innecesarios
> (decision-forests, tensorflow_hub, jax). La conversión H5 → TFJS es
> Python puro y no los necesita.

### Seleccionar el intérprete en VS Code
`Ctrl+Shift+P` → `Python: Select Interpreter` →
`./.venv/Scripts/python.exe`

### Dataset
Coloca tus fotografías reales en:

```
datos/papel/     (mínimo 20)
datos/plastico/  (mínimo 20)
datos/metal/     (mínimo 20)
```

Formatos: JPG, PNG, BMP, WEBP, TIFF. Variar fondos, posiciones,
iluminación y distancia. **No** dupliques imágenes.

> `datos_prueba/` contiene imágenes sintéticas generadas por
> `scripts/generar_pruebas_pipeline.py` únicamente para validar el
> pipeline técnico. **No** forman parte del dataset académico.

---

## Ejución

Todos los comandos asumen el entorno virtual activado y el directorio
raíz del proyecto.

### HT-01 — Preparación de datos

```powershell
python scripts/preparar_datos.py --root datos
```

Genera `resultados/metricas/inventario_datos.csv`,
`reporte_ht01.txt` y 4 gráficos en `resultados/graficos/ht01_*.png`.
La división entrenamiento/prueba es reproducible (semilla 42).

### HT-02 — Entrenamiento y evaluación

```powershell
python scripts/entrenar_modelos.py --root datos --epocas 30
```

Entrena dos modelos (Sequential y Functional API) con el mismo dataset,
preprocesamiento y semillas. Guarda:

- `modelos/keras/sequential.keras` y `functional.keras`
- Métricas JSON, matrices de confusión (CSV/PNG), curvas de entrenamiento
- `resultados/metricas/config_entrenamiento.json`

Opciones: `--solo sequential|functional`, `--fine-tuning`, `--epocas N`.

### HT-02 — Regresión lineal

```powershell
python scripts/regresion_lineal.py
```

Lee `resultados/metricas/mediciones_hojas_peso.csv` (plantilla creada
automáticamente si no existe). Completa **mediciones reales**
(hojas vs peso en gramos) y vuelve a ejecutar.

### HT-03 — Exportación y web

```powershell
# 1. Exportar el modelo elegido (h5 + TFJS + TFLite)
python scripts/convertir_modelos.py --modelo sequential

# 2. Servir la web (desde la carpeta web/)
cd web
python -m http.server 8000
# abrir http://localhost:8000
```

La app permite cargar/arrastrar una imagen, muestra la clase predicha,
confianza y probabilidades de las tres clases, todo en el navegador.

### HT-04 — OpenCV + TensorFlow Lite

```powershell
python scripts/predecir_opencv_tflite.py ruta\a\tu\imagen.jpg
# o un lote completo:
python scripts/predecir_opencv_tflite.py --lote datos_prueba/papel
```

Registra predicción, confianza y **tiempo de inferencia en ms**.

---

## Notas técnicas importantes

- **Keras 3 vs HDF5**: Keras 3 no guarda `.h5`. El script de conversión
  reconstruye la arquitectura en `tf_keras` (Keras 2.x), copia los pesos
  capa a capa y **verifica que las salidas coincidan** (diff < 1e-3)
  antes de exportar.
- **Orden de etiquetas**: `["papel", "plastico", "metal"]` — idéntico en
  Python (`CLASES`), `web/modelo/labels.json` y el JS.
- **Preprocesamiento** (idéntico en los 3 entornos):
  `resize 224×224 → /255 → ×2−1 → rango [-1,1] → float32`.
- **Aumento de datos** solo en entrenamiento: flip horizontal,
  brillo y contraste.
- **Transfer learning**: MobileNetV2 con pesos ImageNet, backbone
  congelado; el script soporta `--fine-tuning` para evaluar la
  descongelación parcial.

---

## Resultados (dataset real definitivo)

Dataset: **300 fotografías reales** (100/clase) seleccionadas por
`scripts/seleccionar_dataset.py` con semilla 42 y separación por grupos
anti-fuga (dHash). División: **240 train / 60 test**.

| Modelo | Accuracy test | Macro F1 |
|---|---|---|
| Sequential (MobileNetV2 + Dense128) | **95.0 %** | 0.9504 |
| Functional (MobileNetV2 + cabeza profunda) | **95.0 %** | 0.9496 |

Modelo exportado: **Sequential** (misma accuracy, macro F1 marginalmente
superior y arquitectura más simple).

- TFLite sobre las 60 imágenes de prueba: **accuracy 95.0 %**, ~8.4 ms/imagen.
- Detalle en `resultados/metricas/` y `resultados/predicciones/`.
- `datos_prueba/` contiene solo imágenes sintéticas de validación técnica;
  no participa en los resultados académicos.

---

## Limitaciones y mejoras futuras

- Dataset pequeño (mínimo 20/clase): se recomienda ampliar a 40–60/clase.
- Entrenamiento en CPU (Windows nativo no tiene GPU en TF ≥2.11).
- Fine-tuning del backbone puede mejorar la accuracy si el resultado
  queda bajo el 85 %.
- Cuantización del TFLite (uint8) reduciría el tamaño ~4× a costa de
  precisión; no aplicada para no degradar métricas sin evaluar.
- Extensión TinyML: ver explicación en el informe (HT-04).
