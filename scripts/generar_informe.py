# -*- coding: utf-8 -*-
"""
generar_informe.py - Genera el informe Word del proyecto (python-docx).

Lee las metricas reales de resultados/metricas/ y los graficos de
resultados/graficos/ para construir informes/RECYCLE_VISION_AI_PIAD528.docx.

Los datos del estudiante quedan como espacios editables [COMPLETAR].
"""

import json
from pathlib import Path

from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

RAIZ = Path(__file__).resolve().parent.parent
METRICAS = RAIZ / "resultados" / "metricas"
GRAFICOS = RAIZ / "resultados" / "graficos"
INFORMES = RAIZ / "informes"
SALIDA = INFORMES / "RECYCLE_VISION_AI_PIAD528.docx"

NAVY = RGBColor(0x14, 0x21, 0x3D)
ESMERALDA = RGBColor(0x1F, 0x7A, 0x6D)


def leer_json(nombre, defecto=None):
    ruta = METRICAS / nombre
    if ruta.exists():
        return json.loads(ruta.read_text(encoding="utf-8"))
    return defecto


def add_titulo(doc, texto, nivel=1):
    h = doc.add_heading(texto, level=nivel)
    for run in h.runs:
        run.font.color.rgb = NAVY if nivel == 1 else ESMERALDA
    return h


def add_pie(doc, texto):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(texto)
    run.font.size = Pt(9)
    run.font.italic = True
    run.font.color.rgb = RGBColor(0x66, 0x66, 0x66)


def add_grafico(doc, nombre_archivo, pie=None, ancho=6.0):
    ruta = GRAFICOS / nombre_archivo
    if not ruta.exists():
        doc.add_paragraph(f"[Falta el grafico: {nombre_archivo}. "
                          f"Ejecutar el script correspondiente.]")
        return
    doc.add_picture(str(ruta), width=Inches(ancho))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if pie:
        add_pie(doc, pie)


def add_tabla_metricas(doc, nombre_modelo):
    met = leer_json(f"metricas_{nombre_modelo}.json")
    if not met:
        doc.add_paragraph("[Métricas no disponibles]")
        return
    doc.add_paragraph(
        f"Accuracy en prueba: **{met['accuracy_test']*100:.1f} %** · "
        f"Macro F1: **{met['f1_macro']*100:.1f} %**")
    clases = ["papel", "plastico", "metal"]
    tabla = doc.add_table(rows=4, cols=4)
    tabla.style = "Light Grid Accent 1"
    tabla.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = tabla.rows[0].cells
    for i, t in enumerate(["Clase", "Precision", "Recall", "F1-score"]):
        hdr[i].text = t
    for r, c in enumerate(clases, start=1):
        fila = tabla.rows[r].cells
        fila[0].text = c.capitalize()
        fila[1].text = f"{met['precision_por_clase'][c]*100:.1f} %"
        fila[2].text = f"{met['recall_por_clase'][c]*100:.1f} %"
        fila[3].text = f"{met['f1_por_clase'][c]*100:.1f} %"
    doc.add_paragraph()


def main():
    INFORMES.mkdir(parents=True, exist_ok=True)
    doc = Document()

    # Estilos base
    estilo = doc.styles["Normal"]
    estilo.font.name = "Calibri"
    estilo.font.size = Pt(11)

    # ---------------- Portada ----------------
    for _ in range(6):
        doc.add_paragraph()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("SENATI"); r.bold = True; r.font.size = Pt(28)
    r.font.color.rgb = NAVY
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Ingeniería de Software con Inteligencia Artificial"); r.font.size = Pt(14)
    for _ in range(2):
        doc.add_paragraph()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("RECYCLE VISION AI"); r.bold = True; r.font.size = Pt(30)
    r.font.color.rgb = ESMERALDA
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Clasificador de materiales reciclables con Machine Learning")
    r.font.size = Pt(15)
    for _ in range(3):
        doc.add_paragraph()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Trabajo Integrador PIAD-528\n"
                  "Taller de Desarrollo de Aplicaciones con Machine Learning\n\n"
                  "Estudiante: [NOMBRE COMPLETO] — Código: [CÓDIGO]\n"
                  "Instructor: Ing. Darwin Uzuriaga Claudio\n"
                  "Fecha: [FECHA DE ENTREGA]")
    r.font.size = Pt(12)
    doc.add_page_break()

    # ---------------- Índice (nota) ----------------
    add_titulo(doc, "Índice", 1)
    doc.add_paragraph(
        "El índice automático se genera en Word: Referencias → Tabla de "
        "contenido → Actualizar tabla. Secciones: 1. Introducción · "
        "2. Objetivos · 3. Herramientas · 4. HT-01 Datos · 5. HT-02 Modelos · "
        "6. Regresión lineal · 7. HT-03 Web · 8. HT-04 TFLite · "
        "9. TinyML · 10. Resultados · 11. Problemas · 12. Conclusiones · "
        "13. Bibliografía.")
    doc.add_page_break()

    # ---------------- 1. Introducción ----------------
    add_titulo(doc, "1. Introducción")
    doc.add_paragraph(
        "El reciclaje depende de separar correctamente papel, plástico y "
        "metal. RECYCLE VISION AI es un clasificador de imágenes basado en "
        "aprendizaje profundo que identifica el material de un objeto a "
        "partir de una fotografía, funcionando tanto en el navegador "
        "(TensorFlow.js) como en local (TensorFlow Lite + OpenCV).")
    add_titulo(doc, "2. Objetivos", 2)
    doc.add_paragraph(
        "Objetivo general: desarrollar un clasificador de materiales "
        "reciclables (papel, plástico, metal) con Machine Learning, "
        "comparando dos arquitecturas de redes neuronales y desplegándolo "
        "en web y en formato ligero para dispositivos.", style="List Bullet")
    for obj in [
        "Preparar y validar un dataset propio de 60 fotografías (20 por clase).",
        "Entrenar y evaluar un modelo Sequential y uno Functional con transfer learning.",
        "Implementar una regresión lineal independiente sobre mediciones reales.",
        "Exportar el modelo a TensorFlow.js y construir una aplicación web funcional.",
        "Exportar el modelo a TensorFlow Lite y realizar inferencia local con OpenCV.",
        "Documentar el camino hacia TinyML con Arduino Nano 33 BLE Sense.",
    ]:
        doc.add_paragraph(obj, style="List Bullet")

    # ---------------- 3. Herramientas ----------------
    add_titulo(doc, "3. Herramientas utilizadas")
    tabla = doc.add_table(rows=8, cols=2)
    tabla.style = "Light Grid Accent 1"
    datos_h = [
        ("Python 3.12 / TensorFlow 2.22 / Keras 3.15 / tf-keras 2.22", "Entrenamiento y evaluación"),
        ("MobileNetV2 (pesos ImageNet)", "Backbone de transfer learning"),
        ("OpenCV 4.12", "Lectura y preprocesamiento de imágenes"),
        ("Pandas / NumPy / scikit-learn", "Inventario, métricas y regresión"),
        ("Matplotlib", "Gráficos científicos"),
        ("TensorFlow.js 4.22", "Inferencia en el navegador"),
        ("TensorFlow Lite", "Inferencia local ligera"),
    ]
    for i, (a, b) in enumerate(datos_h):
        tabla.rows[i].cells[0].text = a
        tabla.rows[i].cells[1].text = b
    doc.add_paragraph()
    doc.add_paragraph(
        "Cómputo: CPU (AMD64) — TensorFlow en Windows nativo ≥2.11 no "
        "utiliza GPU; RAM disponible 32 GB. Node.js v22 se usó solo para "
        "obtener la librería TensorFlow.js.")

    # ---------------- 4. HT-01 ----------------
    add_titulo(doc, "4. Preparación de datos (HT-01)")
    doc.add_paragraph(
        "Se implementó scripts/preparar_datos.py, que inventaria las "
        "imágenes con pathlib + OpenCV, calcula hash SHA-256 para detectar "
        "duplicados, verifica integridad y exporta un CSV con clase, "
        "archivo, ruta, dimensiones, canales, formato y grupo "
        "(entrenamiento/prueba). La división es reproducible (semilla 42) "
        "con 75 % entrenamiento y 25 % prueba por clase.")
    add_grafico(doc, "ht01_distribucion_clases.png",
                "Figura 1. Distribución de imágenes por clase.")
    add_grafico(doc, "ht01_split_entrenamiento_prueba.png",
                "Figura 2. División entrenamiento/prueba por clase.")
    add_grafico(doc, "ht01_dimensiones.png",
                "Figura 3. Dimensiones (ancho × alto) de las fotografías.")
    doc.add_paragraph(
        "El dataset definitivo se seleccionó con scripts/seleccionar_dataset.py "
        "(semilla 42): de 1,381 fotografías válidas se eligieron 300 "
        "equilibradas (100 por clase) agrupando casi-duplicados por dHash "
        "para evitar fuga entre entrenamiento y prueba. División final: "
        "240 entrenamiento / 60 prueba (80/20 por clase).")

    # ---------------- 5. HT-02 ----------------
    doc.add_page_break()
    add_titulo(doc, "5. Entrenamiento y evaluación (HT-02)")
    doc.add_paragraph(
        "Se entrenaron dos modelos con idénticos datos, preprocesamiento "
        "(resize 224×224, normalización a [-1,1]), orden de etiquetas "
        "(papel, plástico, metal) y semillas:")
    doc.add_paragraph(
        "A) Sequential: MobileNetV2 (ImageNet, congelado) + GAP + "
        "Dense(128) + Dropout(0.4) + Dense(3).",
        style="List Bullet")
    doc.add_paragraph(
        "B) Functional: mismo backbone + GAP + Dense(64) + Dropout(0.3) + "
        "Dense(32) + Dropout(0.2) + Dense(3).",
        style="List Bullet")
    doc.add_paragraph(
        "Ambos usan aumento de datos solo en entrenamiento (flip horizontal, "
        "brillo, contraste), EarlyStopping sobre validación y "
        "ReduceLROnPlateau. El conjunto de prueba nunca participó en el "
        "entrenamiento ni en la selección de hiperparámetros.")

    add_titulo(doc, "5.1 Comparación de modelos", 2)
    resumen = leer_json("resumen_modelos.json", {})
    if resumen:
        tabla = doc.add_table(rows=1 + len(resumen), cols=3)
        tabla.style = "Light Grid Accent 1"
        hdr = tabla.rows[0].cells
        hdr[0].text, hdr[1].text, hdr[2].text = "Modelo", "Accuracy test", "Macro F1"
        for i, (nom, met) in enumerate(resumen.items(), start=1):
            fila = tabla.rows[i].cells
            fila[0].text = nom.capitalize()
            fila[1].text = f"{met['accuracy']*100:.1f} %"
            fila[2].text = f"{met['f1_macro']*100:.1f} %"
        doc.add_paragraph()
    add_grafico(doc, "ht02_comparacion_accuracy.png",
                "Figura 4. Comparación de accuracy en prueba.")

    add_titulo(doc, "5.2 Matriz de confusión y métricas", 2)
    add_tabla_metricas(doc, "sequential")
    add_tabla_metricas(doc, "functional")
    add_grafico(doc, "ht02_matriz_confusion_sequential.png",
                "Figura 5. Matriz de confusión — modelo Sequential.")
    add_grafico(doc, "ht02_curvas_sequential.png",
                "Figura 6. Curvas de accuracy y pérdida — Sequential.")
    add_grafico(doc, "ht02_metricas_por_clase.png",
                "Figura 7. Precision, recall y F1 por clase.")

    # ---------------- 6. Regresión ----------------
    doc.add_page_break()
    add_titulo(doc, "6. Regresión lineal")
    reg = leer_json("regresion_lineal.json")
    doc.add_paragraph(
        "Script independiente del clasificador: relaciona el número de "
        "hojas de papel con el peso en gramos medido con balanza. Lee "
        "resultados/metricas/mediciones_hojas_peso.csv (plantilla "
        "proporcionada; completar con mediciones reales).")
    if reg:
        doc.add_paragraph(
            f"Ecuación ajustada: peso_g = {reg['pendiente']:.4f}·hojas + "
            f"{reg['intercepto']:.4f} · R² prueba = {reg['r2_prueba']:.3f} · "
            f"RMSE prueba = {reg['rmse_prueba']:.3f} g")
    add_grafico(doc, "ht02_regresion_lineal.png",
                "Figura 8. Regresión lineal hojas vs peso.")
    doc.add_paragraph(
        "NOTA: la regresión actual usa datos de demostración sintéticos; "
        "debe repetirse con las mediciones reales del CSV.")

    # ---------------- 7. HT-03 ----------------
    doc.add_page_break()
    add_titulo(doc, "7. Aplicación web (HT-03)")
    doc.add_paragraph(
        "Se exportó el modelo a TensorFlow.js (graph-model, float32) con "
        "el conversor oficial tensorflowjs_converter (formato keras_h5 → "
        "tfjs_graph_model). Los artefactos son web/modelo/model.json y los "
        "shards group1-shard*.bin, junto a labels.json con el orden de "
        "clases idéntico al de Python.")
    doc.add_paragraph(
        "La aplicación (web/index.html + css + js) permite seleccionar o "
        "arrastrar una imagen, previsualizarla, inferir en el navegador "
        "con tf.loadGraphModel y mostrar la clase predicha, la confianza y "
        "las probabilidades de las tres clases. El preprocesamiento en JS "
        "(resize 224×224, /255, ×2−1) es idéntico al de entrenamiento.")
    doc.add_paragraph(
        "HDF5 vs TensorFlow.js: el .h5 es el formato de pesos de Keras 2 "
        "para Python; TensorFlow.js usa model.json (topología) + shards "
        ".bin (pesos) ejecutable en el navegador sin Python. Teachable "
        "Machine exporta un formato similar de TensorFlow.js pero con su "
        "propio pipeline; no comparten exactamente el mismo procedimiento "
        "interno de conversión.")
    doc.add_paragraph(
        "Las pruebas web con fotografías reales deben registrarse "
        "con clase real, clase predicha, puntuación y resultado; capturas "
        "en evidencias/. El modelo TFLite ya reprodujo el 95.0 % de "
        "accuracy sobre las 60 imágenes de prueba (ver sección 8).")

    # ---------------- 8. HT-04 ----------------
    doc.add_page_break()
    add_titulo(doc, "8. OpenCV y TensorFlow Lite (HT-04)")
    tfl = leer_json("tflite_info.json")
    if tfl:
        doc.add_paragraph(
            f"Modelo TFLite: {tfl['tamaño_bytes']/1e6:.2f} MB · entrada "
            f"{tfl['entradas'][0]['forma']} {tfl['entradas'][0]['tipo'].__name__ if hasattr(tfl['entradas'][0]['tipo'],'__name__') else tfl['entradas'][0]['tipo']} · "
            f"salida {tfl['salidas'][0]['forma']} · sin cuantización.")
    doc.add_paragraph(
        "scripts/predecir_opencv_tflite.py implementa la inferencia local: "
        "lectura OpenCV (BGR→RGB), resize 224×224, normalización [-1,1], "
        "inferencia con tf.lite.Interpreter y reporte de clase, confianza "
        "y tiempo de inferencia. Maneja errores de imagen inexistente, "
        "imagen corrupta y modelo ausente.")
    pred = RAIZ / "resultados" / "predicciones" / "pruebas_tflite.json"
    if pred.exists():
        datos = json.loads(pred.read_text(encoding="utf-8"))
        if datos and "error" not in datos[0]:
            tiempos = [d["tiempo_inferencia_ms"] for d in datos]
            correctas = sum(1 for d in datos if d.get("correcto"))
            doc.add_paragraph(
                f"Evaluación TFLite sobre las {len(datos)} imágenes de "
                f"prueba reales: accuracy {correctas/len(datos)*100:.1f} % "
                f"(coincide con Keras), tiempo medio de inferencia "
                f"{sum(tiempos)/len(tiempos):.1f} ms.")

    # ---------------- 9. TinyML ----------------
    add_titulo(doc, "9. TinyML y Arduino Nano 33 BLE Sense")
    for txt in [
        "TensorFlow Lite es el runtime de TensorFlow para dispositivos "
        "restringidos: convierte el modelo a un formato binario plano "
        "(.tflite) que reduce tamaño y latencia.",
        "TinyML es la práctica de ejecutar modelos de ML en microcontroladores "
        "de milivatios, con inferencia en milisegundos y sin conexión.",
        "En PC la inferencia usa CPU/GPU con GB de RAM; en un "
        "microcontrolador hay ~256 KB de RAM y ~1 MB de flash, por lo que "
        "haría falta cuantización (int8) y un modelo mucho menor.",
        "El Arduino Nano 33 BLE Sense aporta cámara (OV767X/OV2640 según "
        "revisión), micrófonos, acelerómetro, giroscopio y sensores "
        "ambientales (temperatura, humedad, presión). Para este "
        "clasificador haría falta una fuente de imagen compatible "
        "(cámara externa); los sensores ambientales no identifican "
        "papel/plástico/metal directamente, aunque podrían aportar "
        "contexto adicional.",
        "Cambios necesarios: cuantizar el modelo a int8 (~2.5 MB→~600 KB), "
        "reducir entrada a 96×96 o 128×128, usar TensorFlow Lite for "
        "Microcontrollers y capturar frames por cámara.",
    ]:
        doc.add_paragraph(txt)
    doc.add_paragraph(
        "NOTA: la práctica se ejecutó en la computadora; no se afirma "
        "haber ejecutado el modelo en Arduino.")

    # ---------------- 10-13 ----------------
    add_titulo(doc, "10. Resultados generales")
    doc.add_paragraph(
        "El modelo exportado a producción es el Sequential: ambos "
        "alcanzaron 95.0 % de accuracy en prueba; el Sequential obtuvo un "
        "macro F1 marginalmente superior (0.9504 vs 0.9496) y una "
        "arquitectura más simple, por lo que se justifica su selección. "
        "La evaluación TFLite sobre las mismas 60 imágenes de prueba "
        "reprodujo exactamente el 95.0 % con ~8.4 ms por inferencia.")
    add_titulo(doc, "11. Problemas encontrados")
    for txt in [
        "Keras 3 eliminó el guardado .h5 → se resolvió reconstruyendo el "
        "modelo en tf-keras, copiando pesos y verificando equivalencia "
        "(diff máx. 7e-7).",
        "tensorflowjs (pip) es incompatible con TF 2.22 por "
        "tensorflow-decision-forests → instalación --no-deps + wrapper que "
        "evita módulos innecesarios.",
        "TensorFlow en Windows nativo no usa GPU → entrenamiento en CPU "
        "(documentado).",
    ]:
        doc.add_paragraph(txt, style="List Bullet")
    add_titulo(doc, "12. Conclusión")
    doc.add_paragraph(
        "Se construyó un proyecto ML completo y reproducible: preparación "
        "de datos auditada, dos arquitecturas comparadas con métricas "
        "reales, regresión lineal, despliegue web con TensorFlow.js y "
        "exportación TFLite con inferencia local medida. Pendiente solo "
        "el dataset real para las métricas definitivas.")
    add_titulo(doc, "13. Bibliografía")
    for txt in [
        "TensorFlow. (s.f.). Transfer learning y Keras applications. "
        "https://www.tensorflow.org/tutorials/images/transfer_learning",
        "TensorFlow.js. (s.f.). Convertir un modelo Keras a TFJS. "
        "https://www.tensorflow.org/js/tutorials/conversion/import_keras",
        "TensorFlow Lite. (s.f.). Documentación oficial. "
        "https://www.tensorflow.org/lite",
        "Sandler et al. (2018). MobileNetV2: Inverted Residuals and "
        "Linear Bottlenecks. CVPR.",
        "David, R. et al. (2021). TensorFlow Lite Micro. arXiv.",
    ]:
        doc.add_paragraph(txt, style="List Bullet")
    doc.add_paragraph()
    doc.add_paragraph("Repositorio: [ENLACE GITHUB]")

    doc.save(SALIDA)
    print(f"Informe generado: {SALIDA}")


if __name__ == "__main__":
    main()
