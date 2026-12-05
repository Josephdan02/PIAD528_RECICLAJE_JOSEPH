/* RECYCLE VISION AI — inferencia en el navegador con TensorFlow.js
   Preprocesamiento identico al entrenamiento:
   decode -> resize 224x224 -> /255 -> *2-1 (rango [-1,1]). */

const CLASES_FALLBACK = ["papel", "plastico", "metal"];
const TAMANO = 224;
// Colores por clase (misma paleta que el CSS)
const COLORES_CLASE = {
  papel: "#FF6B00",
  plastico: "#CCFF00",
  metal: "#00F0FF",
};

const $ = (id) => document.getElementById(id);

const inputImagen = $("inputImagen");
const zonaCarga = $("zonaCarga");
const vistaPrevia = $("vistaPrevia");
const imgPrevia = $("imgPrevia");
const vistaVacia = $("vistaVacia");
const btnLimpiar = $("btnLimpiar");
const tarjetaResultado = $("tarjetaResultado");
const resultadoClase = $("resultadoClase");
const resultadoConfianza = $("resultadoConfianza");
const resultadoBarras = $("resultadoBarras");
const estadoModelo = $("estadoModelo");
const textoEstado = $("textoEstado");
const mensajeError = $("mensajeError");
const infoArquitectura = $("infoArquitectura");
const infoEntrada = $("infoEntrada");

let modelo = null;
let etiquetas = CLASES_FALLBACK;
let imagenActual = null; // HTMLImageElement

/* ------------------------------------------------------------------ */
/* Estado del modelo                                                   */
/* ------------------------------------------------------------------ */
function estadoCarga(texto, clase) {
  textoEstado.textContent = texto;
  estadoModelo.className = "estado-modelo" + (clase ? " estado-modelo--" + clase : "");
}

async function cargarEtiquetas() {
  try {
    const resp = await fetch("modelo/labels.json", { cache: "no-store" });
    if (resp.ok) {
      const data = await resp.json();
      if (Array.isArray(data.labels) && data.labels.length === 3) {
        etiquetas = data.labels;
      }
    }
  } catch (_) { /* se usan las etiquetas por defecto */ }
}

async function cargarModelo() {
  estadoCarga("Cargando modelo…");
  try {
    modelo = await tf.loadGraphModel("modelo/model.json");
    estadoCarga("MODELO LISTO", "listo");
    infoArquitectura.textContent = "MobileNetV2 · Transfer Learning";
    infoEntrada.textContent = `${TAMANO} × ${TAMANO} px`;
    const backend = tf.getBackend();
    const telB = document.getElementById("teleBackend");
    const infoB = document.getElementById("infoBackend");
    if (telB) telB.textContent = backend.toUpperCase();
    if (infoB) infoB.textContent = backend.toUpperCase();
  } catch (err) {
    console.error(err);
    estadoCarga("Modelo no disponible", "error");
    mensajeError.hidden = false;
    mensajeError.textContent =
      "No se pudo cargar el modelo. Ejecuta la conversión (ver README) y " +
      "asegúrate de servir la carpeta con 'python -m http.server 8000'.";
  }
}

/* ------------------------------------------------------------------ */
/* Selección / arrastre de imagen                                      */
/* ------------------------------------------------------------------ */
function mostrarImagen(file) {
  if (!file || !file.type.startsWith("image/")) {
    mensajeError.hidden = false;
    mensajeError.textContent = "El archivo seleccionado no es una imagen.";
    return;
  }
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.onload = () => {
    imagenActual = img;
    imgPrevia.src = url;
    imgPrevia.hidden = false;
    vistaVacia.hidden = true;
    btnLimpiar.disabled = false;
    tarjetaResultado.hidden = false;
    mensajeError.hidden = true;
    predecir();
  };
  img.onerror = () => {
    mensajeError.hidden = false;
    mensajeError.textContent = "No se pudo leer la imagen seleccionada.";
  };
  img.src = url;
}

inputImagen.addEventListener("change", (e) => {
  if (e.target.files[0]) mostrarImagen(e.target.files[0]);
});

["dragenter", "dragover"].forEach((ev) =>
  zonaCarga.addEventListener(ev, (e) => {
    e.preventDefault();
    zonaCarga.classList.add("arrastrando");
  })
);
["dragleave", "drop"].forEach((ev) =>
  zonaCarga.addEventListener(ev, (e) => {
    e.preventDefault();
    zonaCarga.classList.remove("arrastrando");
  })
);
zonaCarga.addEventListener("drop", (e) => {
  const file = e.dataTransfer.files && e.dataTransfer.files[0];
  if (file) mostrarImagen(file);
});

btnLimpiar.addEventListener("click", () => {
  inputImagen.value = "";
  imagenActual = null;
  imgPrevia.hidden = true;
  imgPrevia.removeAttribute("src");
  vistaVacia.hidden = false;
  btnLimpiar.disabled = true;
  tarjetaResultado.hidden = true;
  resultadoBarras.innerHTML = "";
});

/* ------------------------------------------------------------------ */
/* Inferencia                                                          */
/* ------------------------------------------------------------------ */
async function predecir() {
  if (!modelo || !imagenActual) return;
  estadoCarga("Infiriendo…");
  await tf.nextFrame();

  const tensor = tf.tidy(() => {
    const img = tf.browser.fromPixels(imagenActual, 3); // RGB, [0,255]
    const resized = tf.image.resizeBilinear(img, [TAMANO, TAMANO]);
    const norm = resized.div(255);        // [0,1]
    const centrado = norm.mul(2).sub(1);  // [-1,1]  (igual que entrenamiento)
    return centrado.expandDims(0);        // [1,224,224,3]
  });

  const t0 = performance.now();
  const salida = modelo.predict(tensor);
  const probs = await salida.data();
  const ms = performance.now() - t0;
  tensor.dispose();
  salida.dispose();

  const telI = document.getElementById("teleInferencia");
  if (telI) telI.textContent = ms.toFixed(0) + " ms";
  window.dispatchEvent(new Event("rv:prediccion"));
  if (typeof window.__pulsoEscaner === "function") window.__pulsoEscaner();

  const valores = Array.from(probs);
  const idxMayor = valores.indexOf(Math.max(...valores));
  const confianza = valores[idxMayor] * 100;

  resultadoClase.textContent = etiquetas[idxMayor];
  resultadoClase.className = "resultado__clase clase-" + etiquetas[idxMayor];
  resultadoConfianza.textContent = confianza.toFixed(1) + "%";

  resultadoBarras.innerHTML = "";
  etiquetas.forEach((nombre, i) => {
    const pct = valores[i] * 100;
    const esGanadora = i === idxMayor;
    const tenue = pct < 5;
    const fila = document.createElement("div");
    fila.className = "barra-clase"
      + (esGanadora ? " barra-clase--ganadora" : "")
      + (tenue ? " barra-clase--tenue" : "");
    fila.innerHTML = `
      <span class="barra-clase__nombre">${nombre}</span>
      <span class="barra-clase__pista">
        <span class="barra-clase__valor barra-clase__valor--${nombre}"
              style="width:0%"></span>
      </span>
      <span class="barra-clase__pct">${pct.toFixed(1)}%</span>`;
    resultadoBarras.appendChild(fila);
    const barra = fila.querySelector(".barra-clase__valor");
    barra.style.background = COLORES_CLASE[nombre] || "#48CAE4";
    if (esGanadora) {
      barra.style.boxShadow = `0 0 14px ${COLORES_CLASE[nombre] || "#48CAE4"}, 0 0 30px ${COLORES_CLASE[nombre] || "#48CAE4"}55`;
    }
    requestAnimationFrame(() =>
      requestAnimationFrame(() => { barra.style.width = pct + "%"; })
    );
  });

  if (estadoModelo.classList.contains("estado-modelo--error")) {
    estadoCarga("Modelo listo", "listo");
  } else {
    estadoCarga("Modelo listo", "listo");
  }
}

/* ------------------------------------------------------------------ */
/* Inicio                                                              */
cargarEtiquetas().then(cargarModelo);
