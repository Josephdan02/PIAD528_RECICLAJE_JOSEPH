/* RECYCLE VISION AI — interacciones UI: tilt 3D, botones magnéticos,
   escaneo del visor al predecir. No toca la lógica de inferencia. */
(function () {
  "use strict";

  // ---------- Tilt 3D en módulos ----------
  document.querySelectorAll(".modulo").forEach((mod) => {
    mod.addEventListener("pointermove", (e) => {
      const r = mod.getBoundingClientRect();
      const px = (e.clientX - r.left) / r.width - 0.5;
      const py = (e.clientY - r.top) / r.height - 0.5;
      mod.style.transform =
        `perspective(1200px) rotateY(${px * 5}deg) rotateX(${-py * 5}deg)`;
    });
    mod.addEventListener("pointerleave", () => {
      mod.style.transform = "perspective(1200px) rotateY(0) rotateX(0)";
    });
  });

  // ---------- Botones magnéticos ----------
  document.querySelectorAll(".btn-mecanico, .zona-carga").forEach((el) => {
    el.addEventListener("pointermove", (e) => {
      const r = el.getBoundingClientRect();
      const dx = e.clientX - (r.left + r.width / 2);
      const dy = e.clientY - (r.top + r.height / 2);
      el.style.translate = `${dx * 0.04}px ${dy * 0.04}px`;
    });
    el.addEventListener("pointerleave", () => { el.style.translate = ""; });
  });

  // ---------- Escaneo del visor tras inferencia ----------
  // app.js dispara el evento 'rv:prediccion' al terminar predecir()
  const visor = document.getElementById("visorOptico");
  window.addEventListener("rv:prediccion", () => {
    if (!visor) return;
    visor.classList.remove("visor--escaneando");
    void visor.offsetWidth; // reinicia la animación
    visor.classList.add("visor--escaneando");
    setTimeout(() => visor.classList.remove("visor--escaneando"), 1400);
  });
})();
