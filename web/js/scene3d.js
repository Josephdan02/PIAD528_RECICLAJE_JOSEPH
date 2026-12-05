/* RECYCLE VISION AI — escena WebGL hero (Three.js r149, UMD)
   Núcleo de obsidiana metálica (MeshPhysicalMaterial) + jaula geodésica
   wireframe Bio-Acid Lime + anillos Cobalt. Luces de estudio, parallax
   con ratón (lerp) y pulso de inferencia (window.__pulsoEscaner). */
(function () {
  const canvas = document.getElementById("canvas3d");
  if (!canvas || typeof THREE === "undefined") return;

  const renderer = new THREE.WebGLRenderer({
    canvas, antialias: true, alpha: true, powerPreference: "high-performance",
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;

  const escena = new THREE.Scene();
  escena.fog = new THREE.FogExp2(0x07090b, 0.05);

  const camara = new THREE.PerspectiveCamera(48, 1, 0.1, 100);
  camara.position.set(0, 0, 7);

  // ---------- Luces de estudio ----------
  escena.add(new THREE.AmbientLight(0x223038, 0.55));
  const key = new THREE.DirectionalLight(0xffffff, 1.15);
  key.position.set(4, 6, 5);
  escena.add(key);
  const rimLima = new THREE.PointLight(0xccff00, 1.4, 12);
  rimLima.position.set(-4.5, 2.5, -2);
  escena.add(rimLima);
  const rimCobalto = new THREE.PointLight(0x00f0ff, 1.2, 12);
  rimCobalto.position.set(4, -2, -2.5);
  escena.add(rimCobalto);

  // ---------- Núcleo: obsidiana metálica ----------
  const geoNucleo = new THREE.IcosahedronGeometry(1.55, 2);
  const matNucleo = new THREE.MeshPhysicalMaterial({
    color: 0x0d131a,
    metalness: 0.85,
    roughness: 0.15,
    clearcoat: 0.6,
    clearcoatRoughness: 0.25,
    envMapIntensity: 1.2,
  });
  const nucleo = new THREE.Mesh(geoNucleo, matNucleo);

  // Jaula geodésica wireframe Bio-Acid Lime
  const jaula = new THREE.LineSegments(
    new THREE.WireframeGeometry(new THREE.IcosahedronGeometry(1.62, 1)),
    new THREE.LineBasicMaterial({ color: 0xccff00, transparent: true, opacity: 0.55 })
  );
  nucleo.add(jaula);

  // Aristas nítidas lima sobre el núcleo
  const aristas = new THREE.LineSegments(
    new THREE.EdgesGeometry(geoNucleo, 15),
    new THREE.LineBasicMaterial({ color: 0xccff00, transparent: true, opacity: 0.28 })
  );
  nucleo.add(aristas);
  escena.add(nucleo);

  // ---------- Anillos orbitales Cobalt ----------
  const anillo = new THREE.Mesh(
    new THREE.TorusGeometry(2.55, 0.014, 8, 140),
    new THREE.MeshBasicMaterial({ color: 0x00f0ff, transparent: true, opacity: 0.55 })
  );
  anillo.rotation.x = Math.PI / 2.35;
  const anillo2 = new THREE.Mesh(
    new THREE.TorusGeometry(3.0, 0.008, 8, 140),
    new THREE.MeshBasicMaterial({ color: 0xccff00, transparent: true, opacity: 0.3 })
  );
  anillo2.rotation.set(Math.PI / 1.7, 0.45, 0);
  escena.add(anillo, anillo2);

  // ---------- Esqueletos exteriores tenues ----------
  const wire1 = new THREE.LineSegments(
    new THREE.WireframeGeometry(new THREE.DodecahedronGeometry(3.4, 0)),
    new THREE.LineBasicMaterial({ color: 0x8b949e, transparent: true, opacity: 0.12 })
  );
  const wire2 = new THREE.LineSegments(
    new THREE.WireframeGeometry(new THREE.OctahedronGeometry(4.1, 0)),
    new THREE.LineBasicMaterial({ color: 0x00f0ff, transparent: true, opacity: 0.08 })
  );
  escena.add(wire1, wire2);

  // ---------- Partículas ambientales ----------
  const N = 350;
  const pos = new Float32Array(N * 3);
  for (let i = 0; i < N; i++) {
    pos[i * 3] = (Math.random() - 0.5) * 18;
    pos[i * 3 + 1] = (Math.random() - 0.5) * 10;
    pos[i * 3 + 2] = (Math.random() - 0.5) * 10 - 2;
  }
  const geoP = new THREE.BufferGeometry();
  geoP.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  const puntos = new THREE.Points(geoP,
    new THREE.PointsMaterial({ color: 0x8b949e, size: 0.02, transparent: true, opacity: 0.5 }));
  escena.add(puntos);

  // ---------- Interacción ----------
  const raton = { x: 0, y: 0, tx: 0, ty: 0 };
  window.addEventListener("pointermove", (e) => {
    raton.tx = (e.clientX / window.innerWidth - 0.5) * 2;
    raton.ty = (e.clientY / window.innerHeight - 0.5) * 2;
  });

  let pulso = 0;
  window.__pulsoEscaner = () => { pulso = 1; };

  function resize() {
    const w = canvas.clientWidth || window.innerWidth;
    const h = canvas.clientHeight || window.innerHeight;
    renderer.setSize(w, h, false);
    camara.aspect = w / h;
    camara.updateProjectionMatrix();
  }
  window.addEventListener("resize", resize);
  // Observa también el contenedor por si el grid cambia de tamaño
  // sin que cambie la ventana (rotación, devtools, etc.)
  if (typeof ResizeObserver !== "undefined") {
    new ResizeObserver(resize).observe(canvas.parentElement || canvas);
  }
  resize();

  const reloj = new THREE.Clock();
  let frameCount = 0, fpsTime = performance.now();

  function loop() {
    requestAnimationFrame(loop);
    const t = reloj.getElapsedTime();
    pulso *= 0.9;

    raton.x += (raton.tx - raton.x) * 0.04;
    raton.y += (raton.ty - raton.y) * 0.04;

    // escala sutil del pulso + respiración
    const escala = 1 + pulso * 0.09 + Math.sin(t * 1.4) * 0.012;
    nucleo.scale.setScalar(escala);
    jaula.material.opacity = 0.45 + pulso * 0.5;
    rimLima.intensity = 1.4 + pulso * 3.5;
    rimCobalto.intensity = 1.2 + pulso * 2.5;

    nucleo.rotation.y = t * 0.22 + raton.x * 0.6;
    nucleo.rotation.x = raton.y * 0.4 + Math.sin(t * 0.4) * 0.08;
    wire1.rotation.y = -t * 0.05; wire1.rotation.x = raton.y * 0.15;
    wire2.rotation.y = t * 0.04; wire2.rotation.z = raton.x * 0.1;
    anillo.rotation.z = t * 0.2;
    anillo2.rotation.z = -t * 0.15;
    puntos.rotation.y = t * 0.02;

    escena.position.x = raton.x * 0.4;
    escena.position.y = -raton.y * 0.25;

    renderer.render(escena, camara);

    frameCount++;
    const now = performance.now();
    if (now - fpsTime > 500) {
      const fps = Math.round(frameCount * 1000 / (now - fpsTime));
      frameCount = 0; fpsTime = now;
      const chip = document.getElementById("teleFps");
      if (chip) chip.textContent = fps;
    }
  }
  loop();
})();
