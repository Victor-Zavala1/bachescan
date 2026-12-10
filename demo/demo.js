/* BacheScan — demo estática: detector YOLO11m + SAM 2.1 en el navegador con ONNX Runtime Web (WebGPU).
 * No hay servidor: los modelos se descargan del repositorio de Hugging Face (con progreso y guardados en la Cache API del
 * navegador) y las imágenes nunca salen del equipo. La inferencia está en webgpu.js (el mismo archivo del prototipo) y la
 * medición en metros en geo.js (traducción de inference/streetview_segmenter.py).
 *
 * Modo Street View: con la clave de Google Maps Platform del visitante (solo en memoria) se carga el mapa y el visor; al
 * pulsar «Detectar» el navegador pide a Street View Static API exactamente la vista que se ve, la analiza en la GPU y mide
 * cada bache sobre el plano de la calzada. La imagen solo vive en memoria mientras se muestra. */
(function () {
  const C = window.DEMO_CONFIG;
  const $ = (id) => document.getElementById(id);
  const fmt = (x, d = 2) => Number(x).toFixed(d).replace(".", ",");
  const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const YELLOW = "#ffd600";
  const SEV = { LOW: ["#4caf50", "leve"], MEDIUM: ["#ff9800", "media"], CRITICAL: ["#f44336", "crítica"], UNKNOWN: [YELLOW, "sin medir"] };
  const LIMA = { lat: -12.0560, lng: -77.0845 };
  const KEY_RE = /^AIza[0-9A-Za-z_-]{35}$/;
  const STATIC_URL = "https://maps.googleapis.com/maps/api/streetview";

  let gpu = null, detModel = null, samModel = null, last = null, rerun = null, mode = "photos", inFlight = 0;
  let current = null;            // fotos: { file, name }
  let KEY = null;                // clave de Google del visitante: solo en esta variable, nunca en disco
  let map = null, panorama = null, svService = null, info = null, sv = null, frameShown = true, aid = 0;
  const found = [], markers = [];

  // ------------------------------------------------------------------ descarga de modelos con progreso y caché
  async function fetchModel(file, label, sizeMb) {
    const url = C.modelsBase + file;
    let cache = null;
    try { cache = await caches.open(C.cacheName); } catch { /* sin Cache API (p. ej. modo privado) */ }
    const hit = cache && await cache.match(url);
    if (hit) return new Uint8Array(await hit.arrayBuffer());
    const r = await fetch(url);
    if (!r.ok) throw new Error(`No se pudo descargar ${file} (${r.status})`);
    const total = Number(r.headers.get("content-length")) || sizeMb * 2 ** 20;
    const reader = r.body.getReader(), parts = [];
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value); got += value.length;
      busy(true, `Descargando ${label}: ${Math.min(100, Math.round(100 * got / total))} % de ${Math.round(total / 2 ** 20)} MB`);
    }
    const buf = new Uint8Array(got);
    let o = 0;
    for (const p of parts) { buf.set(p, o); o += p.length; }
    if (cache) { try { await cache.put(url, new Response(buf, { headers: { "Content-Type": "application/octet-stream" } })); } catch { /* cuota llena */ } }
    return buf;
  }

  // Cada modelo se carga una sola vez aunque lo pidan varios análisis a la vez (dos sesiones simultáneas rompen ORT)
  let detLoading = null, samLoading = null;
  function ensureDetector() {
    if (!detLoading) detLoading = loadDetector().catch((e) => { detLoading = null; throw e; });
    return detLoading;
  }
  function ensureSam() {
    if (!samLoading) samLoading = loadSamModel().catch((e) => { samLoading = null; throw e; });
    return samLoading;
  }

  async function loadDetector() {
    const d = C.detector;
    const bytes = await fetchModel(d.file, `el detector ${d.label}`, d.size_mb);
    busy(true, "Preparando el detector en la GPU…");
    const m = { ...d, url: bytes };
    await WebDet.load(m);
    detModel = m;
    $("chipModel").textContent = `Modelo: ${d.label}`; $("chipModel").className = "chip ok";
    return m;
  }

  async function loadSamModel() {
    const prec = gpu.f16 ? "fp16" : "fp32", s = C.sam[prec];
    const enc = await fetchModel(s.encoder, `SAM 2.1 (${prec.toUpperCase()}, codificador)`, s.size_mb * 0.95);
    const dec = await fetchModel(s.decoder, `SAM 2.1 (${prec.toUpperCase()}, decodificador)`, s.size_mb * 0.05);
    busy(true, "Preparando SAM 2.1 en la GPU…");
    const m = { id: s.id, encoder_url: enc, decoder_url: dec };
    await WebDet.loadSam(m);
    samModel = m;
    $("chipModel").textContent = `Modelo: ${C.detector.label} + SAM 2.1 (${prec.toUpperCase()})`;
    return m;
  }

  // ------------------------------------------------------------------ análisis (fotos y Street View)
  // view = pose de Street View (lat, lng, heading, pitch, fov, pano_id) para medir en metros, o null para una foto.
  async function analyze(img, name, view) {
    const det = await ensureDetector();
    const useSam = $("useSam").checked;
    if (useSam) await ensureSam();
    busy(true, "Analizando en tu GPU…");
    const r = await WebDet.detect(det, img, { conf: Number($("conf").value), iou: Number($("nms").value) });
    let polys = null, samMs = null;
    if (useSam) {
      const s = await WebDet.segment(samModel, img, r.dets.map((d) => d.box), r.width, r.height);
      polys = s.polygons; samMs = s.ms;
    }
    const W = r.width, H = r.height;
    const g = view && BacheGeo.geometry({ ...view, width: W, height: H });
    const dets = r.dets.map((d, k) => {
      const [x1, y1, x2, y2] = d.box;
      const poly = polys && polys[k];
      const out = { score: d.score, box: d.box, poly, severity: "UNKNOWN" };
      if (g) {
        const shape = poly || [[x1 / W, y1 / H], [x2 / W, y1 / H], [x2 / W, y2 / H], [x1 / W, y2 / H]];
        Object.assign(out, BacheGeo.measureMask(BacheGeo.polygonMask(shape, W, H), g));
      }
      return out;
    });
    last = { name, W, H, ms: r.ms, samMs, view, dets, aid: view ? view.aid : null };
    draw(); renderList();
    if (view && map) placeOnMap(last);
    return last;
  }

  async function analyzeFiles(files) {
    if (!gpu || !files.length) return;
    if (mode !== "photos") setMode("photos");
    const id = ++inFlight;
    try {
      for (let i = 0; i < files.length; i++) {
        busy(true, files.length > 1 ? `Analizando ${i + 1} de ${files.length}…` : "Analizando…");
        const img = await loadImage(files[i]);
        current = { file: files[i], name: files[i].name };
        const res = await analyze(img, files[i].name, null);
        addHistory(files[i], res);
      }
    } catch (e) { toast("Error: " + e.message); console.error(e); }
    if (id === inFlight) busy(false);
  }

  function loadImage(file) {
    const img = $("img");
    if (img.dataset.url) URL.revokeObjectURL(img.dataset.url);
    img.dataset.url = URL.createObjectURL(file);
    img.src = img.dataset.url; img.hidden = false; $("intro").hidden = true;
    return img.decode().then(() => img);
  }

  // ------------------------------------------------------------------ Street View
  function loadGoogleMaps(key) {
    return new Promise((resolve, reject) => {
      window.__bsInit = resolve;
      window.gm_authFailure = () => {
        toast("Google rechazó la clave para Maps JavaScript API. Revisa la clave y sus restricciones y recarga la página.", 12000);
      };
      const s = document.createElement("script");
      s.src = `https://maps.googleapis.com/maps/api/js?key=${encodeURIComponent(key)}&callback=__bsInit&v=weekly&language=es`;
      s.async = true;
      s.onerror = () => reject(new Error("No se pudo cargar Google Maps."));
      document.head.appendChild(s);
    });
  }

  function initStreetView() {
    map = new google.maps.Map($("map"), { center: LIMA, zoom: 16, streetViewControl: true, mapTypeControl: false, fullscreenControl: false });
    panorama = new google.maps.StreetViewPanorama($("pano"), {
      position: LIMA, pov: { heading: 0, pitch: -20 }, zoom: 1,
      addressControl: true, linksControl: true, panControl: true, motionTracking: false, fullscreenControl: false,
    });
    map.setStreetView(panorama);
    svService = new google.maps.StreetViewService();
    info = new google.maps.InfoWindow();
    map.addListener("click", (e) => openStreetView(e.latLng));
    ["pov_changed", "position_changed", "zoom_changed"].forEach((ev) => panorama.addListener(ev, onViewChanged));
  }

  function openStreetView(latLng) {
    svService.getPanorama({ location: latLng, radius: 50, source: google.maps.StreetViewSource.OUTDOOR }, (data, status) => {
      if (status !== "OK") { toast("No hay Street View a menos de 50 m de ese punto."); return; }
      panorama.setPano(data.location.pano);
      panorama.setPov({ heading: panorama.getPov().heading, pitch: -20 });
      panorama.setVisible(true);
    });
  }

  // Igual que web/app.js: la vista que se pide a la Static API tiene la forma del visor (lado mayor 640 px)
  function currentView() {
    const pov = panorama.getPov(), pos = panorama.getPosition(), box = $("pano").getBoundingClientRect();
    const scale = 640 / Math.max(box.width, box.height);
    return {
      lat: pos.lat(), lng: pos.lng(), pano_id: panorama.getPano(), heading: ((pov.heading % 360) + 360) % 360, pitch: pov.pitch,
      fov: Math.min(120, Math.max(10, 180 / Math.pow(2, panorama.getZoom()))),   // zoom 1 ≈ 90°, se reduce a la mitad por nivel
      width: Math.max(64, Math.round(box.width * scale)), height: Math.max(64, Math.round(box.height * scale)),
    };
  }

  function sameView(a, b) {
    return a && b && a.pano_id === b.pano_id && Math.abs(a.heading - b.heading) < 0.5 && Math.abs(a.pitch - b.pitch) < 0.5 && Math.abs(a.fov - b.fov) < 0.5;
  }

  function onViewChanged() {
    if (mode === "sv" && sv && !sameView(currentView(), sv.view)) { clearSvFrame(); last = null; draw(); }
  }

  function clearSvFrame() {
    if (sv && sv.url) URL.revokeObjectURL(sv.url);     // la imagen de Street View solo existe mientras se muestra
    sv = null;
    const f = $("svFrame"); f.hidden = true; f.removeAttribute("src");
    $("btnFrame").hidden = true;
  }

  async function fetchStaticView(view) {
    const p = new URLSearchParams({
      size: `${view.width}x${view.height}`, heading: view.heading.toFixed(2), pitch: view.pitch.toFixed(2), fov: view.fov.toFixed(2),
      return_error_code: "true", source: "outdoor",
    });
    if (view.pano_id) p.set("pano", view.pano_id); else p.set("location", `${view.lat},${view.lng}`);
    p.set("key", KEY);
    let r;
    try { r = await fetch(`${STATIC_URL}?${p}`, { cache: "no-store", credentials: "omit" }); }
    catch { throw new Error("No se pudo conectar con Street View Static API."); }   // sin la URL: lleva la clave
    if (!r.ok || !(r.headers.get("content-type") || "").startsWith("image")) {
      const hint = r.status === 403 ? " Revisa que la clave tenga habilitada Street View Static API y que sus restricciones permitan este sitio." : "";
      throw new Error(`Street View Static API respondió HTTP ${r.status}.${hint}`);
    }
    return r.blob();
  }

  async function detectView() {
    if (!panorama || !panorama.getVisible() || !panorama.getPano()) { toast("Primero abre Street View: haz clic en una calle del mapa."); return; }
    const view = currentView(), box = $("pano").getBoundingClientRect(), id = ++inFlight;
    try {
      await ensureDetector();
      if ($("useSam").checked) await ensureSam();
      busy(true, "Pidiendo la vista a Street View…");
      const blob = await fetchStaticView(view);
      if (id !== inFlight || !sameView(currentView(), view)) return;   // el usuario se movió mientras tanto
      clearSvFrame();
      const url = URL.createObjectURL(blob), img = $("svFrame");
      img.src = url; await img.decode();
      view.aid = ++aid;
      sv = { view, url, aspect: box.width / box.height };
      $("btnFrame").hidden = false; applyFrame();
      await analyze(img, "vista de Street View", view);
    } catch (e) { toast("Error: " + e.message, 9000); console.error(e); }
    if (id === inFlight) busy(false);
  }

  function applyFrame() {
    $("svFrame").hidden = !(sv && frameShown && mode === "sv");
    $("btnFrame").textContent = frameShown ? "Ver visor 360" : "Ver imagen analizada";
  }

  // ------------------------------------------------------------------ mapa de baches medidos
  function placeOnMap(res) {
    for (let i = found.length - 1; i >= 0; i--) if (found[i].aid === res.aid) { found.splice(i, 1); markers[i].setMap(null); markers.splice(i, 1); }
    res.dets.forEach((d, k) => {
      if (d.lat == null) return;
      const f = { aid: res.aid, n: k + 1, lat: d.lat, lon: d.lon, confidence: d.score, severity: d.severity, area_m2: d.area_m2,
                  diameter_m: d.diameter_m, distance_m: d.distance_m, view: res.view, at: new Date().toISOString() };
      const m = new google.maps.Marker({
        map, position: { lat: d.lat, lng: d.lon }, title: `Bache ${f.n}`,
        icon: { path: google.maps.SymbolPath.CIRCLE, scale: 7, fillColor: SEV[d.severity][0], fillOpacity: 1, strokeColor: "#fff", strokeWeight: 2 },
      });
      m.addListener("click", () => {
        info.setContent(`<b>Bache</b> · confianza ${Math.round(f.confidence * 100)} %<br>` +
          (f.diameter_m ? `diámetro ~${fmt(f.diameter_m)} m · área ${fmt(f.area_m2)} m²<br>` : "") +
          `severidad ${SEV[f.severity][1]} · a ${fmt(f.distance_m, 1)} m de la cámara`);
        info.open({ map, anchor: m });
      });
      found.push(f); markers.push(m);
    });
    $("nFound").textContent = found.length;
    $("btnGeojson").disabled = $("btnClear").disabled = !found.length;
  }

  function downloadGeojson() {
    const fc = { type: "FeatureCollection", features: found.map((f) => ({
      type: "Feature", geometry: { type: "Point", coordinates: [f.lon, f.lat] },
      properties: { confidence: +f.confidence.toFixed(4), severity_level: f.severity, area_m2: f.area_m2 && +f.area_m2.toFixed(3),
        diameter_m: f.diameter_m && +f.diameter_m.toFixed(2), distance_m: f.distance_m && +f.distance_m.toFixed(2),
        source: "streetview", pano_id: f.view.pano_id, heading: +f.view.heading.toFixed(2), pitch: +f.view.pitch.toFixed(2),
        fov: +f.view.fov.toFixed(2), model: samModel ? "yolo11m+sam21" : "yolo11m", detected_at: f.at },
    })) };
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([JSON.stringify(fc, null, 1)], { type: "application/geo+json" }));
    a.download = `baches_${new Date().toISOString().slice(0, 10)}.geojson`;
    a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  // ------------------------------------------------------------------ dibujo y lista
  function frame() {
    const st = $("stage"), sw = st.clientWidth, sh = st.clientHeight;
    if (mode === "sv") return { x: 0, y: 0, w: sw, h: sh };      // la vista pedida tiene la forma del visor
    const img = $("img"), iw = img.naturalWidth, ih = img.naturalHeight;
    const s = Math.min(sw / iw, sh / ih), w = iw * s, h = ih * s;
    return { x: (sw - w) / 2, y: (sh - h) / 2, w, h };
  }

  function draw() {
    const cv = $("overlay"), st = $("stage"), dpr = window.devicePixelRatio || 1;
    cv.width = st.clientWidth * dpr; cv.height = st.clientHeight * dpr;
    const ctx = cv.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, cv.width, cv.height);
    if (!last) return;
    if (mode === "photos" && (!last.view && $("img").hidden)) return;
    if (mode === "sv") {
      if (!sv || !last.view) return;
      // si el visor cambió de forma, los contornos ya no caen sobre la imagen: no se dibujan
      if (Math.abs((st.clientWidth / st.clientHeight) / sv.aspect - 1) > 0.01) {
        $("timing").textContent = "El visor cambió de tamaño: pulsa «Detectar» otra vez para volver a ver los contornos.";
        return;
      }
    }
    const f = frame(), sx = f.w / last.W, sy = f.h / last.H;
    last.dets.forEach((d, i) => {
      const col = mode === "sv" ? SEV[d.severity][0] : YELLOW;
      const [x1, y1, x2, y2] = d.box;
      if (d.poly) {
        ctx.beginPath();
        d.poly.forEach(([u, v], k) => (k ? ctx.lineTo(f.x + u * f.w, f.y + v * f.h) : ctx.moveTo(f.x + u * f.w, f.y + v * f.h)));
        ctx.closePath(); ctx.fillStyle = col + "55"; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = col; ctx.stroke();
        ctx.setLineDash([6, 4]);
      }
      ctx.lineWidth = 2; ctx.strokeStyle = col;
      ctx.strokeRect(f.x + x1 * sx, f.y + y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy); ctx.setLineDash([]);
      const label = `${i + 1} · ${Math.round(d.score * 100)}%` + (d.diameter_m ? ` · ~${fmt(d.diameter_m)} m` : "");
      ctx.font = "12px system-ui, sans-serif";
      const tw = ctx.measureText(label).width + 10, ty = Math.max(0, f.y + y1 * sy - 18);
      ctx.fillStyle = col; ctx.fillRect(f.x + x1 * sx, ty, tw, 18);
      ctx.fillStyle = "#111"; ctx.fillText(label, f.x + x1 * sx + 5, ty + 13);
    });
  }

  function polyArea(p) {
    let a = 0;
    for (let i = 0; i < p.length; i++) { const [x1, y1] = p[i], [x2, y2] = p[(i + 1) % p.length]; a += x1 * y2 - x2 * y1; }
    return Math.abs(a) / 2;
  }

  function renderList() {
    if (!last) { $("timing").textContent = ""; return; }
    const m = last.ms, s = last.samMs;
    const total = m.pre + m.infer + m.post + (s ? s.pre + s.encoder + s.decoder + s.post : 0);
    $("timing").textContent = `${last.name} · ${last.dets.length} bache(s) · ${fmt(total, 0)} ms en tu GPU ` +
      `(detector ${fmt(m.pre + m.infer + m.post, 0)}` + (s ? ` + SAM ${fmt(s.pre + s.encoder + s.decoder + s.post, 0)}` : "") + " ms)";
    $("detList").innerHTML = last.dets.length ? last.dets.map((d, i) => {
      const shape = d.poly ? "contorno de SAM 2.1" : "solo caja";
      let detail;
      if (last.view) {
        detail = d.diameter_m
          ? `diámetro ~${fmt(d.diameter_m)} m · área ${fmt(d.area_m2)} m² · a ${fmt(d.distance_m, 1)} m · severidad ${SEV[d.severity][1]}`
          : "no se pudo medir (por encima del horizonte o a más de 30 m)";
      } else {
        const area = d.poly ? polyArea(d.poly) : ((d.box[2] - d.box[0]) * (d.box[3] - d.box[1])) / (last.W * last.H);
        detail = `ocupa el ${fmt(100 * area, 1)} % de la imagen`;
      }
      const col = last.view ? SEV[d.severity][0] : YELLOW;
      return `<li><i class="dot" style="background:${col}"></i><span><b>Bache ${i + 1}</b> · confianza ${Math.round(d.score * 100)} %<br>` +
        `<span class="muted">${shape} · ${esc(detail)}</span></span></li>`;
    }).join("") : '<li class="muted">No se detectaron baches con este umbral.</li>';
  }

  function addHistory(file, res) {
    const h = $("history");
    const b = document.createElement("button");
    b.type = "button"; b.className = "thumb"; b.title = `${file.name}: ${res.dets.length} bache(s)`;
    const im = document.createElement("img"); im.src = URL.createObjectURL(file); im.alt = file.name;
    const n = document.createElement("span"); n.textContent = res.dets.length;
    b.append(im, n);
    b.addEventListener("click", async () => {
      if (mode !== "photos") setMode("photos");
      try { busy(true, "Analizando…"); const img = await loadImage(file); current = { file, name: file.name }; await analyze(img, file.name, null); }
      catch (e) { toast("Error: " + e.message); }
      busy(false);
    });
    h.prepend(b);
    while (h.children.length > 12) h.lastChild.remove();
  }

  // ------------------------------------------------------------------ modos
  function setMode(m) {
    mode = m;
    const svMode = m === "sv";
    $("modePhotos").classList.toggle("on", !svMode); $("modeSv").classList.toggle("on", svMode);
    $("modePhotos").setAttribute("aria-selected", String(!svMode)); $("modeSv").setAttribute("aria-selected", String(svMode));
    document.querySelectorAll(".svOnly").forEach((e) => { e.hidden = !svMode || !KEY; });
    document.querySelectorAll(".photosOnly").forEach((e) => { e.hidden = svMode; });
    $("img").hidden = svMode || !$("img").getAttribute("src");
    $("intro").hidden = svMode || !!$("img").getAttribute("src");
    $("keyPanel").hidden = !svMode || !!KEY;
    $("pano").hidden = !svMode || !KEY;
    $("btnFrame").hidden = !svMode || !sv;
    applyFrame();
    last = null; renderList();
    $("detList").innerHTML = svMode
      ? '<li class="muted">Abre Street View en el mapa, gira la vista hacia la calzada y pulsa «Detectar baches en esta vista».</li>'
      : '<li class="muted">Sube una o varias imágenes, o pulsa «Ver ejemplo».</li>';
    if (svMode && sv && panorama && sameView(currentView(), sv.view)) { scheduleRerun(); }
    if (!svMode && current) scheduleRerun();
    if (svMode && KEY) { $("keyInput").value = ""; if (panorama) google.maps.event.trigger(panorama, "resize"); }
    draw();
    if (svMode && !KEY) setTimeout(() => $("keyInput").focus(), 0);
  }

  $("keyPanel").addEventListener("submit", async (e) => {
    e.preventDefault();
    const k = $("keyInput").value.trim();
    $("keyInput").value = "";                                    // no se deja la clave en el campo
    const err = $("keyError");
    if (!KEY_RE.test(k)) { err.textContent = "Eso no tiene el formato de una clave de Google (empieza con AIza y tiene 39 caracteres)."; err.hidden = false; return; }
    err.hidden = true; KEY = k;
    $("chipKey").hidden = false; $("chipKey").className = "chip ok";
    try { busy(true, "Cargando Google Maps…"); await loadGoogleMaps(KEY); initStreetView(); }
    catch (ex) { toast(ex.message); KEY = null; $("chipKey").hidden = true; }
    busy(false);
    setMode("sv");
  });

  // ------------------------------------------------------------------ interfaz
  function busy(on, text) { $("busy").hidden = !on; if (text) $("busyText").textContent = text; }
  function toast(msg, ms = 6000) { const t = $("toast"); t.textContent = msg; t.hidden = false; clearTimeout(toast.t); toast.t = setTimeout(() => { t.hidden = true; }, ms); }

  $("modePhotos").addEventListener("click", () => setMode("photos"));
  $("modeSv").addEventListener("click", () => { if (gpu) setMode("sv"); });
  $("btnDetect").addEventListener("click", detectView);
  $("btnFrame").addEventListener("click", () => { frameShown = !frameShown; applyFrame(); });
  $("btnGeojson").addEventListener("click", downloadGeojson);
  $("btnClear").addEventListener("click", () => {
    markers.forEach((m) => m.setMap(null)); markers.length = 0; found.length = 0;
    $("nFound").textContent = "0"; $("btnGeojson").disabled = $("btnClear").disabled = true;
  });
  $("search").addEventListener("submit", async (e) => {
    e.preventDefault();
    const q = $("searchInput").value.trim();
    if (!q || !map) return;
    try {   // buscador de OpenStreetMap (Nominatim), solo cuando el usuario busca: no usa otra API de Google
      const r = await fetch(`https://nominatim.openstreetmap.org/search?format=json&limit=1&q=${encodeURIComponent(q)}`, { headers: { "Accept-Language": "es" } });
      const res = await r.json();
      if (!res.length) { toast("No se encontró la dirección."); return; }
      const loc = { lat: Number(res[0].lat), lng: Number(res[0].lon) };
      map.panTo(loc); map.setZoom(18); openStreetView(loc);
    } catch { toast("No se pudo consultar el buscador de OpenStreetMap."); }
  });

  $("fileInput").addEventListener("change", async (e) => { await analyzeFiles([...e.target.files]); e.target.value = ""; });
  $("btnSample").addEventListener("click", async () => {
    const blob = await (await fetch("sample.jpg")).blob();
    analyzeFiles([new File([blob], "ejemplo.jpg", { type: "image/jpeg" })]);
  });
  const st = $("stage");
  ["dragenter", "dragover"].forEach((ev) => st.addEventListener(ev, (e) => { e.preventDefault(); if (mode === "photos") $("dropHint").hidden = false; }));
  ["dragleave", "drop"].forEach((ev) => st.addEventListener(ev, (e) => { e.preventDefault(); if (ev === "dragleave" && st.contains(e.relatedTarget)) return; $("dropHint").hidden = true; }));
  st.addEventListener("drop", (e) => { if (mode === "photos") analyzeFiles([...e.dataTransfer.files].filter((f) => f.type.startsWith("image/"))); });

  // cambiar umbral, NMS o SAM vuelve a analizar la imagen actual (en Street View, la misma vista ya descargada)
  function scheduleRerun() {
    clearTimeout(rerun);
    rerun = setTimeout(async () => {
      try {
        if (mode === "photos" && current && !$("img").hidden) { busy(true, "Analizando…"); await analyze($("img"), current.name, null); }
        else if (mode === "sv" && sv) { busy(true, "Analizando…"); await analyze($("svFrame"), "vista de Street View", sv.view); }
      } catch (e) { toast("Error: " + e.message); }
      busy(false);
    }, 250);
  }
  $("conf").addEventListener("input", (e) => { $("confOut").textContent = fmt(e.target.value); scheduleRerun(); });
  $("nms").addEventListener("input", (e) => { $("nmsOut").textContent = fmt(e.target.value); scheduleRerun(); });
  $("useSam").addEventListener("change", scheduleRerun);
  new ResizeObserver(draw).observe(st);

  (async function init() {
    gpu = await WebDet.adapterInfo();
    const c = $("chipGpu");
    if (!gpu) {
      c.textContent = "Sin WebGPU"; c.className = "chip warn";
      $("noGpu").hidden = false; $("intro").hidden = true;
      $("uploadLabel").classList.add("disabled"); $("fileInput").disabled = true; $("btnSample").disabled = true; $("modeSv").disabled = true;
      return;
    }
    c.textContent = `WebGPU: ${gpu.vendor || "GPU"} ${gpu.architecture || ""}`.trim() + (gpu.f16 ? " · FP16" : "");
    c.className = "chip ok";
    const q = new URLSearchParams(location.search);
    if (q.has("demo")) $("btnSample").click();
  })();

  // solo para pruebas automáticas (no toca la clave ni Google)
  window.__bachescan = { analyze, setMode, state: () => ({ mode, last, found: found.length }) };
})();
