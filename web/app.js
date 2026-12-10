/* BacheScan — interactive pothole segmentation over Google Maps / Street View, or a local OpenStreetMap mode. */
(function () {
  const CFG = window.APP_CONFIG || { mapsKey: "", apiPrefix: "/api/v1" };
  const API = CFG.apiPrefix;
  const LIMA = { lat: -12.0560, lng: -77.0845 };
  const SEV_COLOR = { LOW: "#4caf50", MEDIUM: "#ff9800", CRITICAL: "#f44336", UNKNOWN: "#ffd600" };
  const SEV_LABEL = { LOW: "Baja", MEDIUM: "Media", CRITICAL: "Crítica", UNKNOWN: "Sin medir" };
  let LOCAL = !CFG.mapsKey;                         // no Google key: Leaflet + OpenStreetMap, image uploads only

  // ------------------------------------------------------------------ session API keys (memory only)
  // Keys typed in Settings live only in this closure: never in localStorage/sessionStorage/cookies, never sent to the
  // server except the Static API key, as a header on each Street View request. A reload or closing the tab drops them.
  const KEY_RE = /^AIza[0-9A-Za-z_-]{35}$/;
  const IDLE_MS = 30 * 60 * 1000;
  const SESSION = { mapsKey: "", staticKey: "" };
  let envStatic = false, mapsSource = null, idleTimer = null;   // mapsSource: "env" | "session" once Google Maps loads
  const mask = (k) => (k ? `${k.slice(0, 4)}…${k.slice(-3)}` : "");
  const ANALYSIS = { detail: 1, roadOnly: true, roadFilter: false };   // analysis options (Settings)
  const ENGINE = { mode: "server", model: null, sam: null, iou: 0.5 };   // inference engine (Settings): server | webgpu | webgpu_sam (browser)
  let REVIEW = null;      // { id, verdicts[], added[[x,y]...], drawing: null | [[x,y]...], source } for the shown result

  const $ = (id) => document.getElementById(id);
  const fmt = (x, d = 2) => (x == null ? "—" : Number(x).toFixed(d).replace(".", ","));
  const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  let map, panorama, svService, geocoder, leafletLayer, camMarker = null, camPos = null;
  let lastResult = null, lastView = null, debounce = null, inFlight = 0;
  let detectAspect = null;   // width/height of the viewer when the shown Street View result was requested
  let MODELS = [];
  const markers = [];

  // ------------------------------------------------------------------ status, hardware and models
  function loadStatus() {
    return fetch(`${API}/streetview/status`).then((r) => r.json()).then((s) => {
      const hw = s.hardware || {};
      const g = $("chipGpu");
      g.textContent = hw.cuda ? `GPU: ${hw.gpu.replace("NVIDIA GeForce ", "")}${hw.half ? " · FP16" : ""}` : "CPU (sin GPU)";
      g.className = "chip " + (hw.cuda ? "ok" : "warn");
      g.title = hw.cuda ? `${hw.gpu} · ${hw.vram_gb} GB · CUDA ${hw.cuda_version} · PyTorch ${hw.torch}` : "Inferencia en CPU";
      envStatic = !!s.static_api_configured;
      updateKeyChip();
      MODELS = s.models || [];
      const sel = $("modelSel");
      sel.innerHTML = MODELS.map((m) => `<option value="${m.id}">${esc(m.label)} · ${fmt(m.params_M, 1)} M</option>`).join("");
      sel.value = s.default_model;
      onModelChange();
    }).catch(() => { $("chipGpu").textContent = "Servidor sin respuesta"; $("chipGpu").className = "chip warn"; });
  }

  function currentModel() { return MODELS.find((m) => m.id === $("modelSel").value); }

  function onModelChange() {
    const m = currentModel();
    if (!m) return;
    $("conf").value = m.conf; $("confOut").textContent = fmt(m.conf);
    const c = $("chipModel");
    c.textContent = `Modelo: ${m.label}`; c.className = "chip ok";
    c.title = `${m.note} · mAP@0,5:0,95 de máscara ${fmt(m.map50_95, 3)} (comparación del paper) · umbral por defecto ${fmt(m.conf)}` +
      (m.id === "ensemble" ? " (escala de acuerdo: 0,5 = ambos modelos en su umbral)" : "");
  }
  $("modelSel").addEventListener("change", async () => {
    onModelChange();
    busy(true, `Cargando ${currentModel().label} en la GPU…`);
    try { await fetch(`${API}/models/${$("modelSel").value}/load`, { method: "POST" }); } catch { /* the first detection loads it */ }
    busy(false);
    if (lastView) detect();
  });
  $("conf").addEventListener("input", (e) => { $("confOut").textContent = fmt(e.target.value); });
  loadStatus();

  // ------------------------------------------------------------------ maps bootstrap
  if (LOCAL) initLocalMap();
  else loadGoogleMaps(CFG.mapsKey, "env");

  function loadGoogleMaps(key, source) {
    if (mapsSource) return;                       // the Maps JS API can be loaded only once per page
    mapsSource = source;
    window.__initMap = initGoogleMap;
    window.gm_authFailure = () => toast("Google rechazó la clave de Maps JavaScript API (revisa la clave y sus restricciones).");
    const s = document.createElement("script");
    s.src = `https://maps.googleapis.com/maps/api/js?key=${encodeURIComponent(key)}&callback=__initMap&v=weekly&language=es`;
    s.async = true;
    s.onerror = () => toast("No se pudo cargar Google Maps; revisa la clave.");
    document.head.appendChild(s);
  }

  // local (OpenStreetMap) -> Google Maps + Street View when a Maps key is entered in Settings
  function switchToGoogle(key) {
    if (map && map.remove) map.remove();
    map = null; leafletLayer = null; camMarker = null; camPos = null; markers.length = 0;
    $("map").innerHTML = "";
    LOCAL = false;
    $("subtitle").textContent = "Segmentación de baches sobre Google Maps y Street View";
    $("localMode").hidden = true; $("mapHint").hidden = true; $("demoView").hidden = true;
    $("btnDetect").hidden = false; $("autoLabel").hidden = false;
    $("uploadLabel").classList.remove("primary");
    $("poseLoc").textContent = "sin ubicación: haz clic en el mapa";
    $("detList").innerHTML = '<li class="muted">Entra a Street View (arrastra el muñeco o haz clic en una calle) y pulsa «Detectar».</li>';
    loadGoogleMaps(key, "session");
  }

  function updateKeyChip() {
    const k = $("chipKey");
    if (SESSION.staticKey) { k.textContent = "Street View API: clave de sesión"; k.className = "chip ok"; }
    else if (envStatic) { k.textContent = "Street View API: OK"; k.className = "chip ok"; }
    else { k.textContent = "Modo local (sin clave)"; k.className = "chip warn"; }
  }

  function initLocalMap() {
    $("subtitle").textContent = "Segmentación de baches con modelos locales en GPU";
    $("localMode").hidden = false; $("mapHint").hidden = false;
    $("btnDetect").hidden = true; $("autoLabel").hidden = true;
    $("uploadLabel").classList.add("primary");
    $("detList").innerHTML = '<li class="muted">Sube una o varias imágenes, o pulsa «Ver ejemplo».</li>';
    if (!window.L) {
      $("map").innerHTML = '<div class="mapPlaceholder">No se pudo cargar el mapa (Leaflet). Revisa la conexión a internet; la detección sigue funcionando.</div>';
      return;
    }
    map = L.map("map", { zoomControl: true }).setView([LIMA.lat, LIMA.lng], 16);
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 19, attribution: '&copy; colaboradores de <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
    }).addTo(map);
    leafletLayer = L.layerGroup().addTo(map);
    map.on("click", (e) => setCamera(e.latlng.lat, e.latlng.lng));
    loadSavedDetections();
  }

  function setCamera(lat, lng) {
    camPos = { lat, lng };
    $("poseLoc").textContent = `cámara en ${fmt(lat, 6)}, ${fmt(lng, 6)}`;
    $("poseOn").checked = true; $("pose").open = true; $("mapHint").hidden = true;
    const icon = L.divIcon({ className: "camIcon", html: `<div style="transform:rotate(${Number($("poseHeading").value) || 0}deg)">▲</div>`, iconSize: [22, 22] });
    if (camMarker) camMarker.setLatLng([lat, lng]).setIcon(icon);
    else camMarker = L.marker([lat, lng], { icon, draggable: true, title: "Posición de la cámara" }).addTo(map)
      .on("dragend", (e) => { const p = e.target.getLatLng(); setCamera(p.lat, p.lng); });
  }
  $("poseHeading").addEventListener("input", () => { if (camPos && LOCAL) setCamera(camPos.lat, camPos.lng); });

  function initGoogleMap() {
    map = new google.maps.Map($("map"), { center: LIMA, zoom: 16, streetViewControl: true, mapTypeControl: false, fullscreenControl: false });
    panorama = new google.maps.StreetViewPanorama($("pano"), {
      position: LIMA, pov: { heading: 0, pitch: -20 }, zoom: 1,
      addressControl: true, linksControl: true, panControl: true, motionTracking: false, fullscreenControl: false,
    });
    map.setStreetView(panorama);
    svService = new google.maps.StreetViewService();
    geocoder = new google.maps.Geocoder();

    map.addListener("click", (e) => openStreetView(e.latLng));
    ["pov_changed", "position_changed", "zoom_changed"].forEach((ev) => panorama.addListener(ev, onViewChanged));
    new ResizeObserver(() => {
      resizeCanvas();
      // Street View keeps the horizontal FOV when the viewer changes shape, so outlines computed for the old shape
      // would no longer sit on the potholes: drop the result (as when the view is turned) instead of drawing it wrong.
      const b = $("pano").getBoundingClientRect();
      if (lastResult && lastView && detectAspect && b.height > 0 && Math.abs((b.width / b.height) / detectAspect - 1) > 0.01) {
        lastResult = null; lastView = null; detectAspect = null; endReview(); showFrame(null);
        $("timing").textContent = "";
        $("detList").innerHTML = '<li class="muted">El visor cambió de tamaño y el resultado anterior ya no coincide con la vista: pulsa «Detectar baches en esta vista» otra vez.</li>';
      }
      redraw();
    }).observe($("pano"));
    resizeCanvas();
    loadSavedDetections();
  }

  function openStreetView(latLng) {
    svService.getPanorama({ location: latLng, radius: 50, source: google.maps.StreetViewSource.OUTDOOR }, (data, status) => {
      if (status !== "OK") { toast("No hay Street View a menos de 50 m de ese punto."); return; }
      panorama.setPano(data.location.pano);
      panorama.setPov({ heading: panorama.getPov().heading, pitch: -20 });
      panorama.setVisible(true);
    });
  }

  $("search").addEventListener("submit", async (e) => {
    e.preventDefault();
    const q = $("searchInput").value.trim();
    if (!q || !map) return;
    if (!LOCAL) {
      if (!geocoder) return;
      geocoder.geocode({ address: q }, (res, status) => {
        if (status !== "OK" || !res.length) { toast("No se encontró la dirección."); return; }
        const loc = res[0].geometry.location;
        map.panTo(loc); map.setZoom(18);
        openStreetView(loc);
      });
      return;
    }
    try {   // local mode: OpenStreetMap geocoder (only when the user searches)
      const r = await fetch(`https://nominatim.openstreetmap.org/search?format=json&limit=1&q=${encodeURIComponent(q)}`, { headers: { "Accept-Language": "es" } });
      const res = await r.json();
      if (!res.length) { toast("No se encontró la dirección."); return; }
      map.setView([Number(res[0].lat), Number(res[0].lon)], 18);
    } catch { toast("No se pudo consultar el buscador de OpenStreetMap."); }
  });

  // ------------------------------------------------------------------ Street View: view -> request
  function currentView() {
    const pov = panorama.getPov();
    const pos = panorama.getPosition();
    const box = $("pano").getBoundingClientRect();
    const scale = 640 / Math.max(box.width, box.height);
    const width = Math.max(64, Math.round(box.width * scale));
    const height = Math.max(64, Math.round(box.height * scale));
    // Street View JS: horizontal FOV halves with every zoom level (zoom 1 ≈ 90°)
    const fov = Math.min(120, Math.max(10, 180 / Math.pow(2, panorama.getZoom())));
    return { lat: pos.lat(), lng: pos.lng(), pano_id: panorama.getPano(), heading: ((pov.heading % 360) + 360) % 360,
      pitch: pov.pitch, fov, width, height };
  }

  function sameView(a, b) {
    return a && b && a.pano_id === b.pano_id && Math.abs(a.heading - b.heading) < 0.5 &&
      Math.abs(a.pitch - b.pitch) < 0.5 && Math.abs(a.fov - b.fov) < 0.5;
  }

  function onViewChanged() {
    if (lastView && !sameView(currentView(), lastView)) { lastResult = null; endReview(); showFrame(null); redraw(); }
    if ($("autoDetect").checked) {
      clearTimeout(debounce);
      debounce = setTimeout(detect, 900);
    }
  }

  $("btnDetect").addEventListener("click", detect);
  $("autoDetect").addEventListener("change", (e) => { if (e.target.checked) detect(); });

  async function detect() {
    if (LOCAL) return;
    if (!panorama || !panorama.getVisible() || !panorama.getPano()) { toast("Primero entra a Street View."); return; }
    if (ENGINE.mode !== "server" && !detect.warned) { toast("En Street View el análisis lo hace el servidor; el modo navegador se aplica a las imágenes subidas."); detect.warned = true; }
    const view = currentView();
    const box = $("pano").getBoundingClientRect();
    const id = ++inFlight;
    busy(true, "Analizando vista…"); $("demoView").hidden = true;
    try {
      const headers = { "Content-Type": "application/json" };
      if (SESSION.staticKey) headers["X-StreetView-Key"] = SESSION.staticKey;
      const r = await fetch(`${API}/streetview/segment`, {
        method: "POST", headers, cache: "no-store",
        body: JSON.stringify({ ...view, conf: Number($("conf").value), model: $("modelSel").value, save: true, return_image: false, return_frame: true,
          detail: ANALYSIS.detail, road_only: ANALYSIS.roadOnly, road_filter: ANALYSIS.roadFilter }),
      });
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || r.statusText);
      if (id !== inFlight) return;               // a newer request superseded this one
      if (!sameView(currentView(), view)) return; // the user moved while we were waiting
      lastView = view; lastResult = data; detectAspect = box.width / box.height; startReview(data, "streetview");
      showFrame(data.frame_image || null);
      redraw(); renderList(data); addMarkers(data.detections);
    } catch (err) {
      toast("Error: " + err.message);
    } finally {
      if (id === inFlight) busy(false);
    }
  }

  // ------------------------------------------------------------------ analysed frame vs. 360 viewer
  // The outlines come from the Static API image. The interactive 360 viewer renders the same panorama with its own
  // zoom -> field-of-view mapping, which Google does not document, so over the live viewer the outline can drift a few
  // pixels away from the pothole (more towards the edges). Over the analysed frame the alignment is exact.
  let frameShown = true;                       // the user's choice persists between detections
  function showFrame(src) {
    const img = $("svFrame"), btn = $("btnFrame");
    if (!src) { img.hidden = true; img.removeAttribute("src"); btn.hidden = true; return; }
    img.src = src; btn.hidden = false; applyFrame();
  }
  function applyFrame() {
    const has = !!$("svFrame").getAttribute("src");
    $("svFrame").hidden = !(has && frameShown);
    $("btnFrame").textContent = frameShown ? "Ver visor 360" : "Ver imagen analizada";
  }
  $("btnFrame").addEventListener("click", () => { frameShown = !frameShown; applyFrame(); redraw(); });

  // ------------------------------------------------------------------ drawing over the panorama
  function resizeCanvas() {
    const c = $("overlay"), box = $("pano").getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    c.width = Math.round(box.width * dpr); c.height = Math.round(box.height * dpr);
  }

  // Area of the canvas that shows the analysed image: the whole viewer for Street View, the fitted <img> for uploads
  function frame() {
    const c = $("overlay"), dpr = window.devicePixelRatio || 1;
    const img = $("demoImg");
    if (!$("demoView").hidden && img.naturalWidth) {
      const cr = c.getBoundingClientRect(), ir = img.getBoundingClientRect();
      return { x: (ir.left - cr.left) * dpr, y: (ir.top - cr.top) * dpr, w: ir.width * dpr, h: ir.height * dpr };
    }
    return { x: 0, y: 0, w: c.width, h: c.height };
  }

  function tracePoly(ctx, f, pts) {
    ctx.beginPath();
    pts.forEach(([x, y], i) => (i ? ctx.lineTo(f.x + x * f.w, f.y + y * f.h) : ctx.moveTo(f.x + x * f.w, f.y + y * f.h)));
  }

  function tag(ctx, text, x, y, col, dpr) {
    ctx.font = `${12 * dpr}px system-ui, sans-serif`;
    const tw = ctx.measureText(text).width + 10 * dpr, th = 18 * dpr, ty = Math.max(0, y - th);
    ctx.fillStyle = col; ctx.fillRect(x, ty, tw, th);
    ctx.fillStyle = "#fff"; ctx.fillText(text, x + 5 * dpr, ty + 13 * dpr);
  }

  function redraw() {
    const c = $("overlay"), ctx = c.getContext("2d");
    ctx.clearRect(0, 0, c.width, c.height);
    if (!lastResult) return;
    const f = frame(), dpr = window.devicePixelRatio || 1;
    lastResult.detections.forEach((d, i) => {
      const v = REVIEW && REVIEW.verdicts[i];
      const col = v === "correct" ? "#2e7d32" : v === "wrong" ? "#6b7785" : (SEV_COLOR[d.severity] || SEV_COLOR.UNKNOWN);
      tracePoly(ctx, f, d.polygon_norm); ctx.closePath();
      ctx.fillStyle = col + (v === "wrong" ? "22" : "55"); ctx.fill();
      ctx.lineWidth = 2 * dpr; ctx.strokeStyle = col;
      if (v === "wrong") ctx.setLineDash([5 * dpr, 4 * dpr]);
      ctx.stroke(); ctx.setLineDash([]);
      const [x1, y1, x2, y2] = d.bbox_norm;
      if (v !== "wrong") { ctx.setLineDash([6 * dpr, 4 * dpr]); ctx.strokeRect(f.x + x1 * f.w, f.y + y1 * f.h, (x2 - x1) * f.w, (y2 - y1) * f.h); ctx.setLineDash([]); }
      const mark = v === "correct" ? "✓ " : v === "wrong" ? "✗ " : "";
      tag(ctx, `${mark}${i + 1} · ${Math.round(d.confidence * 100)}%` + (d.diameter_m ? ` · ⌀${fmt(d.diameter_m)} m` : ""),
        f.x + x1 * f.w, f.y + y1 * f.h, col, dpr);
    });
    if (!REVIEW) return;
    const BLUE = "#1f6feb";
    REVIEW.added.forEach((p, k) => {
      tracePoly(ctx, f, p); ctx.closePath(); ctx.fillStyle = BLUE + "44"; ctx.fill();
      ctx.lineWidth = 2 * dpr; ctx.strokeStyle = BLUE; ctx.stroke();
      const top = p.reduce((a, b) => (b[1] < a[1] ? b : a));
      tag(ctx, `+ añadido ${k + 1}`, f.x + top[0] * f.w, f.y + top[1] * f.h, BLUE, dpr);
    });
    if (REVIEW.drawing && REVIEW.drawing.length) {
      tracePoly(ctx, f, REVIEW.drawing); ctx.lineWidth = 2 * dpr; ctx.strokeStyle = BLUE; ctx.setLineDash([4 * dpr, 3 * dpr]); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = BLUE;
      REVIEW.drawing.forEach(([x, y]) => { ctx.beginPath(); ctx.arc(f.x + x * f.w, f.y + y * f.h, 3.5 * dpr, 0, 2 * Math.PI); ctx.fill(); });
    }
  }
  window.addEventListener("resize", () => { resizeCanvas(); redraw(); });

  function renderList(data, title) {
    const ul = $("detList");
    $("timing").textContent = `${data.detections.length} bache(s) · ${data.model_label} en ${data.device === "webgpu" ? "el navegador" : data.device.startsWith("cuda") ? "GPU" : "CPU"}` +
      (data.detail > 1 ? ` · ${data.views_analysed} ${data.fetch_ms != null ? "vistas" : "recortes"} analizados` : "") +
      ` · inferencia ${fmt(data.inference_ms, 0)} ms` + (data.ms ? ` (prep. ${fmt(data.ms.pre, 0)} + red ${fmt(data.ms.infer, 0)} + NMS ${fmt(data.ms.post, 0)}` +
        (data.ms.sam ? ` + SAM ${fmt(data.ms.sam.pre + data.ms.sam.encoder + data.ms.sam.decoder + data.ms.sam.post, 0)}` : "") + ")" : "") +
      (data.fetch_ms != null ? ` · descarga ${fmt(data.fetch_ms, 0)} ms` : "");
    if (data.road_filtered) $("timing").textContent += ` · ${data.road_filtered} descartada(s) por el filtro de calzada`;
    const head = title ? `<li class="muted">${esc(title)}</li>` : "";
    const added = REVIEW ? REVIEW.added.map((p, k) => `<li class="det"><i class="dot" style="background:#1f6feb"></i>
        <span><strong>Bache añadido ${k + 1}</strong> · marcado a mano (${p.length} puntos)</span>
        <span class="verdict"><button type="button" data-del="${k}" title="Quitar">Quitar</button></span></li>`).join("") : "";
    if (!data.detections.length) { ul.innerHTML = head + '<li class="muted">No se detectaron baches con este umbral.</li>' + added; return; }
    ul.innerHTML = head + data.detections.map((d, i) => {
      const v = REVIEW && REVIEW.verdicts[i];
      const btns = REVIEW ? `<span class="verdict"><button type="button" class="ok${v === "correct" ? " on" : ""}" data-v="correct" data-i="${i}" title="Es un bache">✓</button>
        <button type="button" class="no${v === "wrong" ? " on" : ""}" data-v="wrong" data-i="${i}" title="No es un bache">✗</button></span>` : "";
      return `
      <li class="det${REVIEW ? " det4" : ""}${v === "wrong" ? " wrong" : ""}"><i class="dot" style="background:${SEV_COLOR[d.severity]}"></i>
        <span><strong>Bache ${i + 1}</strong> · confianza ${Math.round(d.confidence * 100)}% · severidad ${SEV_LABEL[d.severity] || d.severity}<br>
        <span class="muted">${d.diameter_m != null ? `⌀ ${fmt(d.diameter_m)} m · área ${fmt(d.area_m2)} m² · a ${fmt(d.distance_m, 1)} m de la cámara` +
            (d.diameter_m > 3 ? ' · <b class="warnTxt">tamaño poco creíble: revisa cabeceo, campo de visión y altura</b>' : "")
          : data.device === "webgpu" ? (d.outline ? "contorno de SAM 2.1 en el navegador; el tamaño solo lo mide el servidor"
                                                  : "solo caja: este modo no dibuja el contorno ni mide el tamaño")
          : "tamaño no estimado (activa «Medir y georreferenciar» para calcularlo)"}</span></span>
        <span class="muted">${d.lat != null ? fmt(d.lat, 6) + ", " + fmt(d.lon, 6) : ""}</span>${btns}</li>`;
    }).join("") + added;
  }

  // ------------------------------------------------------------------ markers (Google Maps or Leaflet)
  function popupHtml(p) {
    return `<b>Bache</b><br>Confianza: ${Math.round(p.confidence * 100)}%<br>Severidad: ${SEV_LABEL[p.severity_level] || "—"}` +
      `<br>Diámetro: ${fmt(p.diameter_m)} m<br>Área: ${fmt(p.area_m2)} m²` + (p.model ? `<br><span style="color:#777">${esc(p.model)}</span>` : "");
  }

  function addMarker(lat, lon, props) {
    if (!map) return;
    const color = SEV_COLOR[props.severity_level] || SEV_COLOR.UNKNOWN;
    if (LOCAL) {
      if (!leafletLayer) return;
      markers.push(L.circleMarker([lat, lon], { radius: 7, color: "#fff", weight: 1.5, fillColor: color, fillOpacity: .9 })
        .bindPopup(popupHtml(props)).addTo(leafletLayer));
      return;
    }
    const mk = new google.maps.Marker({
      map, position: { lat, lng: lon }, title: `Bache (${SEV_LABEL[props.severity_level] || ""})`,
      icon: { path: google.maps.SymbolPath.CIRCLE, scale: 7, fillColor: color, fillOpacity: .9, strokeColor: "#fff", strokeWeight: 1.5 },
    });
    const info = new google.maps.InfoWindow({ content: popupHtml(props) });
    mk.addListener("click", () => info.open({ map, anchor: mk }));
    markers.push(mk);
  }

  function addMarkers(dets, model) {
    dets.filter((d) => d.lat != null).forEach((d) => addMarker(d.lat, d.lon,
      { confidence: d.confidence, severity_level: d.severity, diameter_m: d.diameter_m, area_m2: d.area_m2, model }));
  }

  function clearMarkers() {
    if (LOCAL) { if (leafletLayer) leafletLayer.clearLayers(); }
    else markers.forEach((m) => m.setMap(null));
    markers.length = 0;
  }

  function loadSavedDetections() {
    fetch(`${API}/streetview/detections`).then((r) => r.json()).then((fc) =>
      fc.features.forEach((f) => addMarker(f.geometry.coordinates[1], f.geometry.coordinates[0], f.properties))).catch(() => {});
  }

  $("btnClear").addEventListener("click", async () => {
    if (!confirm("¿Borrar todos los baches guardados en el mapa?")) return;
    await fetch(`${API}/streetview/detections`, { method: "DELETE" });
    clearMarkers(); toast("Se borraron los baches guardados.");
  });

  // ------------------------------------------------------------------ uploads (local mode and demo)
  $("fileInput").addEventListener("change", async (e) => {
    await segmentFiles([...e.target.files]);
    e.target.value = "";
  });

  $("btnSample").addEventListener("click", async () => {
    const blob = await (await fetch("sample.jpg")).blob();
    segmentFiles([new File([blob], "sample.jpg", { type: "image/jpeg" })]);
  });
  if (new URLSearchParams(location.search).has("demo")) $("btnSample").click();

  const wrap = $("svWrap");
  ["dragenter", "dragover"].forEach((ev) => wrap.addEventListener(ev, (e) => { e.preventDefault(); $("dropHint").hidden = false; }));
  ["dragleave", "drop"].forEach((ev) => wrap.addEventListener(ev, (e) => { e.preventDefault(); if (ev === "dragleave" && wrap.contains(e.relatedTarget)) return; $("dropHint").hidden = true; }));
  wrap.addEventListener("drop", (e) => segmentFiles([...e.dataTransfer.files].filter((f) => f.type.startsWith("image/"))));

  async function segmentFiles(files) {
    if (!files.length) return;
    if (ENGINE.mode !== "server") return segmentFilesWebGPU(files);
    const pose = $("poseOn").checked;
    if (pose && LOCAL && !camPos) toast("Sin ubicación de cámara: se medirá el tamaño, pero no se ubicará en el mapa. Haz clic en el mapa para fijarla.");
    let total = 0, saved = 0;
    for (let i = 0; i < files.length; i++) {
      const fd = new FormData();
      fd.append("file", files[i]); fd.append("conf", $("conf").value); fd.append("model", $("modelSel").value);
      fd.append("detail", ANALYSIS.detail); fd.append("road_only", ANALYSIS.roadOnly); fd.append("road_filter", ANALYSIS.roadFilter);
      if (pose) {
        fd.append("pitch", $("posePitch").value); fd.append("fov", $("poseFov").value);
        fd.append("heading", $("poseHeading").value); fd.append("cam_height_m", $("poseHeight").value);
        if (camPos) { fd.append("lat", camPos.lat); fd.append("lng", camPos.lng); fd.append("save", $("poseSave").checked); }
      }
      busy(true, files.length > 1 ? `Analizando ${i + 1} de ${files.length}…` : "Analizando imagen…");
      try {
        const r = await fetch(`${API}/segment/image`, { method: "POST", body: fd });
        const data = await r.json();
        if (!r.ok) throw new Error(typeof data.detail === "string" ? data.detail : r.statusText);
        $("localMode").hidden = true;
        const img = $("demoImg");
        if (img.dataset.url) URL.revokeObjectURL(img.dataset.url);
        img.dataset.url = URL.createObjectURL(files[i]);
        img.onload = () => { resizeCanvas(); redraw(); };
        img.src = img.dataset.url; $("demoView").hidden = false; showFrame(null);
        lastView = null; lastResult = data; startReview(data, "upload");
        renderList(data, files.length > 1 ? `${files[i].name} (${i + 1}/${files.length})` : files[i].name);
        total += data.detections.length;
        if (pose && camPos && $("poseSave").checked) { addMarkers(data.detections, data.model_label); saved += data.detections.filter((d) => d.lat != null).length; }
      } catch (err) { toast(`Error en ${files[i].name}: ${err.message}`); }
    }
    busy(false);
    if (files.length > 1) toast(`${files.length} imágenes analizadas · ${total} bache(s)` + (saved ? ` · ${saved} ubicado(s) en el mapa` : ""));
  }

  // ------------------------------------------------------------------ browser inference (WebGPU)
  function showUpload(file) {
    const img = $("demoImg");
    if (img.dataset.url) URL.revokeObjectURL(img.dataset.url);
    img.dataset.url = URL.createObjectURL(file);
    img.src = img.dataset.url;
    return img.decode().then(() => img);
  }

  async function segmentFilesWebGPU(files) {
    let total = 0;
    for (let i = 0; i < files.length; i++) {
      busy(true, files.length > 1 ? `Analizando ${i + 1} de ${files.length} en el navegador…` : "Analizando en el navegador (WebGPU)…");
      try {
        $("localMode").hidden = true;
        const img = await showUpload(files[i]);
        $("demoView").hidden = false; showFrame(null);
        const r = await WebDet.detect(ENGINE.model, img, { conf: Number($("conf").value), iou: ENGINE.iou });
        const W = r.width, H = r.height;
        let polys = null;
        if (ENGINE.mode === "webgpu_sam") {
          const s = await WebDet.segment(ENGINE.sam, img, r.dets.map((d) => d.box), W, H);
          polys = s.polygons; r.ms.sam = s.ms;
        }
        const samMs = r.ms.sam ? r.ms.sam.pre + r.ms.sam.encoder + r.ms.sam.decoder + r.ms.sam.post : 0;
        const data = {
          model: ENGINE.model.id, model_label: `${ENGINE.model.label}${polys ? " + SAM 2.1" : ""} · WebGPU`, device: "webgpu", detail: 1,
          inference_ms: r.ms.pre + r.ms.infer + r.ms.post + samMs, ms: r.ms, width: W, height: H,
          detections: r.dets.map((d, k) => {
            const [x1, y1, x2, y2] = d.box, b = [x1 / W, y1 / H, x2 / W, y2 / H], poly = polys && polys[k];
            return { confidence: d.score, bbox: d.box, bbox_norm: b, severity: "UNKNOWN", diameter_m: null, lat: null, outline: !!poly,
                     polygon_norm: poly || [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]] };
          }),
        };
        lastView = null; lastResult = data; endReview();
        resizeCanvas(); redraw();
        renderList(data, files.length > 1 ? `${files[i].name} (${i + 1}/${files.length})` : files[i].name);
        total += data.detections.length;
      } catch (err) { toast(`Error en ${files[i].name}: ${err.message}`); }
    }
    busy(false);
    if (files.length > 1) toast(`${files.length} imágenes analizadas en el navegador · ${total} bache(s)`);
  }

  async function setEngine(mode) {
    const sel = $("engineSel");
    if (mode === "webgpu" || mode === "webgpu_sam") {
      const gpu = await WebDet.adapterInfo();
      if (!gpu) { sel.value = "server"; settingsMsg("Este navegador no tiene WebGPU (prueba con Chrome o Edge recientes).", "err"); return; }
      let man;
      try { man = await (await fetch(`${API}/webgpu/manifest`)).json(); } catch { man = { models: [] }; }
      if (!man.models.length) { sel.value = "server"; settingsMsg("El servidor no tiene el detector en ONNX (models/web/).", "err"); return; }
      ENGINE.model = man.models[0];
      busy(true, `Descargando y preparando ${ENGINE.model.label} (${fmt(ENGINE.model.size_mb, 0)} MB) en WebGPU…`);
      try { await WebDet.load(ENGINE.model); }
      catch (err) { busy(false); sel.value = "server"; settingsMsg("No se pudo iniciar WebGPU: " + err.message, "err"); return; }
      ENGINE.sam = null;
      let fellBack = false;
      if (mode === "webgpu_sam") {
        const prec = gpu.f16 && man.sam && man.sam.fp16 ? "fp16" : "fp32", sam = man.sam && man.sam[prec];
        if (!sam) { fellBack = true; sel.value = "webgpu"; mode = "webgpu"; settingsMsg("El servidor no tiene SAM 2.1 en ONNX (models/web/sam_*.onnx); se usan solo cajas.", "err"); }
        else {
          busy(true, `Descargando y preparando SAM 2.1 (${fmt(sam.size_mb, 0)} MB, ${prec.toUpperCase()}) en WebGPU…`);
          try { await WebDet.loadSam(sam); ENGINE.sam = sam; }
          catch (err) { fellBack = true; sel.value = "webgpu"; mode = "webgpu"; settingsMsg("No se pudo iniciar SAM 2.1 en WebGPU: " + err.message + ". Se usan solo cajas.", "err"); }
        }
      }
      busy(false);
      ENGINE.mode = mode;
      if (!WebDet.__iouSet) { $("nmsIou").value = ENGINE.model.iou; ENGINE.iou = ENGINE.model.iou; $("nmsIouOut").textContent = fmt(ENGINE.iou); WebDet.__iouSet = true; }
      $("conf").value = ENGINE.model.conf; $("confOut").textContent = fmt(ENGINE.model.conf);
      $("modelSel").disabled = true;
      const c = $("chipGpu");
      c.textContent = `WebGPU: ${gpu.vendor || "GPU"} ${gpu.architecture}`.trim(); c.className = "chip ok";
      c.title = `Inferencia en el navegador · ONNX Runtime Web ${WebDet.ORT_VERSION} · modelo cargado en ${fmt(WebDet.loadMs(ENGINE.model.id) / 1000, 1)} s`;
      if (ENGINE.sam) c.title += ` · SAM 2.1 cargado en ${fmt(WebDet.loadMs(ENGINE.sam.id) / 1000, 1)} s`;
      const lab = ENGINE.model.label + (ENGINE.sam ? " + SAM 2.1" : "");
      $("chipModel").textContent = `Modelo: ${lab} (navegador)`;
      if (!fellBack) settingsMsg(`Modo navegador activo: ${lab} en WebGPU (${gpu.vendor} ${gpu.architecture}${gpu.f16 ? ", FP16 disponible" : ""}).`, "ok");
    } else {
      ENGINE.mode = "server"; $("modelSel").disabled = false;
      loadStatus();
      settingsMsg("Modo servidor activo.", "ok");
    }
  }
  $("engineSel").addEventListener("change", (e) => setEngine(e.target.value));
  $("nmsIou").addEventListener("input", (e) => { ENGINE.iou = Number(e.target.value); $("nmsIouOut").textContent = fmt(ENGINE.iou); });

  // ------------------------------------------------------------------ settings panel
  const dlg = $("settings");
  $("idleMin").textContent = String(IDLE_MS / 60000);
  function settingsMsg(text, kind) { const m = $("settingsMsg"); m.textContent = text; m.className = "settingsMsg " + (kind || ""); }
  function refreshKeyStates() {
    $("mapsKeyState").textContent = SESSION.mapsKey ? `En uso en esta sesión: ${mask(SESSION.mapsKey)}`
      : mapsSource === "env" ? "Se usa la clave del archivo .env" : "Sin clave: mapa de OpenStreetMap";
    $("staticKeyState").textContent = SESSION.staticKey ? `En uso en esta sesión: ${mask(SESSION.staticKey)}`
      : envStatic ? "Se usa la clave del archivo .env" : "Sin clave: solo análisis de imágenes subidas";
  }
  function clearInputs() {
    ["mapsKeyInput", "staticKeyInput"].forEach((id) => { $(id).value = ""; $(id).type = "password"; });
    document.querySelectorAll(".reveal").forEach((b) => { b.textContent = "Mostrar"; });
  }
  $("btnSettings").addEventListener("click", () => { clearInputs(); settingsMsg(""); refreshKeyStates(); dlg.showModal(); });
  $("btnCloseSettings").addEventListener("click", () => { clearInputs(); dlg.close(); });
  dlg.addEventListener("close", clearInputs);
  document.querySelectorAll(".reveal").forEach((b) => b.addEventListener("click", () => {
    const inp = $(b.dataset.target); const show = inp.type === "password";
    inp.type = show ? "text" : "password"; b.textContent = show ? "Ocultar" : "Mostrar";
  }));
  $("sameKey").addEventListener("change", (e) => { $("staticKeyInput").disabled = e.target.checked; });
  $("detailSel").addEventListener("change", (e) => {
    ANALYSIS.detail = Number(e.target.value);
    settingsMsg(ANALYSIS.detail === 1 ? "Análisis normal: una vista por detección." :
      `Análisis detallado: vista completa + ${ANALYSIS.detail} subvistas por detección${LOCAL ? "" : ` (hasta ${ANALYSIS.detail + 1} solicitudes a la Static API)`}. Se aplica en la próxima detección.`, "ok");
  });
  $("roadOnly").addEventListener("change", (e) => { ANALYSIS.roadOnly = e.target.checked; });
  $("roadFilter").addEventListener("change", (e) => {
    ANALYSIS.roadFilter = e.target.checked;
    settingsMsg(e.target.checked ? "Filtro de calzada activado (experimental). La primera vez descarga el modelo y tarda más." : "Filtro de calzada desactivado.", "ok");
  });

  // ------------------------------------------------------------------ review: active learning
  function startReview(data, source) {
    if (!data.analysis_id) { endReview(); return; }
    REVIEW = { id: data.analysis_id, verdicts: data.detections.map(() => null), added: [], drawing: null, source };
    $("reviewBar").hidden = false;
    setDrawing(false); updateReviewInfo();
  }
  function endReview() { REVIEW = null; setDrawing(false); $("reviewBar").hidden = true; }
  function updateReviewInfo() {
    if (!REVIEW) return;
    const pending = REVIEW.verdicts.filter((v) => !v).length;
    $("btnSaveReview").disabled = pending > 0 || !!REVIEW.drawing;
    $("reviewInfo").textContent = (pending ? `Faltan ${pending} detección(es) por revisar.` :
      REVIEW.drawing ? "Termina o cancela el contorno que estás dibujando." : "Lista para guardar.") +
      (REVIEW.source === "streetview" ? " De Street View solo se guardan las etiquetas y la vista, no la imagen de Google." : "");
  }
  function setDrawing(on) {
    if (REVIEW) REVIEW.drawing = on ? [] : null;
    $("overlay").classList.toggle("drawing", on);
    $("btnDraw").classList.toggle("active", on);
    $("btnDraw").textContent = on ? "Terminar contorno (doble clic · Esc cancela)" : "+ Marcar bache faltante";
  }
  function finishDrawing() {
    if (!REVIEW || !REVIEW.drawing) return;
    if (REVIEW.drawing.length >= 3) REVIEW.added.push(REVIEW.drawing.map(([x, y]) => [+x.toFixed(5), +y.toFixed(5)]));
    setDrawing(false); redraw(); renderList(lastResult); updateReviewInfo();
  }
  $("btnDraw").addEventListener("click", () => { if (!REVIEW) return; if (REVIEW.drawing) finishDrawing(); else { setDrawing(true); updateReviewInfo(); } });
  $("overlay").addEventListener("click", (e) => {
    if (!REVIEW || !REVIEW.drawing) return;
    const dpr = window.devicePixelRatio || 1, cr = $("overlay").getBoundingClientRect(), f = frame();
    const x = ((e.clientX - cr.left) * dpr - f.x) / f.w, y = ((e.clientY - cr.top) * dpr - f.y) / f.h;
    if (x < 0 || x > 1 || y < 0 || y > 1) return;                 // outside the analysed image
    REVIEW.drawing.push([x, y]); redraw();
  });
  $("overlay").addEventListener("dblclick", (e) => { e.preventDefault(); if (REVIEW && REVIEW.drawing) { REVIEW.drawing.pop(); finishDrawing(); } });
  window.addEventListener("keydown", (e) => {
    if (!REVIEW || !REVIEW.drawing) return;
    if (e.key === "Escape") { setDrawing(false); redraw(); updateReviewInfo(); }
    else if (e.key === "Enter") finishDrawing();
    else if (e.key === "Backspace") { e.preventDefault(); REVIEW.drawing.pop(); redraw(); }
  });
  $("detList").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b || !REVIEW) return;
    if (b.dataset.v) { const i = Number(b.dataset.i); REVIEW.verdicts[i] = REVIEW.verdicts[i] === b.dataset.v ? null : b.dataset.v; }
    else if (b.dataset.del != null) REVIEW.added.splice(Number(b.dataset.del), 1);
    else return;
    redraw(); renderList(lastResult); updateReviewInfo();
  });
  $("btnSaveReview").addEventListener("click", async () => {
    if (!REVIEW) return;
    try {
      const r = await fetch(`${API}/feedback`, { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ analysis_id: REVIEW.id, verdicts: REVIEW.verdicts, added: REVIEW.added, split: $("splitSel").value }) });
      const d = await r.json();
      if (!r.ok) throw new Error(typeof d.detail === "string" ? d.detail : r.statusText);
      const st = d.stats;
      $("reviewInfo").textContent = `Guardada en ${d.split === "test" ? "prueba" : "entrenamiento"}` +
        (d.hard_negative ? " como ejemplo sin baches" : ` con ${d.labels} bache(s)`) +
        `. Total: ${st.train.views} de entrenamiento y ${st.test.views} de prueba.`;
    } catch (err) { $("reviewInfo").textContent = "No se pudo guardar: " + err.message; }
  });

  function readInputs() {
    const maps = $("mapsKeyInput").value.trim();
    const stat = $("sameKey").checked ? maps : $("staticKeyInput").value.trim();
    for (const k of [maps, stat]) if (k && !KEY_RE.test(k)) throw new Error("Una clave no tiene el formato de Google (AIza… y 39 caracteres).");
    return { maps, stat };
  }

  $("btnTestKey").addEventListener("click", async () => {
    let stat;
    try { stat = readInputs().stat || SESSION.staticKey; } catch (e) { settingsMsg(e.message, "err"); return; }
    if (!stat) { settingsMsg("Escribe la clave de Street View Static API para probarla.", "err"); return; }
    settingsMsg("Probando la clave con una consulta de metadatos (sin costo)…");
    try {
      const r = await fetch(`${API}/streetview/check-key`, { method: "POST", headers: { "X-StreetView-Key": stat }, cache: "no-store" });
      const d = await r.json();
      if (!r.ok) throw new Error(typeof d.detail === "string" ? d.detail : r.statusText);
      settingsMsg(d.valid ? `Clave válida para Street View (${d.status}).` : `Google rechazó la clave: ${d.status}.`, d.valid ? "ok" : "err");
    } catch (e) { settingsMsg("No se pudo probar la clave: " + e.message, "err"); }
  });

  $("btnSaveKeys").addEventListener("click", () => {
    let k;
    try { k = readInputs(); } catch (e) { settingsMsg(e.message, "err"); return; }
    if (!k.maps && !k.stat) { settingsMsg("No escribiste ninguna clave.", "err"); return; }
    if (k.stat) SESSION.staticKey = k.stat;
    let note = "";
    if (k.maps) {
      if (!mapsSource) { SESSION.mapsKey = k.maps; switchToGoogle(k.maps); }
      else if (mapsSource === "session") note = " El mapa ya está cargado con otra clave: para cambiarla, pulsa «Borrar claves» (recarga la página) y vuelve a ingresarla.";
      else note = " El mapa ya usa la clave del .env; la del mapa se ignora.";
    }
    clearInputs(); refreshKeyStates(); updateKeyChip(); armIdle();
    settingsMsg("Claves guardadas solo en esta pestaña." + note, "ok");
  });

  function clearKeys(reason) {
    const hadMapsSession = mapsSource === "session";
    SESSION.mapsKey = ""; SESSION.staticKey = "";
    clearTimeout(idleTimer); idleTimer = null;
    clearInputs(); updateKeyChip(); refreshKeyStates();
    if (hadMapsSession) { location.reload(); return; }   // the loaded Maps script embeds the key: only a reload removes it
    toast(reason || "Claves de la sesión borradas.");
  }
  $("btnClearKeys").addEventListener("click", () => { clearKeys(); settingsMsg("Claves borradas.", "ok"); });

  // auto-clear after inactivity
  function armIdle() {
    clearTimeout(idleTimer);
    if (!SESSION.mapsKey && !SESSION.staticKey) return;
    idleTimer = setTimeout(() => clearKeys("Claves borradas por inactividad."), IDLE_MS);
  }
  ["pointerdown", "keydown", "wheel"].forEach((ev) => window.addEventListener(ev, () => { if (idleTimer) armIdle(); }, { passive: true }));

  function busy(on, text) { $("busy").hidden = !on; if (text) $("busyText").textContent = text; }

  function toast(msg) {
    const li = document.createElement("li"); li.className = "muted toast"; li.textContent = msg;
    $("detList").prepend(li); setTimeout(() => li.remove(), 7000);
  }
})();
