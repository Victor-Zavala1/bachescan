/* BacheScan — demo estática: detector YOLO11m + SAM 2.1 en el navegador con ONNX Runtime Web (WebGPU).
 * No hay servidor: los modelos se descargan del repositorio de Hugging Face (con progreso y guardados en la Cache API del
 * navegador) y las imágenes nunca salen del equipo. La inferencia está en webgpu.js, el mismo archivo del prototipo. */
(function () {
  const C = window.DEMO_CONFIG;
  const $ = (id) => document.getElementById(id);
  const fmt = (x, d = 2) => Number(x).toFixed(d).replace(".", ",");
  const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const COLOR = "#ffd600";
  let gpu = null, detModel = null, samModel = null, current = null, last = null, rerun = null;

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

  async function ensureDetector() {
    if (detModel) return detModel;
    const d = C.detector;
    const bytes = await fetchModel(d.file, `el detector ${d.label}`, d.size_mb);
    busy(true, "Preparando el detector en la GPU…");
    const m = { ...d, url: bytes };
    await WebDet.load(m);
    detModel = m;
    $("chipModel").textContent = `Modelo: ${d.label}`; $("chipModel").className = "chip ok";
    return m;
  }

  async function ensureSam() {
    if (samModel) return samModel;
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

  // ------------------------------------------------------------------ análisis
  function loadImage(file) {
    const img = $("img");
    if (img.dataset.url) URL.revokeObjectURL(img.dataset.url);
    img.dataset.url = URL.createObjectURL(file);
    img.src = img.dataset.url; img.hidden = false; $("intro").hidden = true;
    return img.decode().then(() => img);
  }

  async function analyze(img, name) {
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
    last = { name, W: r.width, H: r.height, ms: r.ms, samMs,
             dets: r.dets.map((d, k) => ({ score: d.score, box: d.box, poly: polys && polys[k] })) };
    draw(); renderList();
    return last;
  }

  async function analyzeFiles(files) {
    if (!gpu || !files.length) return;
    try {
      for (let i = 0; i < files.length; i++) {
        busy(true, files.length > 1 ? `Analizando ${i + 1} de ${files.length}…` : "Analizando…");
        const img = await loadImage(files[i]);
        current = { file: files[i], name: files[i].name };
        const res = await analyze(img, files[i].name);
        addHistory(files[i], res);
      }
    } catch (e) { toast("Error: " + e.message); console.error(e); }
    busy(false);
  }

  // ------------------------------------------------------------------ dibujo y lista
  function frame() {
    const st = $("stage"), img = $("img");
    const sw = st.clientWidth, sh = st.clientHeight, iw = img.naturalWidth, ih = img.naturalHeight;
    const s = Math.min(sw / iw, sh / ih), w = iw * s, h = ih * s;
    return { x: (sw - w) / 2, y: (sh - h) / 2, w, h };
  }

  function draw() {
    const cv = $("overlay"), st = $("stage"), dpr = window.devicePixelRatio || 1;
    cv.width = st.clientWidth * dpr; cv.height = st.clientHeight * dpr;
    const ctx = cv.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, cv.width, cv.height);
    if (!last || $("img").hidden) return;
    const f = frame(), sx = f.w / last.W, sy = f.h / last.H;
    last.dets.forEach((d, i) => {
      const [x1, y1, x2, y2] = d.box;
      if (d.poly) {
        ctx.beginPath();
        d.poly.forEach(([u, v], k) => (k ? ctx.lineTo(f.x + u * f.w, f.y + v * f.h) : ctx.moveTo(f.x + u * f.w, f.y + v * f.h)));
        ctx.closePath(); ctx.fillStyle = COLOR + "55"; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = COLOR; ctx.stroke();
        ctx.setLineDash([6, 4]);
      }
      ctx.lineWidth = 2; ctx.strokeStyle = COLOR;
      ctx.strokeRect(f.x + x1 * sx, f.y + y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy); ctx.setLineDash([]);
      const label = `${i + 1} · ${Math.round(d.score * 100)}%`;
      ctx.font = "12px system-ui, sans-serif";
      const tw = ctx.measureText(label).width + 10, ty = Math.max(0, f.y + y1 * sy - 18);
      ctx.fillStyle = COLOR; ctx.fillRect(f.x + x1 * sx, ty, tw, 18);
      ctx.fillStyle = "#111"; ctx.fillText(label, f.x + x1 * sx + 5, ty + 13);
    });
  }

  function polyArea(p) {
    let a = 0;
    for (let i = 0; i < p.length; i++) { const [x1, y1] = p[i], [x2, y2] = p[(i + 1) % p.length]; a += x1 * y2 - x2 * y1; }
    return Math.abs(a) / 2;
  }

  function renderList() {
    const m = last.ms, s = last.samMs;
    const total = m.pre + m.infer + m.post + (s ? s.pre + s.encoder + s.decoder + s.post : 0);
    $("timing").textContent = `${esc(last.name)} · ${last.dets.length} bache(s) · ${fmt(total, 0)} ms en tu GPU ` +
      `(detector ${fmt(m.pre + m.infer + m.post, 0)}` + (s ? ` + SAM ${fmt(s.pre + s.encoder + s.decoder + s.post, 0)}` : "") + " ms)";
    $("detList").innerHTML = last.dets.length ? last.dets.map((d, i) => {
      const area = d.poly ? polyArea(d.poly) : ((d.box[2] - d.box[0]) * (d.box[3] - d.box[1])) / (last.W * last.H);
      return `<li><i class="dot"></i><span><b>Bache ${i + 1}</b> · confianza ${Math.round(d.score * 100)} %<br>` +
        `<span class="muted">${d.poly ? "contorno de SAM 2.1" : "solo caja"} · ocupa el ${fmt(100 * area, 1)} % de la imagen</span></span></li>`;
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
      try { busy(true, "Analizando…"); const img = await loadImage(file); current = { file, name: file.name }; await analyze(img, file.name); }
      catch (e) { toast("Error: " + e.message); }
      busy(false);
    });
    h.prepend(b);
    while (h.children.length > 12) h.lastChild.remove();
  }

  // ------------------------------------------------------------------ interfaz
  function busy(on, text) { $("busy").hidden = !on; if (text) $("busyText").textContent = text; }
  function toast(msg) { const t = $("toast"); t.textContent = msg; t.hidden = false; clearTimeout(toast.t); toast.t = setTimeout(() => { t.hidden = true; }, 6000); }

  $("fileInput").addEventListener("change", async (e) => { await analyzeFiles([...e.target.files]); e.target.value = ""; });
  $("btnSample").addEventListener("click", async () => {
    const blob = await (await fetch("sample.jpg")).blob();
    analyzeFiles([new File([blob], "ejemplo.jpg", { type: "image/jpeg" })]);
  });
  const st = $("stage");
  ["dragenter", "dragover"].forEach((ev) => st.addEventListener(ev, (e) => { e.preventDefault(); $("dropHint").hidden = false; }));
  ["dragleave", "drop"].forEach((ev) => st.addEventListener(ev, (e) => { e.preventDefault(); if (ev === "dragleave" && st.contains(e.relatedTarget)) return; $("dropHint").hidden = true; }));
  st.addEventListener("drop", (e) => analyzeFiles([...e.dataTransfer.files].filter((f) => f.type.startsWith("image/"))));

  // cambiar umbral, NMS o SAM vuelve a analizar la imagen actual
  function scheduleRerun() {
    clearTimeout(rerun);
    rerun = setTimeout(async () => {
      if (!current || !last) return;
      try { busy(true, "Analizando…"); await analyze($("img"), current.name); } catch (e) { toast("Error: " + e.message); }
      busy(false);
    }, 250);
  }
  $("conf").addEventListener("input", (e) => { $("confOut").textContent = fmt(e.target.value); scheduleRerun(); });
  $("nms").addEventListener("input", (e) => { $("nmsOut").textContent = fmt(e.target.value); scheduleRerun(); });
  $("useSam").addEventListener("change", scheduleRerun);
  window.addEventListener("resize", draw);

  (async function init() {
    gpu = await WebDet.adapterInfo();
    const c = $("chipGpu");
    if (!gpu) {
      c.textContent = "Sin WebGPU"; c.className = "chip warn";
      $("noGpu").hidden = false; $("intro").hidden = true;
      $("uploadLabel").classList.add("disabled"); $("fileInput").disabled = true; $("btnSample").disabled = true;
      return;
    }
    c.textContent = `WebGPU: ${gpu.vendor || "GPU"} ${gpu.architecture || ""}`.trim() + (gpu.f16 ? " · FP16" : "");
    c.className = "chip ok";
    if (new URLSearchParams(location.search).has("demo")) $("btnSample").click();
  })();
})();
