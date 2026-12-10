/* BacheScan — pothole detector running in the browser with ONNX Runtime Web on WebGPU.
 *
 * The YOLO11 detector (exported to ONNX without NMS, output [1, 5, N] = cx, cy, w, h, score in letterbox pixels) runs on
 * the user's GPU through WebGPU; letterbox, decoding and class-agnostic NMS are done here, so the NMS IoU threshold is a
 * client-side setting. Optionally SAM 2.1 (image encoder + our fine-tuned mask decoder, exported to ONNX by
 * training/exportar_sam_onnx.py) turns each box into an outline, also on the user's GPU: the encoder runs once per image
 * and the decoder once with all the boxes; the 256x256 mask logits are turned into a polygon here.
 */
window.WebDet = (() => {
  const ORT_VERSION = "1.31.1";
  const CDN = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
  const sessions = {};
  let ortPromise = null, canvas = null;

  function loadOrt() {
    if (ortPromise) return ortPromise;
    ortPromise = new Promise((resolve, reject) => {
      if (window.ort) return resolve(window.ort);
      const s = document.createElement("script");
      s.src = CDN + "ort.webgpu.min.js"; s.crossOrigin = "anonymous";
      s.onload = () => { window.ort.env.wasm.wasmPaths = CDN; resolve(window.ort); };
      s.onerror = () => { ortPromise = null; reject(new Error("No se pudo cargar ONNX Runtime Web (¿sin internet?)")); };
      document.head.appendChild(s);
    });
    return ortPromise;
  }

  async function adapterInfo() {
    if (!navigator.gpu) return null;
    try {
      const a = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
      if (!a) return null;
      const i = a.info || {};
      return { vendor: i.vendor || "", architecture: i.architecture || "", f16: a.features.has("shader-f16") };
    } catch { return null; }
  }

  async function load(model) {
    if (sessions[model.id]) return sessions[model.id];
    const ort = await loadOrt();
    const t0 = performance.now();
    const session = await ort.InferenceSession.create(model.url, { executionProviders: ["webgpu"], graphOptimizationLevel: "all" });
    const S = model.imgsz;
    await session.run({ [session.inputNames[0]]: new ort.Tensor("float32", new Float32Array(3 * S * S), [1, 3, S, S]) });  // warm-up
    sessions[model.id] = { session, model, loadMs: performance.now() - t0 };
    return sessions[model.id];
  }

  // Same letterbox as Ultralytics: keep aspect ratio, centre, pad with gray 114
  function letterbox(src, S) {
    const w = src.naturalWidth || src.videoWidth || src.width, h = src.naturalHeight || src.videoHeight || src.height;
    const r = Math.min(S / w, S / h), nw = Math.round(w * r), nh = Math.round(h * r);
    const px = Math.round((S - nw) / 2 - 0.1), py = Math.round((S - nh) / 2 - 0.1);
    canvas = canvas || document.createElement("canvas");
    canvas.width = S; canvas.height = S;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.fillStyle = "rgb(114,114,114)"; ctx.fillRect(0, 0, S, S);
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(src, px, py, nw, nh);
    const d = ctx.getImageData(0, 0, S, S).data, n = S * S, f = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) { f[i] = d[4 * i] / 255; f[n + i] = d[4 * i + 1] / 255; f[2 * n + i] = d[4 * i + 2] / 255; }
    return { data: f, r, px, py, w, h };
  }

  function iou(a, b) {
    const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])), iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
    const inter = ix * iy, u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    return u > 0 ? inter / u : 0;
  }

  // Greedy class-agnostic NMS (same rule as torchvision.ops.nms): keep the best box, drop the ones with IoU > thr
  function nms(cands, thr, maxDet = 300) {
    const order = cands.slice().sort((a, b) => b.score - a.score), keep = [];
    const dead = new Uint8Array(order.length);
    for (let i = 0; i < order.length && keep.length < maxDet; i++) {
      if (dead[i]) continue;
      keep.push(order[i]);
      for (let j = i + 1; j < order.length; j++) if (!dead[j] && iou(order[i].box, order[j].box) > thr) dead[j] = 1;
    }
    return keep;
  }

  /* Runs the detector. opts: { conf, iou, candConf (lowest score kept before NMS, default = conf) }.
     Returns { dets: [{score, box:[x1,y1,x2,y2]}], cands (pre-NMS, image pixels), width, height, ms: {pre, infer, post} } */
  async function detect(model, src, opts = {}) {
    const { session } = await load(model);
    const ort = window.ort, S = model.imgsz;
    const conf = opts.conf ?? model.conf, thr = opts.iou ?? model.iou, candConf = Math.min(conf, opts.candConf ?? conf);
    const t0 = performance.now();
    const lb = letterbox(src, S);
    const t1 = performance.now();
    const out = await session.run({ [session.inputNames[0]]: new ort.Tensor("float32", lb.data, [1, 3, S, S]) });
    const y = out[session.outputNames[0]];
    const data = await (y.getData ? y.getData() : y.data);
    const t2 = performance.now();
    const N = y.dims[2], cands = [];
    for (let i = 0; i < N; i++) {
      const s = data[4 * N + i];
      if (s < candConf) continue;
      const cx = data[i], cy = data[N + i], bw = data[2 * N + i], bh = data[3 * N + i];
      // NMS in letterbox pixels (as Ultralytics), then back to image pixels and clipped
      cands.push({ score: s, lbox: [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2] });
    }
    const toImg = (b) => [Math.min(lb.w, Math.max(0, (b[0] - lb.px) / lb.r)), Math.min(lb.h, Math.max(0, (b[1] - lb.py) / lb.r)),
                          Math.min(lb.w, Math.max(0, (b[2] - lb.px) / lb.r)), Math.min(lb.h, Math.max(0, (b[3] - lb.py) / lb.r))];
    const kept = nms(cands.filter((c) => c.score >= conf).map((c) => ({ score: c.score, box: c.lbox })), thr)
      .map((c) => ({ score: c.score, box: toImg(c.box) }));
    const t3 = performance.now();
    return { dets: kept, cands: opts.candConf != null ? cands.map((c) => ({ score: c.score, box: toImg(c.lbox) })) : null,
             width: lb.w, height: lb.h, ms: { pre: t1 - t0, infer: t2 - t1, post: t3 - t2 } };
  }

  // ---------------------------------------------------------------- SAM 2.1 (contorno)
  const SAM_S = 1024, SAM_M = 256, MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
  let samCanvas = null;

  /* sam: { id, encoder_url, decoder_url }. Loads both sessions and warms them up. */
  async function loadSam(sam) {
    if (sessions[sam.id]) return sessions[sam.id];
    const ort = await loadOrt();
    const t0 = performance.now();
    const opt = { executionProviders: ["webgpu"], graphOptimizationLevel: "all" };
    const enc = await ort.InferenceSession.create(sam.encoder_url, opt);
    const dec = await ort.InferenceSession.create(sam.decoder_url, opt);
    const e = await enc.run({ pixel_values: new ort.Tensor("float32", new Float32Array(3 * SAM_S * SAM_S), [1, 3, SAM_S, SAM_S]) });
    await dec.run({ emb_s0: e.emb_s0, emb_s1: e.emb_s1, emb: e.emb, boxes: new ort.Tensor("float32", new Float32Array([0, 0, 100, 100]), [1, 1, 4]) });
    sessions[sam.id] = { enc, dec, sam, loadMs: performance.now() - t0 };
    return sessions[sam.id];
  }

  // Same input as Sam2Processor: RGB stretched to 1024x1024 (no letterbox), /255, ImageNet mean/std
  function samInput(src) {
    samCanvas = samCanvas || document.createElement("canvas");
    samCanvas.width = SAM_S; samCanvas.height = SAM_S;
    const ctx = samCanvas.getContext("2d", { willReadFrequently: true });
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(src, 0, 0, SAM_S, SAM_S);
    const d = ctx.getImageData(0, 0, SAM_S, SAM_S).data, n = SAM_S * SAM_S, f = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) f[c * n + i] = (d[4 * i + c] / 255 - MEAN[c]) / STD[c];
    return f;
  }

  // Bilinear sample of one 256x256 logit map at image pixel (x, y) (align_corners = false, as the processor's upsampling)
  function sampleLogit(L, off, x, y, W, H) {
    const u = Math.min(SAM_M - 1, Math.max(0, (x + 0.5) * SAM_M / W - 0.5)), v = Math.min(SAM_M - 1, Math.max(0, (y + 0.5) * SAM_M / H - 0.5));
    const u0 = Math.floor(u), v0 = Math.floor(v), u1 = Math.min(SAM_M - 1, u0 + 1), v1 = Math.min(SAM_M - 1, v0 + 1), a = u - u0, b = v - v0;
    const p = (uu, vv) => L[off + vv * SAM_M + uu];
    return (1 - b) * ((1 - a) * p(u0, v0) + a * p(u1, v0)) + b * ((1 - a) * p(u0, v1) + a * p(u1, v1));
  }

  // Largest 8-connected component of a binary grid
  function largestComponent(m, gw, gh) {
    const lab = new Int32Array(gw * gh), stack = [];
    let best = 0, bestId = 0, id = 0;
    for (let i = 0; i < m.length; i++) {
      if (!m[i] || lab[i]) continue;
      id++; let size = 0; stack.push(i); lab[i] = id;
      while (stack.length) {
        const j = stack.pop(), x = j % gw, y = (j / gw) | 0; size++;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          const nx = x + dx, ny = y + dy;
          if (nx < 0 || ny < 0 || nx >= gw || ny >= gh) continue;
          const k = ny * gw + nx;
          if (m[k] && !lab[k]) { lab[k] = id; stack.push(k); }
        }
      }
      if (size > best) { best = size; bestId = id; }
    }
    const out = new Uint8Array(m.length);
    if (bestId) for (let i = 0; i < m.length; i++) out[i] = lab[i] === bestId ? 1 : 0;
    return { mask: out, area: best };
  }

  // Moore-neighbour boundary tracing (clockwise, pixel centres; Jacob's stopping criterion), like cv2.findContours
  function traceBoundary(m, gw, gh) {
    let s = -1;
    for (let i = 0; i < m.length; i++) if (m[i]) { s = i; break; }
    if (s < 0) return [];
    const D = [[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]];   // E, SE, S, SW, W, NW, N, NE
    const on = (x, y) => x >= 0 && y >= 0 && x < gw && y < gh && m[y * gw + x] === 1;
    const sx = s % gw, sy = (s / gw) | 0, pts = [[sx, sy]];
    let x = sx, y = sy, start = 5, firstMove = -1;   // first in raster order: W, NW, N, NE are background
    while (pts.length <= 4 * m.length) {
      let moved = -1;
      for (let k = 0; k < 8; k++) { const d = (start + k) % 8; if (on(x + D[d][0], y + D[d][1])) { moved = d; break; } }
      if (moved < 0) break;                                   // isolated pixel
      if (x === sx && y === sy) { if (firstMove < 0) firstMove = moved; else if (moved === firstMove) break; }
      x += D[moved][0]; y += D[moved][1];
      pts.push([x, y]);
      start = (moved + 5) % 8;                                // the neighbour right after the previous pixel, clockwise
    }
    while (pts.length > 1 && pts[pts.length - 1][0] === sx && pts[pts.length - 1][1] === sy) pts.pop();
    return pts;
  }

  // Douglas-Peucker on a closed polygon (as cv2.approxPolyDP with epsilon in grid pixels)
  function simplify(pts, eps) {
    if (pts.length < 4) return pts;
    const dist = (p, a, b) => {
      const dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy);
      return L ? Math.abs(dy * (p[0] - a[0]) - dx * (p[1] - a[1])) / L : Math.hypot(p[0] - a[0], p[1] - a[1]);
    };
    const arr = pts.concat([pts[0]]);
    const dp = (a, b) => {          // points of arr[a..b) kept, arr[b] excluded
      let idx = -1, dm = eps;
      for (let i = a + 1; i < b; i++) { const d = dist(arr[i], arr[a], arr[b]); if (d > dm) { dm = d; idx = i; } }
      return idx < 0 ? [arr[a]] : dp(a, idx).concat(dp(idx, b));
    };
    let far = 1, dm = -1;
    for (let i = 1; i < pts.length; i++) { const d = Math.hypot(pts[i][0] - pts[0][0], pts[i][1] - pts[0][1]); if (d > dm) { dm = d; far = i; } }
    const out = dp(0, far).concat(dp(far, arr.length - 1));
    return out.length >= 3 ? out : pts;
  }

  /* Polygon (normalised image coordinates) of the mask of box k. The logits are sampled on a grid over the box
     (expanded 25 %) at image resolution, up to 512 cells per side; null if the mask is empty. */
  function maskPolygon(L, k, box, W, H) {
    const off = k * SAM_M * SAM_M;
    const bw = box[2] - box[0], bh = box[3] - box[1];
    const x0 = Math.max(0, box[0] - 0.25 * bw), y0 = Math.max(0, box[1] - 0.25 * bh);
    const x1 = Math.min(W, box[2] + 0.25 * bw), y1 = Math.min(H, box[3] + 0.25 * bh);
    const sc = Math.min(1, 512 / Math.max(1, x1 - x0, y1 - y0));
    const gw = Math.max(1, Math.round((x1 - x0) * sc)), gh = Math.max(1, Math.round((y1 - y0) * sc));
    const m = new Uint8Array(gw * gh);
    for (let gy = 0; gy < gh; gy++) for (let gx = 0; gx < gw; gx++)
      m[gy * gw + gx] = sampleLogit(L, off, x0 + (gx + 0.5) / sc - 0.5, y0 + (gy + 0.5) / sc - 0.5, W, H) > 0 ? 1 : 0;
    const comp = largestComponent(m, gw, gh);
    if (!comp.area) return null;
    const poly = simplify(traceBoundary(comp.mask, gw, gh), 1.0);
    if (poly.length < 3) return null;
    return poly.map(([gx, gy]) => [Math.min(1, Math.max(0, (x0 + (gx + 0.5) / sc - 0.5) / W)), Math.min(1, Math.max(0, (y0 + (gy + 0.5) / sc - 0.5) / H))]);
  }

  /* Outlines for the detector's boxes. Returns { polygons: [polygon_norm | null], ms: {pre, encoder, decoder, post} } */
  async function segment(sam, src, boxes, W, H) {
    const { enc, dec } = await loadSam(sam);
    const ort = window.ort;
    if (!boxes.length) return { polygons: [], ms: { pre: 0, encoder: 0, decoder: 0, post: 0 } };
    const t0 = performance.now();
    const px = samInput(src);
    const t1 = performance.now();
    const e = await enc.run({ pixel_values: new ort.Tensor("float32", px, [1, 3, SAM_S, SAM_S]) });
    const t2 = performance.now();
    const bx = new Float32Array(4 * boxes.length);
    boxes.forEach((b, i) => { bx[4 * i] = b[0] * SAM_S / W; bx[4 * i + 1] = b[1] * SAM_S / H; bx[4 * i + 2] = b[2] * SAM_S / W; bx[4 * i + 3] = b[3] * SAM_S / H; });
    const o = await dec.run({ emb_s0: e.emb_s0, emb_s1: e.emb_s1, emb: e.emb, boxes: new ort.Tensor("float32", bx, [1, boxes.length, 4]) });
    const L = await (o.mask_logits.getData ? o.mask_logits.getData() : o.mask_logits.data);
    const t3 = performance.now();
    const polygons = boxes.map((b, k) => maskPolygon(L, k, b, W, H));
    const t4 = performance.now();
    return { polygons, ms: { pre: t1 - t0, encoder: t2 - t1, decoder: t3 - t2, post: t4 - t3 } };
  }

  return { load, detect, nms, iou, adapterInfo, loadSam, segment, ORT_VERSION, _test: { traceBoundary, simplify, largestComponent, maskPolygon },
           loaded: (id) => !!sessions[id], loadMs: (id) => sessions[id] && sessions[id].loadMs };
})();
