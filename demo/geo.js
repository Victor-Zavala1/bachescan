/* Medición sobre el plano de la calzada: traducción directa de inference/streetview_segmenter.py
 * (pixel_to_ground, ground_to_latlon, mask_ground_area_m2, severity_from_diameter y _measure).
 * Vista rectilínea de Street View: heading en grados desde el norte, pitch positivo hacia arriba, cámara a 2,5 m. */
(function (root) {
  const R = 6371000.0, CAM_H = 2.5, MAX_RANGE = 30.0;
  const rad = (d) => (d * Math.PI) / 180, deg = (r) => (r * 180) / Math.PI;

  function geometry(v) {
    const fx = (v.width / 2) / Math.tan(rad(v.fov) / 2);
    return { ...v, fx, fy: fx, a: rad(-v.pitch), h: v.cam_height_m || CAM_H };
  }

  function pixelToGround(u, v, g) {
    const xn = (u - g.width / 2) / g.fx, yn = (v - g.height / 2) / g.fy;
    const down = Math.sin(g.a) + yn * Math.cos(g.a);
    if (down <= 1e-3) return null;
    const t = g.h / down;
    return [t * (Math.cos(g.a) - yn * Math.sin(g.a)), t * xn];
  }

  function groundToLatLon(f, r, g) {
    const th = rad(g.heading);
    const dN = f * Math.cos(th) - r * Math.sin(th), dE = f * Math.sin(th) + r * Math.cos(th);
    return [g.lat + deg(dN / R), g.lng + deg(dE / (R * Math.cos(rad(g.lat))))];
  }

  function severity(d) {
    if (d == null) return "UNKNOWN";
    return d < 0.45 ? "LOW" : d < 0.75 ? "MEDIUM" : "CRITICAL";
  }

  // mask: Uint8Array de width*height (1 = bache). Igual que StreetViewPotholeSegmenter._measure.
  function measureMask(mask, g) {
    const W = g.width, H = g.height, ys = [];
    let sx = 0, area = 0, n = 0;
    const minDown = g.h / MAX_RANGE, k = (g.h * g.h) / (g.fx * g.fy);
    for (let y = 0; y < H; y++) {
      const down = Math.sin(g.a) + ((y - H / 2) / g.fy) * Math.cos(g.a);
      const pa = down > minDown ? k / (down * down * down) : 0;
      for (let x = 0, o = y * W; x < W; x++) if (mask[o + x]) { sx += x; ys.push(y); n++; area += pa; }
    }
    const out = { distance_m: null, area_m2: null, diameter_m: null, severity: "UNKNOWN", lat: null, lon: null };
    if (!n) return out;
    // mediana con interpolación lineal (np.percentile(ys, 50)); ys ya está ordenado por filas
    const m = (n - 1) / 2, v = ys[Math.floor(m)] + (ys[Math.ceil(m)] - ys[Math.floor(m)]) * (m - Math.floor(m));
    const ground = pixelToGround(sx / n, v, g);
    if (!ground) return out;
    out.distance_m = Math.hypot(ground[0], ground[1]);
    out.area_m2 = area > 0 ? area : null;
    if (out.area_m2) out.diameter_m = 2 * Math.sqrt(out.area_m2 / Math.PI);
    out.severity = severity(out.diameter_m);
    if (g.lat != null && g.lng != null) [out.lat, out.lon] = groundToLatLon(ground[0], ground[1], g);
    return out;
  }

  // Rasteriza un polígono (coordenadas normalizadas 0..1) a una máscara width*height con un canvas.
  function polygonMask(polyNorm, W, H) {
    const cv = typeof OffscreenCanvas !== "undefined" ? new OffscreenCanvas(W, H) : Object.assign(document.createElement("canvas"), { width: W, height: H });
    const ctx = cv.getContext("2d");
    ctx.fillStyle = "#fff"; ctx.beginPath();
    polyNorm.forEach(([x, y], i) => (i ? ctx.lineTo(x * W, y * H) : ctx.moveTo(x * W, y * H)));
    ctx.closePath(); ctx.fill();
    const d = ctx.getImageData(0, 0, W, H).data, m = new Uint8Array(W * H);
    for (let i = 0; i < m.length; i++) m[i] = d[i * 4 + 3] > 127 ? 1 : 0;
    return m;
  }

  const api = { geometry, pixelToGround, groundToLatLon, severity, measureMask, polygonMask };
  if (typeof module !== "undefined") module.exports = api; else root.BacheGeo = api;
})(this);
