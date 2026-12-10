"""Experimentos del modo recorrido del paper (Sección 5.5): error de la georreferenciación previa frente a la
intersección exacta rayo-plano (Fig. 9), índice DCI frente al área física y sensibilidad de la deduplicación DBSCAN
(Tabla 12). Se ejecuta desde la raíz del repositorio:

    python training/experimentos_recorrido.py resultados/recorrido
"""
import sys, os, json, math, time
sys.path.insert(0, os.getcwd())
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2

from geospatial.projections import pixel_to_latlon, estimate_depth_from_pitch, calculate_optical_focal_length
from geospatial.dci import DCICalculator
from geospatial.clustering import SpatialDeduplicator

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
R = 6371000.0
W = H = 640
FOV = 90.0
PITCH = -35.0
fx = fy = calculate_optical_focal_length(W, FOV)
cx = cy = W / 2
res = {}

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.grid": True,
                     "grid.alpha": .3, "figure.dpi": 200})
BLUE, ORANGE, GREEN, RED, GREY = "#1f4e79", "#d9822b", "#3a7d44", "#b03a2e", "#7f7f7f"


def ground_truth(u, v, h, pitch_deg):
    """Exact ray/flat-ground intersection. Returns (forward_m, lateral_m) or None."""
    a = math.radians(-pitch_deg)
    xn, yn = (u - cx) / fx, (v - cy) / fy
    down = math.sin(a) + yn * math.cos(a)
    fwd = math.cos(a) - yn * math.sin(a)
    if down <= 1e-6:
        return None
    t = h / down
    return t * fwd, t * xn


def pipeline_offset(u, v, h, pitch_deg, h_model=2.0, pitch_model=-35.0):
    """Forward/lateral offset produced by the implemented pipeline (heading=0)."""
    d = estimate_depth_from_pitch(v, h_model, pitch_model, H, FOV)
    lat, lon = pixel_to_latlon(u, v, d, 0.0, 0.0, 0.0, pitch=pitch_model)
    return math.radians(lat) * R, math.radians(lon) * R


# ---------------------------------------------------------------- E1 georef error
us = np.arange(0, W, 8) + 4
vs = np.arange(0, H, 8) + 4
err = np.full((len(vs), len(us)), np.nan)
err_fwd_c, err_lat_c = [], []
for i, v in enumerate(vs):
    for j, u in enumerate(us):
        gt = ground_truth(u, v, 2.0, PITCH)
        if gt is None or gt[0] > 50 or gt[0] < 0:
            continue
        pf, pl = pipeline_offset(u, v, 2.0, PITCH)
        err[i, j] = math.hypot(pf - gt[0], pl - gt[1])

# centre column profile
prof = []
for v in range(160, 640, 4):
    gt = ground_truth(320, v, 2.0, PITCH)
    pf, _ = pipeline_offset(320, v, 2.0, PITCH)
    slant = estimate_depth_from_pitch(v, 2.0, PITCH, H, FOV)
    prof.append((v, gt[0], pf, slant))
prof = np.array(prof)

valid = err[~np.isnan(err)]
# restrict to plausible road band (ground distance 2-20 m)
band = []
for i, v in enumerate(vs):
    for j, u in enumerate(us):
        gt = ground_truth(u, v, 2.0, PITCH)
        if gt and 2 <= gt[0] <= 20 and not np.isnan(err[i, j]):
            band.append(err[i, j])
band = np.array(band)
res["E1"] = {
    "valid_pixels": int(valid.size),
    "err_median_all": float(np.median(valid)), "err_p90_all": float(np.percentile(valid, 90)),
    "err_median_band": float(np.median(band)), "err_p90_band": float(np.percentile(band, 90)),
    "err_max_band": float(band.max()),
    "centre_row_ground_dist": float(ground_truth(320, 320, 2.0, PITCH)[0]),
    "centre_row_pipeline": float(pipeline_offset(320, 320, 2.0, PITCH)[0]),
    "row480_gt": float(ground_truth(320, 480, 2.0, PITCH)[0]),
    "row480_pipe": float(pipeline_offset(320, 480, 2.0, PITCH)[0]),
    "row600_gt": float(ground_truth(320, 600, 2.0, PITCH)[0]),
    "row600_pipe": float(pipeline_offset(320, 600, 2.0, PITCH)[0]),
    "horizon_row": float(cy - fy * math.tan(math.radians(35))),
}

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
im = ax[0].imshow(np.clip(err, 0, 30), extent=[0, W, H, 0], cmap="magma_r")
ax[0].axhline(res["E1"]["horizon_row"], color="w", ls="--", lw=.8)
ax[0].set_title("(a) Error planimétrico (m)")
ax[0].set_xlabel("u (px)"); ax[0].set_ylabel("v (px)"); ax[0].grid(False)
fig.colorbar(im, ax=ax[0], fraction=.046)
ax[1].plot(prof[:, 0], prof[:, 1], color=BLUE, label="Intersección exacta (referencia)")
ax[1].plot(prof[:, 0], prof[:, 2], color=RED, label="Formulación implementada")
ax[1].plot(prof[:, 0], prof[:, 3], color=GREY, ls=":", label="Rango oblicuo Z (h/sin)")
ax[1].set_ylim(0, 40); ax[1].set_xlabel("Fila v (px), u = 320"); ax[1].set_ylabel("Distancia al frente (m)")
ax[1].set_title("(b) Perfil en la columna central"); ax[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_georef_error.png"); plt.close(fig)

# ---------------------------------------------------------------- E2 sensitivity (exact model)
rng = np.random.default_rng(42)
N = 20000
samples_u = rng.uniform(80, 560, N)
samples_v = rng.uniform(150, 630, N)
scen = {}
def mc(h_true_sd=0.0, h_bias=0.0, pitch_sd=0.0, gps_sd=0.0, heading_sd=0.0):
    out = []
    for u, v in zip(samples_u, samples_v):
        f0, l0 = ground_truth(u, v, 2.5, PITCH)
        f1g = ground_truth(u, v, 2.5 + h_bias + rng.normal(0, h_true_sd) if h_true_sd else 2.5 + h_bias,
                           PITCH + rng.normal(0, pitch_sd))
        if f1g is None:
            continue
        f1, l1 = f1g
        th = math.radians(rng.normal(0, heading_sd))
        f1, l1 = f1 * math.cos(th) - l1 * math.sin(th), f1 * math.sin(th) + l1 * math.cos(th)
        e = math.hypot(f1 - f0 + rng.normal(0, gps_sd), l1 - l0 + rng.normal(0, gps_sd))
        out.append(e)
    out = np.array(out)
    return float(np.median(out)), float(np.percentile(out, 90))
scen["Altura supuesta 2.0 m (real 2.5 m)"] = mc(h_bias=-0.5)
scen["Pitch ±1° (1σ)"] = mc(pitch_sd=1.0)
scen["Pitch ±2° (1σ)"] = mc(pitch_sd=2.0)
scen["Heading ±2° (1σ)"] = mc(heading_sd=2.0)
scen["GNSS ±1.5 m (1σ/eje)"] = mc(gps_sd=1.5)
scen["Combinado (pitch 1°, heading 2°, GNSS 1.5 m)"] = mc(pitch_sd=1.0, heading_sd=2.0, gps_sd=1.5)
res["E2"] = scen

# pipeline (as implemented) vs truth for GSV height 2.5
pe = []
for u, v in zip(samples_u[:5000], samples_v[:5000]):
    f0, l0 = ground_truth(u, v, 2.5, PITCH)
    pf, pl = pipeline_offset(u, v, 2.5, PITCH)
    pe.append(math.hypot(pf - f0, pl - l0))
res["E2"]["Formulación implementada (h=2.0, real 2.5)"] = (float(np.median(pe)), float(np.percentile(pe, 90)))

# ---------------------------------------------------------------- E3 DCI analysis
calc = DCICalculator()
ratios = np.linspace(0, 0.3, 301)
confs = np.linspace(0.25, 1.0, 301)
RR, CC = np.meshgrid(ratios, confs)
D = 0.6 * RR + 0.4 * CC
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
cs = ax[0].contourf(RR * 100, CC, D, levels=[0, .35, .70, 1.0], colors=[GREEN, ORANGE, RED], alpha=.75)
ax[0].contour(RR * 100, CC, D, levels=[.35, .70], colors="k", linewidths=.6)
ax[0].set_xlabel("Área relativa del bache A_b/A_asf (%)"); ax[0].set_ylabel("Confianza C")
ax[0].set_title("(a) Regiones de severidad del DCI")
ax[0].text(3, .5, "LOW", color="w", weight="bold"); ax[0].text(3, .95, "MEDIUM", color="w", weight="bold")
# empirical ratios from pinhole: pothole diameters 0.3-1.2 m at 4-15 m, asphalt ROI ~60% of frame
rng2 = np.random.default_rng(1)
diam = rng2.uniform(0.3, 1.2, 50000); dist = rng2.uniform(4, 15, 50000)
# foreshortened ellipse area in px: pi/4 * (d fx / slant)^2 * sin(elev)
slant = np.sqrt(dist ** 2 + 2.5 ** 2)
elev = np.arctan(2.5 / dist)
apix = math.pi / 4 * (diam * fx / slant) ** 2 * np.sin(elev)
ratio = apix / (0.6 * W * H)
cconf = rng2.uniform(0.25, 1.0, 50000)
dci = np.clip(0.6 * ratio + 0.4 * cconf, 0, 1)
share_area = float(np.median((0.6 * ratio) / dci))
cls = np.where(dci < .35, "LOW", np.where(dci < .70, "MEDIUM", "CRITICAL"))
res["E3"] = {
    "ratio_median_pct": float(np.median(ratio) * 100), "ratio_p99_pct": float(np.percentile(ratio, 99) * 100),
    "area_share_of_dci_median": share_area,
    "LOW": float(np.mean(cls == "LOW")), "MEDIUM": float(np.mean(cls == "MEDIUM")), "CRITICAL": float(np.mean(cls == "CRITICAL")),
    "min_ratio_for_critical_at_C1": 0.5, "max_dci_ratio_zero": 0.4,
    "spearman_dci_area_m2": None,
}
from scipy.stats import spearmanr
area_m2 = math.pi / 4 * diam ** 2
res["E3"]["spearman_dci_area_m2"] = float(spearmanr(dci, area_m2).correlation)
res["E3"]["spearman_dci_conf"] = float(spearmanr(dci, cconf).correlation)
ax[1].hist(dci, bins=60, color=BLUE, alpha=.85)
ax[1].axvline(.35, color="k", ls="--", lw=.7); ax[1].axvline(.70, color="k", ls="--", lw=.7)
ax[1].set_xlabel("DCI"); ax[1].set_ylabel("Frecuencia"); ax[1].set_title("(b) DCI simulado (n = 50 000)")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_dci.png"); plt.close(fig)

# ---------------------------------------------------------------- E4 DBSCAN dedup
def simulate(sigma, eps, n_true=100, street=600.0, seed=0):
    r = np.random.default_rng(seed)
    lat0 = -12.0560; m2deg = 180 / math.pi / R
    xs = r.uniform(0, street, n_true); ys = r.uniform(-3.5, 3.5, n_true)
    dets, gt_ids = [], []
    for k, (x, y) in enumerate(zip(xs, ys)):
        # camera every 10 m looking forward; visible if 4-15 m ahead
        cams = np.arange(0, street, 10.0)
        seen = [c for c in cams if 2 <= x - c <= 20]
        for c in seen:
            if r.random() > 0.85:  # 85% per-frame recall
                continue
            ex, ey = r.normal(0, sigma, 2)
            dets.append({"latitude": lat0 + (y + ey) * m2deg,
                         "longitude": -77.0845 + (x + ex) * m2deg / math.cos(math.radians(lat0)),
                         "confidence": float(r.uniform(.4, .95)), "dci_score": .4, "severity_level": "MEDIUM",
                         "area_m2": .5, "pano_id": f"p{int(c)}", "_gt": k})
    if not dets:
        return None
    dd = SpatialDeduplicator(eps_meters=eps)
    import sklearn.cluster as skc
    coords = np.radians([[d["latitude"], d["longitude"]] for d in dets])
    labels = skc.DBSCAN(eps=eps / R, min_samples=1, metric="haversine", algorithm="ball_tree").fit_predict(coords)
    gts = np.array([d["_gt"] for d in dets])
    n_seen = len(set(gts))
    n_clusters = len(set(labels))
    # purity-based: fragmentation (clusters per gt) and merge (gt per cluster)
    frag = np.mean([len(set(labels[gts == g])) for g in set(gts)])
    merge = np.mean([len(set(gts[labels == l])) for l in set(labels)])
    # homogeneity/completeness
    from sklearn.metrics import homogeneity_completeness_v_measure
    h, c, vm = homogeneity_completeness_v_measure(gts, labels)
    return dict(n_det=len(dets), n_seen=n_seen, n_clusters=n_clusters, ratio=n_clusters / n_seen,
                frag=frag, merge=merge, v=vm)

sigmas = [0.25, 0.5, 1.0, 2.0, 4.0]
epss = [0.5, 1.0, 1.5, 3.0, 5.0]
table = {}
for s in sigmas:
    for e in epss:
        rr = [simulate(s, e, seed=k) for k in range(20)]
        table[f"{s}|{e}"] = {k: float(np.mean([x[k] for x in rr])) for k in rr[0]}
res["E4"] = table
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
cols = [GREEN, BLUE, ORANGE, RED, GREY]
for e, col in zip(epss, cols):
    ax[0].plot(sigmas, [table[f"{s}|{e}"]["ratio"] for s in sigmas], "o-", color=col, ms=3, label=f"ε = {e} m")
    ax[1].plot(sigmas, [table[f"{s}|{e}"]["v"] for s in sigmas], "o-", color=col, ms=3, label=f"ε = {e} m")
ax[0].axhline(1, color="k", lw=.6, ls="--")
for a_ in ax:
    a_.set_xscale("log"); a_.set_xticks(sigmas); a_.set_xticklabels([str(s) for s in sigmas]); a_.minorticks_off()
ax[0].set_xlabel("σ de localización (m)"); ax[0].set_ylabel("Clústeres / baches reales")
ax[0].set_title("(a) Sobre/sub-segmentación")
ax[1].set_xlabel("σ de localización (m)"); ax[1].set_ylabel("V-measure"); ax[1].set_title("(b) Calidad de agrupamiento")
ax[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_dbscan.png"); plt.close(fig)

json.dump(res, open(f"{OUT}/results.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(json.dumps(res, indent=1))
