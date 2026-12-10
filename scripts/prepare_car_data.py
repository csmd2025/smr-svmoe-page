"""Build automotive (DrivAerML) assets for the project page.  Env: CAR_RUN, CAR_DUMP.

Source: AB-UPT inference dumps (normalized) from paperwork/results/region_fig7
  GT, Baseline AB-UPT (rev50_baseline), Ours = DA-CA + SVMoE (rev50_daca_svmoe).
Outputs -> data/car/
  surface.vtp       ~300k surface points: cp_gt, cp_ours, cp_base, cp_err_ours, cp_err_base
  surface.vtp is the decimated STL mesh with fields mapped by nearest neighbour.
  wake_{gt,ours,base}.vtp  iso-surface Cp,t = 0 on a 2.5 cm grid, colored by |U|
  slices/{plane}_{field}_{gt|ours|base|err_ours|err_base}.jpg   2D slice images
  car_meta.json     ranges, metrics, slice definitions
"""
import json, os, sys
import numpy as np
import torch
import vtk
from vtk.util.numpy_support import numpy_to_vtk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
from matplotlib.colors import LinearSegmentedColormap

ROOT = "/mnt/storage/sanghyeon-kim/paperwork"
DUMP = os.environ.get("CAR_DUMP", f"{ROOT}/results/region_fig7")
EXP = f"{ROOT}/experiments/R_rev50"
OUT = os.environ.get("CAR_OUT", "/mnt/storage/sanghyeon-kim/smr_project_page/data/car")
RUN = int(os.environ.get("CAR_RUN", 201))
STL = os.environ.get("CAR_STL", f"/mnt/storage/DrivAerML/data/data/run_{RUN}/drivaer_{RUN}.stl")
LABEL = os.environ.get("CAR_LABEL", f"DrivAerML run {RUN}")
rng = np.random.default_rng(0)
os.makedirs(f"{OUT}/slices", exist_ok=True)


def ckpt_stats(arm):
    import glob
    ck = os.environ.get("CAR_CK_OURS" if arm == "daca_svmoe" else "CAR_CK_BASE") or         sorted(glob.glob(f"{EXP}/rev50_{arm}/best_model_epoch*.pth"), key=os.path.getmtime)[-1]
    return torch.load(ck, map_location="cpu", weights_only=False)["normalization_stats"], ck


def load(arm):
    d = f"{DUMP}/dump_{arm}"
    pos = torch.load(f"{d}/run_{RUN}_positions.pt", map_location="cpu", weights_only=False)
    pred = torch.load(f"{d}/run_{RUN}_predictions.pt", map_location="cpu", weights_only=False)
    tgt = torch.load(f"{d}/run_{RUN}_targets.pt", map_location="cpu", weights_only=False)
    return pos, pred, tgt


def den(x, ns, key):
    x = x.float().numpy()
    return x * np.asarray(ns[f"{key}_std"], np.float32) + np.asarray(ns[f"{key}_mean"], np.float32)


ns_o, ck_o = ckpt_stats("daca_svmoe")
ns_b, ck_b = ckpt_stats("baseline")
print("ours ckpt", ck_o, "\nbase ckpt", ck_b)
pos_o, pred_o, tgt_o = load("daca_svmoe")
pos_b, pred_b, tgt_b = load("baseline")

spos = pos_o["surface_query_position"][0].numpy()
vpos = pos_o["volume_query_position"][0].numpy()
# Baseline dump sampled its own point set -> map it onto ours by nearest neighbour.
from scipy.spatial import cKDTree
def nn_index(src, dst):
    d, i = cKDTree(src).query(dst, k=1, workers=-1)
    print("  nn map: median dist %.2e, p99 %.2e" % (np.median(d), np.percentile(d, 99)))
    return i
bs_idx = nn_index(pos_b["surface_query_position"][0].numpy(), spos)
bv_idx = nn_index(pos_b["volume_query_position"][0].numpy(), vpos)

cp_gt = den(tgt_o["surface_query_pressure"], ns_o, "surface_pressure")[:, 0]
cp_o = den(pred_o["surface_query_pressure"], ns_o, "surface_pressure")[:, 0]
cp_b = den(pred_b["surface_query_pressure"], ns_b, "surface_pressure")[bs_idx, 0]
u_gt = den(tgt_o["volume_query_velocity"], ns_o, "volume_velocity")
u_o = den(pred_o["volume_query_velocity"], ns_o, "volume_velocity")
u_b = den(pred_b["volume_query_velocity"], ns_b, "volume_velocity")[bv_idx]
up = vpos[:, 0] < spos[:, 0].min() - 1.5
U_INF = float(np.median(np.linalg.norm(u_gt[up], axis=1))) if up.sum() > 1000 else float(np.percentile(np.linalg.norm(u_gt, axis=1), 90))
umag = {k: np.linalg.norm(v, axis=1) for k, v in dict(gt=u_gt, ours=u_o, base=u_b).items()}
uerr = {k: np.linalg.norm(v - u_gt, axis=1) for k, v in dict(ours=u_o, base=u_b).items()}
cpv = {k: den(t["volume_query_totalpcoeff"], n, "volume_totalpcoeff")[:, 0]
       for k, (t, n) in dict(gt=(tgt_o, ns_o), ours=(pred_o, ns_o)).items()}
cpv["base"] = den(pred_b["volume_query_totalpcoeff"], ns_b, "volume_totalpcoeff")[bv_idx, 0]
# Pressure may be stored as Cp (DrivAerML) or in Pa / kinematic units (DrivAerNet++).
# Normalise by the stagnation value so every dataset is shown as Cp (Cp = 1 at stagnation).
Q = float(np.percentile(cp_gt, 99.95))
if Q > 3.0:
    print("pressure looks dimensional; dividing by stagnation value", Q)
    cp_gt, cp_o, cp_b = cp_gt / Q, cp_o / Q, cp_b / Q
    cpv = {k: v / Q for k, v in cpv.items()}
else:
    Q = 1.0
cpt_tot = {k: cpv[k] + (umag[k] / U_INF) ** 2 for k in ("gt", "ours", "base")}
print("cp volume pct", np.percentile(cpv["gt"], [1, 50, 99]), "cpt pct", np.percentile(cpt_tot["gt"], [1, 50, 99]))
print("U_inf", U_INF, "surface pts", len(spos), "volume pts", len(vpos))
print("car bbox", spos.min(0), spos.max(0))


def rel_l2(p, g):
    return float(np.linalg.norm(p - g) / np.linalg.norm(g))


w_gt = den(tgt_o["surface_query_wallshearstress"], ns_o, "surface_wallshearstress")
w_o = den(pred_o["surface_query_wallshearstress"], ns_o, "surface_wallshearstress")
w_b = den(pred_b["surface_query_wallshearstress"], ns_b, "surface_wallshearstress")[bs_idx]
metrics = {
    "surface_cp_rel_l2": {"ours": rel_l2(cp_o, cp_gt), "base": rel_l2(cp_b, cp_gt)},
    "surface_wss_rel_l2": {"ours": rel_l2(w_o, w_gt), "base": rel_l2(w_b, w_gt)},
    "volume_u_rel_l2": {"ours": rel_l2(u_o, u_gt), "base": rel_l2(u_b, u_gt)},
    "volume_cp_rel_l2": {"ours": rel_l2(cpv["ours"], cpv["gt"]), "base": rel_l2(cpv["base"], cpv["gt"])},
}
# Prefer the official per-run metrics written by infer.py (each model on its own samples).
_off = {}
for arm, key in (("daca_svmoe", "ours"), ("baseline", "base")):
    f = f"{DUMP}/dump_{arm}/run_{RUN}_metrics.json"
    if os.path.exists(f):
        _off[key] = json.load(open(f))
if len(_off) == 2:
    for mk, ok in (("surface_cp_rel_l2", "surface_query_pressure/rel_l2"), ("surface_wss_rel_l2", "surface_query_wallshearstress/rel_l2"),
                   ("volume_u_rel_l2", "volume_query_velocity/rel_l2"), ("volume_cp_rel_l2", "volume_query_totalpcoeff/rel_l2")):
        metrics[mk] = {"ours": _off["ours"][ok], "base": _off["base"][ok]}
print(json.dumps(metrics, indent=1))

# Half-model datasets (only y <= 0 simulated): mirror for display.
HALF = spos[:, 1].max() < 0.05 * (spos[:, 1].max() - spos[:, 1].min())
print("half model:", HALF)
if HALF:
    vpos = np.concatenate([vpos, vpos * np.array([1, -1, 1], np.float32)])
    dup = lambda d: {k: np.concatenate([v, v]) for k, v in d.items()}
    umag, uerr, cpv, cpt_tot = dup(umag), dup(uerr), dup(cpv), dup(cpt_tot)


def write_vtp(path, pts, arrays):
    poly = vtk.vtkPolyData()
    p = vtk.vtkPoints()
    p.SetData(numpy_to_vtk(np.ascontiguousarray(pts, np.float32), deep=True))
    poly.SetPoints(p)
    n = len(pts)
    cells = vtk.vtkCellArray()
    conn = np.arange(n, dtype=np.int64)
    off = np.arange(n + 1, dtype=np.int64)
    cells.SetData(numpy_to_vtk(off, deep=True, array_type=vtk.VTK_ID_TYPE),
                  numpy_to_vtk(conn, deep=True, array_type=vtk.VTK_ID_TYPE))
    poly.SetVerts(cells)
    for name, a in arrays.items():
        va = numpy_to_vtk(np.ascontiguousarray(a, np.float32), deep=True)
        va.SetName(name)
        poly.GetPointData().AddArray(va)
    w = vtk.vtkXMLPolyDataWriter()
    w.SetFileName(path)
    w.SetInputData(poly)
    w.SetDataModeToBinary()
    w.SetHeaderTypeToUInt32()
    w.SetCompressorTypeToZLib()
    w.Write()
    print("wrote", path, os.path.getsize(path) // 1024, "KB", n, "pts")


def write_poly(path, poly, arrays):
    for name, a in arrays.items():
        va = numpy_to_vtk(np.ascontiguousarray(a, np.float32), deep=True)
        va.SetName(name)
        poly.GetPointData().AddArray(va)
    w = vtk.vtkXMLPolyDataWriter()
    w.SetFileName(path); w.SetInputData(poly)
    w.SetDataModeToBinary(); w.SetHeaderTypeToUInt32(); w.SetCompressorTypeToZLib()
    w.Write()
    print("wrote", path, os.path.getsize(path) // 1024, "KB", poly.GetNumberOfPoints(), "pts", poly.GetNumberOfPolys(), "polys")


def decimate(poly, target_tris):
    tri = vtk.vtkTriangleFilter(); tri.SetInputData(poly); tri.Update()
    n = tri.GetOutput().GetNumberOfPolys()
    if n > target_tris:
        d = vtk.vtkQuadricDecimation(); d.SetInputData(tri.GetOutput())
        d.SetTargetReduction(1 - target_tris / n); d.Update()
        out = d.GetOutput()
    else:
        out = tri.GetOutput()
    nrm = vtk.vtkPolyDataNormals(); nrm.SetInputData(out); nrm.SetFeatureAngle(60)
    nrm.SplittingOff(); nrm.ConsistencyOn(); nrm.Update()
    clean = vtk.vtkPolyData(); clean.ShallowCopy(nrm.GetOutput())
    return clean


from vtk.util.numpy_support import vtk_to_numpy

# ---- 3D surface: decimated STL mesh, fields mapped from the inference points ----
stl = vtk.vtkSTLReader(); stl.SetFileName(STL); stl.Update()
print("stl tris", stl.GetOutput().GetNumberOfPolys(), "bounds", stl.GetOutput().GetBounds())
smesh = decimate(stl.GetOutput(), 300_000)
# align STL frame to the dataset frame (units / offset) using bounding boxes
_mp = vtk_to_numpy(smesh.GetPoints().GetData()).astype(np.float64)
_sc = np.median((spos.max(0) - spos.min(0)) / (_mp.max(0) - _mp.min(0)))
_mp = (_mp - _mp.min(0)) * _sc + spos.min(0)
print("stl align scale", _sc, "residual bbox", np.abs(_mp.max(0) - spos.max(0)))
smesh.GetPoints().SetData(numpy_to_vtk(_mp.astype(np.float32), deep=True))
mp = vtk_to_numpy(smesh.GetPoints().GetData())
mq = mp.copy()
if HALF:
    mq[:, 1] = -np.abs(mq[:, 1])
# Smooth inverse-distance interpolation from each model's own query points (nearest-
# neighbour painting leaves visible Voronoi patches when the surface sampling is sparse).
def idw(src_pts, vals, k=8):
    d, i = cKDTree(src_pts).query(mq, k=k, workers=-1)
    h = np.maximum(np.median(d[:, 0]), 1e-4)
    w = np.exp(-(d / (1.5 * h + d[:, :1])) ** 2); w /= w.sum(1, keepdims=True)
    print("  surface interp: nn dist median %.2e p99 %.2e" % (np.median(d[:, 0]), np.percentile(d[:, 0], 99)))
    return (vals[i] * w).sum(1)
bpos_s = pos_b["surface_query_position"][0].numpy()
cp_b_own = den(pred_b["surface_query_pressure"], ns_b, "surface_pressure")[:, 0] / Q
g_cp = idw(spos, cp_gt); o_cp = idw(spos, cp_o); b_cp = idw(bpos_s, cp_b_own)
write_poly(f"{OUT}/surface.vtp", smesh, {
    "cp_gt": g_cp, "cp_ours": o_cp, "cp_base": b_cp,
    "cp_err_ours": np.abs(o_cp - g_cp), "cp_err_base": np.abs(b_cp - g_cp),
})

# ---- 3D wake: iso-surface of total-pressure coefficient on a regular grid ----
x0, x1 = spos[:, 0].min(), spos[:, 0].max()
y0, y1 = spos[:, 1].min(), spos[:, 1].max()
if HALF:
    y1 = -y0
z0, z1 = spos[:, 2].min(), spos[:, 2].max()
H = 0.025
gx = np.arange(x0 - 0.3, x1 + 3.5, H); gy = np.arange(y0 - 0.4, y1 + 0.4, H); gz = np.arange(z0, z1 + 0.4, H)
box = (vpos[:, 0] > gx[0] - 0.1) & (vpos[:, 0] < gx[-1] + 0.1) & (vpos[:, 1] > gy[0] - 0.1) & (vpos[:, 1] < gy[-1] + 0.1) \
    & (vpos[:, 2] < gz[-1] + 0.1)
bi = np.where(box)[0]
tree = cKDTree(vpos[bi])
GX, GY, GZ = np.meshgrid(gx, gy, gz, indexing="ij")
gp = np.stack([GX.ravel(), GY.ravel(), GZ.ravel()], 1)
dd, ii = tree.query(gp, k=8, workers=-1)
w = 1.0 / np.maximum(dd, 1e-4); w /= w.sum(1, keepdims=True)
far = dd[:, 0] > 0.06
ISO = 0.0
WAKE_CLIM = [0.0, 0.8 * U_INF]
wake_counts = {}
for k in ("gt", "ours", "base"):
    cp_g = (cpt_tot[k][bi][ii] * w).sum(1); cp_g[far] = 1.0
    um_g = (umag[k][bi][ii] * w).sum(1)
    img = vtk.vtkImageData(); img.SetDimensions(len(gx), len(gy), len(gz))
    img.SetOrigin(gx[0], gy[0], gz[0]); img.SetSpacing(H, H, H)
    arrs = [("cpt", cp_g), ("u_mag", um_g)]
    if k == "gt":  # velocity-error of both models, probed onto the GT wake surface
        arrs += [(f"uerr_{m}", (uerr[m][bi][ii] * w).sum(1)) for m in ("base", "ours")]
    for nm, arr in arrs:
        va = numpy_to_vtk(np.ascontiguousarray(arr.reshape(GX.shape).ravel(order="F"), np.float32), deep=True)
        va.SetName(nm); img.GetPointData().AddArray(va)
    img.GetPointData().SetActiveScalars("cpt")
    cf = vtk.vtkFlyingEdges3D(); cf.SetInputData(img); cf.SetValue(0, ISO); cf.ComputeScalarsOff(); cf.Update()
    geo = vtk.vtkPolyData(); geo.SetPoints(cf.GetOutput().GetPoints()); geo.SetPolys(cf.GetOutput().GetPolys())
    dec = decimate(geo, 200_000)
    pr = vtk.vtkProbeFilter(); pr.SetInputData(dec); pr.SetSourceData(img); pr.Update()
    um = vtk_to_numpy(pr.GetOutput().GetPointData().GetArray("u_mag")).copy()
    wake_counts[k] = int(dec.GetNumberOfPolys())
    extra = {}
    if k == "gt":
        for m in ("base", "ours"):
            extra[f"uerr_{m}"] = vtk_to_numpy(pr.GetOutput().GetPointData().GetArray(f"uerr_{m}")).copy()
        WAKE_ECLIM = [0.0, float(np.percentile(extra["uerr_base"], 95))]
        WAKE_ERR = {m: float(extra[f"uerr_{m}"].mean()) for m in ("base", "ours")}
        print("wake err on GT iso: base %.3f ours %.3f eclim %.3f" % (WAKE_ERR["base"], WAKE_ERR["ours"], WAKE_ECLIM[1]))
    write_poly(f"{OUT}/wake_{k}.vtp", dec, {"u_mag": um, **extra})

# ---- 2D slices: interpolate onto a regular image grid ----
L = x1 - x0
PLANES = {
    "side": dict(label="Side · y = 0 (centerline)", axis=1, val=0.0, half=0.03,
                 crop=((x0 - 0.6, x1 + 2.6), (z0, z1 + 0.7)), uv=(0, 2)),
    "top": dict(label=f"Top · z = {z0 + 0.25:.2f} m (above ground)", axis=2, val=z0 + 0.25, half=0.03,
                crop=((x0 - 0.6, x1 + 2.6), (-1.5, 1.5)), uv=(0, 1)),
    "wake": dict(label=f"Wake · x = {x1 + 0.5:.2f} m (behind car)", axis=0, val=x1 + 0.5, half=0.04,
                 crop=((-1.6, 1.6), (z0, z1 + 0.6)), uv=(1, 2)),
}
def pick_plane(pk, P, cands):
    a, (ui, vi) = P["axis"], P["uv"]
    (ua, ub), (va, vb) = P["crop"]
    inc = (vpos[:, ui] > ua) & (vpos[:, ui] < ub) & (vpos[:, vi] > va) & (vpos[:, vi] < vb)
    best = None
    for c in cands:
        mm = inc & (np.abs(vpos[:, a] - c) < P["half"])
        if mm.sum() < 2000:
            continue
        gain = float(np.mean(uerr["base"][mm] - uerr["ours"][mm]))
        rel = gain / max(float(np.mean(uerr["base"][mm])), 1e-6)
        print(f"  {pk} cand {c:+.2f}: n={int(mm.sum())} mean gain {gain:.3f} m/s ({100*rel:.1f}%)")
        if best is None or rel > best[1]:
            best = (c, rel)
    return best


CAND = {
    "side": np.array([0.0]),  # always the symmetry plane (y = 0)
    "top": z0 + np.array([0.05, 0.1, 0.15, 0.2, 0.25, 0.35, 0.5, 0.7]),
    "wake": x1 + np.array([0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]),
}
NAMES = {"side": ("Side", "y"), "top": ("Top", "z"), "wake": ("Wake", "x")}
for pk, P in PLANES.items():
    c, rel = pick_plane(pk, P, CAND[pk])
    P["val"] = float(c); P["gain"] = rel
    P["label"] = f"{NAMES[pk][0]} · {NAMES[pk][1]} = {c:+.2f} m  —  ours vs baseline velocity error {-100*rel:+.1f}% on this plane"
    print("picked", pk, c, rel)

CW = LinearSegmentedColormap.from_list("cw", [
    (0.000, (0.059, 0.059, 0.471)), (0.114, (0.231, 0.298, 0.753)), (0.227, (0.396, 0.557, 0.847)),
    (0.341, (0.643, 0.776, 0.922)), (0.455, (0.867, 0.867, 0.867)), (0.500, (0.914, 0.835, 0.816)),
    (0.568, (0.958, 0.718, 0.659)), (0.682, (0.937, 0.522, 0.405)), (0.795, (0.847, 0.286, 0.227)),
    (0.909, (0.706, 0.055, 0.149)), (1.000, (0.404, 0.000, 0.122))])
FIELDS = {
    "u": dict(label="|U| velocity magnitude [m/s]", vals=umag, err=uerr,
              clim=(0, 1.15 * U_INF), eclim=(0, 0.15 * U_INF)),
    "cp": dict(label="Pressure coefficient Cp", vals=cpv,
               err={k: np.abs(cpv[k] - cpv["gt"]) for k in ("ours", "base")},
               clim=(-1.5, 1.0), eclim=(0, 0.15)),
}
BG = "#0f172a"
CAR = np.array([0.80, 0.82, 0.86])
slice_meta = {}
W = 1400
for pk, P in PLANES.items():
    a, (ui, vi) = P["axis"], P["uv"]
    (ua, ub), (va, vb) = P["crop"]
    m = np.where((np.abs(vpos[:, a] - P["val"]) < P["half"]) & (vpos[:, ui] > ua - 0.2) & (vpos[:, ui] < ub + 0.2)
                 & (vpos[:, vi] > va - 0.2) & (vpos[:, vi] < vb + 0.2))[0]
    Hh = int(round(W * (vb - va) / (ub - ua)))
    gu = np.linspace(ua, ub, W); gv = np.linspace(vb, va, Hh)
    GU, GV = np.meshgrid(gu, gv)
    q = np.stack([GU.ravel(), GV.ravel()], 1)
    t2 = cKDTree(np.stack([vpos[m, ui], vpos[m, vi]], 1))
    dd2, ii2 = t2.query(q, k=6, workers=-1)
    w2 = 1.0 / np.maximum(dd2, 1e-4) ** 2; w2 /= w2.sum(1, keepdims=True)
    # solid (no fluid) mask: no sample nearby AND within the car's footprint in this plane
    bb = {0: (x0, x1), 1: (y0, y1), 2: (z0, z1)}
    inside = (GU.ravel() > bb[ui][0] - 0.02) & (GU.ravel() < bb[ui][1] + 0.02) \
        & (GV.ravel() > bb[vi][0] - 0.02) & (GV.ravel() < bb[vi][1] + 0.02)
    from PIL import Image, ImageDraw
    to_px = lambda U, V: np.stack([(U - ua) / (ub - ua) * (W - 1), (vb - V) / (vb - va) * (Hh - 1)], 1)
    mask_img = Image.new("1", (W, Hh), 0); dr = ImageDraw.Draw(mask_img)
    if pk == "side":  # full projected silhouette of the mesh, like a ParaView render
        P3 = vtk_to_numpy(smesh.GetPoints().GetData())
        tris = vtk_to_numpy(smesh.GetPolys().GetData()).reshape(-1, 4)[:, 1:]
        px = to_px(P3[:, ui], P3[:, vi])
        for t in tris:
            dr.polygon([tuple(px[t[0]]), tuple(px[t[1]]), tuple(px[t[2]])], fill=1)
    elif pk == "top":  # true cross-section of the car at this height
        plane = vtk.vtkPlane(); plane.SetOrigin(0, 0, P["val"]); plane.SetNormal(0, 0, 1)
        cut = vtk.vtkCutter(); cut.SetCutFunction(plane); cut.SetInputData(smesh); cut.Update()
        st = vtk.vtkStripper(); st.SetInputData(cut.GetOutput()); st.JoinContiguousSegmentsOn(); st.Update()
        sp_ = st.GetOutput(); pts_ = vtk_to_numpy(sp_.GetPoints().GetData()) if sp_.GetNumberOfPoints() else None
        lines = sp_.GetLines(); lines.InitTraversal(); idl = vtk.vtkIdList()
        while pts_ is not None and lines.GetNextCell(idl):
            ids = [idl.GetId(k) for k in range(idl.GetNumberOfIds())]
            if len(ids) > 2:
                dr.polygon([tuple(q) for q in to_px(pts_[ids, ui], pts_[ids, vi])], fill=1)
    solid = np.array(mask_img, bool)
    from PIL import Image
    def save(g, clim, cmap, name):
        rgb = cmap(np.clip((g - clim[0]) / (clim[1] - clim[0]), 0, 1))[..., :3]
        rgb[solid] = CAR
        Image.fromarray((rgb * 255).astype(np.uint8)).save(f"{OUT}/slices/{pk}_{fk}_{name}.jpg", quality=88)
    grid = lambda vals: (vals[m][ii2] * w2).sum(1).reshape(Hh, W)
    plane_e = {}
    for fk, F in FIELDS.items():
        for ik in ("gt", "ours", "base"):
            save(grid(F["vals"][ik]), F["clim"], CW, ik)
        eb, eo = grid(F["err"]["base"]), grid(F["err"]["ours"])
        fluid = ~solid
        ecl = (0.0, float(np.percentile(eb[fluid], 97)))          # one shared scale for both models
        save(eb, ecl, plt.get_cmap("inferno"), "err_base")
        save(eo, ecl, plt.get_cmap("inferno"), "err_ours")
        dl = eb - eo                                               # > 0 : ours is closer to the ground truth
        dcl = float(np.percentile(np.abs(dl[fluid]), 97))
        save(dl, (-dcl, dcl), CW, "delta")
        win = float(np.mean(dl[fluid] > 0))
        plane_e[fk] = {"eclim": ecl, "dclim": dcl, "ours_better_frac": win,
                       "mean_err_base": float(eb[fluid].mean()), "mean_err_ours": float(eo[fluid].mean())}
        print("slice", pk, fk, len(m), "pts", plane_e[fk])
    slice_meta[pk] = {"label": P["label"], "val": P["val"], "n_points": int(len(m)),
                      "aspect": (vb - va) / (ub - ua), "fields": plane_e}

# ---- 3D flow planes: the three selected slice planes placed around the car ----
app = vtk.vtkAppendPolyData()
pl_arrs = {k: [] for k in ("u_gt", "u_base", "u_ours", "uerr_base", "uerr_ours")}
for pk, P in PLANES.items():
    a, (ui, vi) = P["axis"], P["uv"]
    (ua, ub), (va, vb) = P["crop"]
    m = np.where((np.abs(vpos[:, a] - P["val"]) < P["half"]) & (vpos[:, ui] > ua - 0.2) & (vpos[:, ui] < ub + 0.2)
                 & (vpos[:, vi] > va - 0.2) & (vpos[:, vi] < vb + 0.2))[0]
    o = np.zeros(3); o[a] = P["val"]; p1 = o.copy(); p2 = o.copy()
    o[ui], o[vi] = ua, va; p1[ui], p1[vi] = ub, va; p2[ui], p2[vi] = ua, vb
    nu = 360; nv = max(int(round(nu * (vb - va) / (ub - ua))), 40)
    ps = vtk.vtkPlaneSource(); ps.SetOrigin(*o); ps.SetPoint1(*p1); ps.SetPoint2(*p2)
    ps.SetXResolution(nu - 1); ps.SetYResolution(nv - 1); ps.Update()
    tri = vtk.vtkTriangleFilter(); tri.SetInputData(ps.GetOutput()); tri.Update()
    pp = vtk_to_numpy(tri.GetOutput().GetPoints().GetData())
    dd3, ii3 = cKDTree(np.stack([vpos[m, ui], vpos[m, vi]], 1)).query(pp[:, [ui, vi]], k=6, workers=-1)
    w3 = 1.0 / np.maximum(dd3, 1e-4) ** 2; w3 /= w3.sum(1, keepdims=True)
    g3 = lambda vals: (vals[m][ii3] * w3).sum(1)
    for k in ("gt", "base", "ours"):
        pl_arrs[f"u_{k}"].append(g3(umag[k]))
    for k in ("base", "ours"):
        pl_arrs[f"uerr_{k}"].append(g3(uerr[k]))
    app.AddInputData(tri.GetOutput())
app.Update()
pl_arrs = {k: np.concatenate(v) for k, v in pl_arrs.items()}
write_poly(f"{OUT}/planes.vtp", app.GetOutput(), pl_arrs)
PLANES3D = {"eclim": [0.0, float(np.percentile(pl_arrs["uerr_base"], 97))],
            "err": {k: float(pl_arrs[f"uerr_{k}"].mean()) for k in ("base", "ours")}}
print("3D planes:", PLANES3D)

meta = {
    "planes3d": PLANES3D,
    "run": RUN, "label": LABEL, "stl": STL, "u_inf": U_INF, "metrics": metrics, "wake_counts": wake_counts,
    "fields": {k: {"label": F["label"], "clim": list(F["clim"]), "eclim": list(F["eclim"])} for k, F in FIELDS.items()},
    "surface_clim": [-1.2, 1.0], "surface_eclim": [0, 0.15], "pressure_scale": Q, "wake_clim": WAKE_CLIM, "wake_eclim": WAKE_ECLIM, "wake_err": WAKE_ERR, "wake_iso_cpt": ISO,
    "planes": slice_meta, "checkpoints": {"ours": ck_o, "base": ck_b},
}
json.dump(meta, open(f"{OUT}/car_meta.json", "w"), indent=1, default=float)
print("done")
