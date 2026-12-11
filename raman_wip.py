#!/usr/bin/env python3
"""
raman_wip.py
Graphene Raman analysis directly from WITec Project files (.wip, WIT_PR06).

What it does
  1. Reads the binary .wip tag tree (no WITec software needed): single spectra,
     large-area scans, video images and stitches, with stage coordinates.
  2. Works out the measurement order (image then spectrum, or spectrum then image)
     from the object numbers and stage positions, and pairs every spectrum with
     the video image of the same spot.
  3. Per spectrum: cosmic-spike removal, arPLS baseline, Lorentzian fits of
     Si (520), D (~1350), G (~1580, with optional D' ~1620) and 2D (~2690).
     Reports position, FWHM, height, area, SNR and fit errors.
  4. Derived quantities: I2D/IG, ID/IG, Si-calibrated positions, layer hint,
     strain and hole doping from the G vs 2D correlation (reference point for 532 nm from
     Gebeyehu et al. 2024; slopes and conversion factors from Lee et al. 2012),
     defect metrics La and LD (Cancado et al.).
  5. Outputs: PDF report (overview, per-spectrum pages, heat maps, G-2D plot),
     Excel workbook with every number, and PNG figures.

Usage
  python raman_wip.py file1.wip file2.wip -o results
  python raman_wip.py file.wip -o results --no-maps        (singles only)

Requires: numpy, scipy, matplotlib, pandas, openpyxl

Developed by Yazan Sarhan, Technion (yazan.sarhan@campus.technion.ac.il)
"""
import argparse
import mmap
import os
import re
import struct
import sys
import warnings

import numpy as np
from scipy import sparse
from scipy.optimize import curve_fit
from scipy.sparse.linalg import spsolve

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle, Circle
from matplotlib.colors import ListedColormap
import pandas as pd

warnings.filterwarnings("ignore")

# ============================================================================
# CONFIGURATION (edit here)
# ============================================================================
CFG = dict(
    fit_range=(150.0, 3300.0),      # cm-1 range used for baseline and fits
    arpls_lambda=1e5,               # baseline stiffness (bigger = stiffer)
    spike_threshold=10.0,           # spike = point > N*noise above both neighbours
    snr_min=5.0,                    # band counts as detected if height > snr_min*noise
    snr_weak=3.0,                   # 3..5 sigma: "weak" if also significant by F-test
    weak_p_max=1e-4,                # F-test p-value (peak vs flat) needed for a weak band
    noise_window=(1750.0, 2300.0),  # quiet region used to estimate noise
    # band: (window_lo, window_hi, (fwhm_min, fwhm_max))
    bands={
        "Si": (490.0, 550.0, (2.0, 30.0)),
        "D":  (1290.0, 1410.0, (8.0, 120.0)),
        "G":  (1530.0, 1650.0, (6.0, 80.0)),
        "2D": (2600.0, 2800.0, (15.0, 140.0)),
    },
    si_reference=520.7,             # true Si position used for calibration
    # Strain / doping. Reference point (no strain, no doping) for 532 nm excitation from
    # Gebeyehu et al., Adv. Mater. 36, 2404590 (2024): G 1581.6, 2D 2668.9 cm-1 (2D corrected for its
    # laser dispersion). Slopes and conversion factors from Lee et al., Nat. Commun. 3, 1024 (2012).
    wG0=1581.6, w2D0=2668.9,
    slope_strain=2.2,               # d(w2D)/d(wG) for strain
    slope_doping=0.7,               # d(w2D)/d(wG) for hole doping
    dwG_dstrain=-69.1,              # cm-1 per % biaxial strain (G band)
    dwG_dn=1.04e-12,                # cm-1 per (holes/cm2) (G band)
    # layer hint thresholds (heuristic; 2D FWHM includes instrument broadening)
    mono_fwhm2d_max=40.0, mono_ratio_min=1.2,
    l2_fwhm2d_max=62.0,             # 2D FWHM 40..62 -> 2L
    l3_fwhm2d_max=74.0,             # 62..74 -> 3L, above -> 4L+
    graphitic_ratio_max=0.15,       # I2D/IG below this -> 4L+ (thick)
    twisted_2d_min=2686.0,
    twisted_g_max=1588.0,           # twisted needs an un-shifted G (a doped 1L shifts G up)
    doped_mono_ratio_min=0.7,       # narrow 2D with I2D/IG 0.7..1.2 = doped monolayer
    low_signal_frac=0.5,            # Si height below this fraction of the file median -> flag
    overview_min_fov=200.0,         # images wider than this (um) are stitches
    centered_tol=6.0,               # um: image counts as "taken for" a spot within this
)


import re as _re


def tex(s):
    """Turn plain display text into matplotlib mathtext: units, powers of ten, ratios.
    Text already inside $...$ is left alone."""
    if not isinstance(s, str) or not s:
        return s
    parts = s.split("$")
    for i in range(0, len(parts), 2):          # even parts are outside math
        p = parts[i]
        p = _re.sub(r"(\d+(?:\.\d+)?|\))\s*x\s*1e(\d+)", r"\1$\\times10^{\2}$", p)
        p = _re.sub(r"\b(\d+(?:\.\d+)?)e([+-]?)0*(\d+)\b",
                    lambda m: (f"${m.group(1)}\\times10^{{{'-' if m.group(2) == '-' else ''}{m.group(3)}}}$"
                               if m.group(1) not in ("1",) else
                               f"$10^{{{'-' if m.group(2) == '-' else ''}{m.group(3)}}}$"), p)
        p = p.replace("cm-1", "cm$^{-1}$").replace("cm-2", "cm$^{-2}$").replace("holes/cm2", "holes/cm$^{2}$")
        p = p.replace("I2D / IG", "$I_{2D}/I_G$").replace("ID / IG", "$I_D/I_G$")
        p = p.replace("I2D/IG", "$I_{2D}/I_G$").replace("ID/IG", "$I_D/I_G$").replace("A2D/AG", "$A_{2D}/A_G$")
        p = p.replace("+/-", "$\\pm$").replace("(um)", "(µm)").replace(" um ", " µm ")
        p = _re.sub(r" um([,.)])", r" µm\1", p)
        parts[i] = p
    out = "$".join(parts)
    return out.replace("$$", "")


# ============================================================================
# 1. WIP READER
# ============================================================================
_SCALAR = {2: "<f8", 3: "<f4", 4: "<i8", 5: "<i4", 6: "<u2", 7: "<u1", 8: "?"}
_DATATYPE = {1: "<i8", 2: "<i4", 3: "<i2", 4: "<i1", 5: "<u4", 6: "<u2",
             7: "<u1", 8: "?", 9: "<f4", 10: "<f8"}


class Tag:
    __slots__ = ("name", "typ", "start", "end", "buf", "children")

    def __init__(self, name, typ, start, end, buf):
        self.name, self.typ, self.start, self.end, self.buf = name, typ, start, end, buf
        self.children = []

    def __getitem__(self, key):
        for c in self.children:
            if c.name == key:
                return c
        raise KeyError(key)

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def val(self):
        b = self.buf
        if self.typ == 9:
            out, p = [], self.start
            while p < self.end:
                n = struct.unpack_from("<i", b, p)[0]
                out.append(b[p + 4:p + 4 + n].decode("latin1"))
                p += 4 + n
            return out[0] if len(out) == 1 else out
        if self.typ in _SCALAR:
            dt = np.dtype(_SCALAR[self.typ])
            a = np.frombuffer(b, dtype=dt, count=(self.end - self.start) // dt.itemsize,
                              offset=self.start)
            return a[0] if a.size == 1 else a
        return None

    def array(self, dtype):
        dt = np.dtype(dtype)
        return np.frombuffer(self.buf, dtype=dt, count=(self.end - self.start) // dt.itemsize,
                             offset=self.start)


def _parse(buf, p, end):
    tags = []
    while p < end:
        n = struct.unpack_from("<i", buf, p)[0]; p += 4
        name = buf[p:p + n].decode("latin1"); p += n
        typ = struct.unpack_from("<i", buf, p)[0]; p += 4
        st, en = struct.unpack_from("<qq", buf, p); p += 16
        t = Tag(name, typ, st, en, buf)
        if typ == 0:
            t.children = _parse(buf, st, en)
        tags.append(t)
        p = en
    return tags


class WipObj:
    def __init__(self, wip, oid, cls, node):
        self.wip, self.id, self.cls, self.node = wip, oid, cls, node
        td = node["TData"]
        self.caption = td["Caption"].val()
        self.time = td["CreationOrChangeLocalTime"].val()
        self.body = node.get(cls)

    @property
    def tf_id(self):
        for k in ("SpaceTransformationID", "PositionTransformationID"):
            t = self.body.get(k) if self.body else None
            if t is not None:
                return int(t.val())
        return None

    @property
    def seq(self):
        """WITec running number (e.g. 23 from 'Spectrum--023'), survives renaming via the transformation caption."""
        for cap in (self.caption, self.wip.objects[self.tf_id].caption if self.tf_id in self.wip.objects else ""):
            m = re.search(r"--(\d{3})--?", cap + "-")
            if m:
                return int(m.group(1))
        return 10_000 + self.id

    @property
    def is_default_name(self):
        return bool(re.match(r"^(Spectrum|Video Image|Video Stitch|Scan)", self.caption))


class WipFile:
    def __init__(self, path):
        self.path = path
        self.name = os.path.splitext(os.path.basename(path))[0]
        f = open(path, "rb")
        self.buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        if self.buf[:8] not in (b"WIT_PR06", b"WIT_PRCT"):
            raise ValueError(f"{path}: not a WITec project file")
        root = _parse(self.buf, 8, len(self.buf))[0]
        data = root["Data"].children
        names = {t.name: t for t in data}
        self.objects = {}
        for t in data:
            if t.name.startswith("DataClassName "):
                k = t.name.split(" ", 1)[1]
                node = names.get(f"Data {k}")
                if node is None:
                    continue
                oid = int(node["TData"]["ID"].val())
                self.objects[oid] = WipObj(self, oid, t.val(), node)
        self.excitation = 532.0
        for o in self.objects.values():
            if o.cls == "TDSpectralInterpretation":
                self.excitation = float(o.node["TDSpectralInterpretation"]["ExcitationWaveLength"].val())
                break

    # ---- geometry --------------------------------------------------------
    def transform(self, tid):
        v = self.objects[tid].node["TDSpaceTransformation"]["ViewPort3D"]
        mo = v["ModelOrigin"].val().astype(float)
        wo = v["WorldOrigin"].val().astype(float)
        M = v["Rotation"].val().reshape(3, 3) @ v["Scale"].val().reshape(3, 3)
        return mo, wo, M

    def to_world(self, tid, px):
        mo, wo, M = self.transform(tid)
        px = np.atleast_2d(np.asarray(px, float))
        if px.shape[1] == 2:
            px = np.c_[px, np.zeros(len(px))]
        return (wo + (px - mo) @ M.T)[:, :2]

    def to_pixel(self, tid, w):
        mo, wo, M = self.transform(tid)
        w = np.atleast_2d(np.asarray(w, float))
        if w.shape[1] == 2:
            w = np.c_[w, np.full(len(w), wo[2])]
        return ((w - wo) @ np.linalg.inv(M).T + mo)[:, :2]

    # ---- data ------------------------------------------------------------
    def graphs(self):
        return [o for o in self.objects.values() if o.cls == "TDGraph"]

    def bitmaps(self):
        return [o for o in self.objects.values() if o.cls == "TDBitmap"]

    def graph_data(self, o):
        g = o.body
        sx, sy, n = int(g["SizeX"].val()), int(g["SizeY"].val()), int(g["SizeGraph"].val())
        gd = g["GraphData"]
        dt = _DATATYPE[int(gd["DataType"].val())]
        raw = np.frombuffer(gd["Data"].array("<u1").tobytes(), dtype=dt).astype(float)
        if raw.size != sx * sy * n:
            raise ValueError(f"{o.caption}: unexpected data size")
        data = raw.reshape(sy, sx, n)          # X runs fastest in the file
        shift = self.raman_axis(o, n)
        return data, shift

    def raman_axis(self, o, n):
        g = o.body
        st = self.objects[int(g["XTransformationID"].val())].node["TDSpectralTransformation"]
        typ = int(st["SpectralTransformationType"].val())
        px = np.arange(n, dtype=float)
        if typ == 2:
            P = st["FreePolynom"].val()
            lam = sum(c * px ** j for j, c in enumerate(P))
        elif typ == 0:
            P = st["Polynom"].val()
            lam = sum(c * px ** j for j, c in enumerate(P))
        else:
            raise NotImplementedError(f"spectral transformation type {typ} not implemented")
        exc = 532.0
        xi = self.objects.get(int(g["XInterpretationID"].val()))
        if xi is not None and xi.node.get("TDSpectralInterpretation") is not None:
            exc = float(xi.node["TDSpectralInterpretation"]["ExcitationWaveLength"].val())
        self.excitation = exc
        return 1e7 / exc - 1e7 / lam

    def bitmap_rgb(self, o, step=1):
        b = o.body
        sx, sy = int(b["SizeX"].val()), int(b["SizeY"].val())
        a = b["BitmapData"]["Data"].array("<u1").reshape(sy, sx, 4)
        return a[::step, ::step, [2, 1, 0]]      # stored as BGRA

    def size(self, o):
        return int(o.body["SizeX"].val()), int(o.body["SizeY"].val())

    def footprint(self, o):
        """world-coordinate rectangle (xmin, xmax, ymin, ymax) covered by an image or scan"""
        sx, sy = self.size(o)
        if o.cls == "TDBitmap":
            c = self.to_world(o.tf_id, [[0, 0], [sx, sy]])
        else:
            c = self.to_world(o.tf_id, [[-0.5, -0.5], [sx - 0.5, sy - 0.5]])
        return c[:, 0].min(), c[:, 0].max(), c[:, 1].min(), c[:, 1].max()


# ============================================================================
# 2. PREPROCESSING AND FITTING
# ============================================================================
def arpls(y, lam=1e5, ratio=1e-4, niter=60):
    """Asymmetrically reweighted penalized least squares baseline (Baek et al. 2015)."""
    N = len(y)
    D = sparse.diags([1.0, -2.0, 1.0], [0, -1, -2], shape=(N, N - 2))
    H = lam * D.dot(D.T)
    w = np.ones(N)
    z = y
    for _ in range(niter):
        W = sparse.spdiags(w, 0, N, N)
        z = spsolve(sparse.csc_matrix(W + H), w * y)
        d = y - z
        dn = d[d < 0]
        if dn.size < 2:
            break
        m, s = dn.mean(), dn.std() + 1e-12
        wt = 1.0 / (1.0 + np.exp(np.clip(2 * (d - (2 * s - m)) / s, -50, 50)))
        if np.linalg.norm(w - wt) / np.linalg.norm(w) < ratio:
            break
        w = wt
    return z


def despike(y, x, thr, protect=((490.0, 550.0),)):
    """Remove 1-2 pixel cosmic spikes. Raman bands here are >= 3 pixels wide, Si is protected."""
    y2 = y.copy()
    d = np.diff(y)
    noise = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2) + 1e-9
    n = 0
    for w in (1, 2):
        for i in range(2, len(y) - 1 - w):
            if any(a < x[i] < b for a, b in protect):
                continue
            seg = y2[i:i + w]
            l, r = y2[i - 1], y2[i + w]
            if seg.min() - max(l, r) > thr * noise and abs(l - r) < 0.3 * (seg.min() - min(l, r)):
                y2[i:i + w] = np.linspace(l, r, w + 2)[1:-1]
                n += 1
    return y2, n


def lorentz(x, A, x0, w, c):
    return A / (1.0 + ((x - x0) / (w / 2.0)) ** 2) + c


def lorentz2(x, A1, x1, w1, A2, x2, w2, c):
    return lorentz(x, A1, x1, w1, 0) + lorentz(x, A2, x2, w2, 0) + c


def noise_level(x, yc):
    lo, hi = CFG["noise_window"]
    m = (x > lo) & (x < hi)
    r = yc[m] - np.polyval(np.polyfit(x[m], yc[m], 1), x[m])
    return 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9


def fit_band(x, yc, band, noise):
    lo, hi, (wmin, wmax) = CFG["bands"][band]
    m = (x >= lo) & (x <= hi)
    xx, yy = x[m], yc[m]
    i = int(np.argmax(yy))
    w0 = 8.0 if band == "Si" else (wmin + wmax) / 4
    empty = dict(ok=False, weak=False, A=np.nan, x0=np.nan, w=np.nan, area=np.nan, snr=np.nan,
                 eA=np.nan, ex0=np.nan, ew=np.nan, c=0.0, model="none")
    try:
        p, cv = curve_fit(lorentz, xx, yy, p0=[max(yy[i], noise), xx[i], w0, 0.0],
                          bounds=([0, lo + 5, wmin, -np.inf], [np.inf, hi - 5, wmax, np.inf]),
                          maxfev=5000)
        e = np.sqrt(np.diag(cv))
    except Exception:
        return empty
    ok = bool(p[0] > CFG["snr_min"] * noise and np.all(np.isfinite(e)) and e[1] < 10)
    weak = False
    if not ok and p[0] > CFG["snr_weak"] * noise and np.all(np.isfinite(e)) and e[1] < 10:
        from scipy import stats
        n = len(xx)
        rss1 = np.sum((yy - lorentz(xx, *p)) ** 2)
        rss0 = np.sum((yy - yy.mean()) ** 2)
        F = ((rss0 - rss1) / 3) / (rss1 / (n - 4))
        pval = 1 - stats.f.cdf(F, 3, n - 4)
        if pval < CFG["weak_p_max"]:
            ok = weak = True
    r = dict(ok=ok, weak=weak, A=p[0], x0=p[1], w=p[2], c=p[3], eA=e[0], ex0=e[1], ew=e[2],
             snr=p[0] / noise, area=np.pi * p[0] * p[2] / 2, model="1L")
    if not ok:
        r.update(A=np.nan, x0=np.nan, w=np.nan, area=np.nan)
        r["snr"] = p[0] / noise
        return r
    # G band: add D' (~1620) only if it clearly improves the fit (BIC)
    if band == "G" and not weak:
        try:
            q, cq = curve_fit(lorentz2, xx, yy, p0=[p[0], p[1], p[2], 0.2 * p[0], 1620, 10, 0],
                              bounds=([0, 1560, wmin, 0, 1610, wmin, -np.inf],
                                      [np.inf, 1605, wmax, np.inf, 1635, 40, np.inf]), maxfev=8000)
            n = len(xx)
            rss1 = np.sum((yy - lorentz(xx, *p)) ** 2)
            rss2 = np.sum((yy - lorentz2(xx, *q)) ** 2)
            bic1 = n * np.log(rss1 / n) + 4 * np.log(n)
            bic2 = n * np.log(rss2 / n) + 7 * np.log(n)
            if q[3] > CFG["snr_min"] * noise and bic2 < bic1 - 10 and abs(q[4] - q[1]) > 15:
                eq = np.sqrt(np.diag(cq))
                r.update(A=q[0], x0=q[1], w=q[2], c=q[6], eA=eq[0], ex0=eq[1], ew=eq[2],
                         snr=q[0] / noise, area=np.pi * q[0] * q[2] / 2, model="G+D'",
                         Dp=dict(A=q[3], x0=q[4], w=q[5], area=np.pi * q[3] * q[5] / 2, ex0=eq[4]))
        except Exception:
            pass
    return r


def process_spectrum(shift, y):
    lo, hi = CFG["fit_range"]
    m = (shift > lo) & (shift < hi)
    x, ys = shift[m], y[m]
    ys, nsp = despike(ys, x, CFG["spike_threshold"])
    base = arpls(ys, CFG["arpls_lambda"])
    yc = ys - base
    noise = noise_level(x, yc)
    fits = {b: fit_band(x, yc, b, noise) for b in CFG["bands"]}
    return dict(x=x, y=ys, base=base, yc=yc, noise=noise, fits=fits, nspikes=nsp)


# ============================================================================
# 3. DERIVED PHYSICAL QUANTITIES
# ============================================================================
def halfmax_width(x, y, fit):
    """Model-free FWHM: find the data maximum near the fitted centre, take half of it above the fitted
    offset, and linearly interpolate where the data cross that level on each side. Returns (dx, (xl, xr, level))."""
    if not fit.get("ok"):
        return np.nan, None
    m = (x > fit["x0"] - 1.5 * fit["w"] - 10) & (x < fit["x0"] + 1.5 * fit["w"] + 10)
    idx = np.where(m)[0]
    if idx.size < 3:
        return np.nan, None
    ip = idx[np.argmax(y[idx])]
    level = fit["c"] + (y[ip] - fit["c"]) / 2
    i = ip
    while i > 0 and y[i] > level:
        i -= 1
    if i == 0:
        return np.nan, None
    xl = x[i] + (level - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i])
    j = ip
    while j < len(y) - 1 and y[j] > level:
        j += 1
    if j == len(y) - 1:
        return np.nan, None
    xr = x[j - 1] + (level - y[j - 1]) * (x[j] - x[j - 1]) / (y[j] - y[j - 1])
    return xr - xl, (xl, xr, level)


def strain_doping(wG, w2D):
    """Vector decomposition in the (wG, w2D) plane. Returns (strain %, hole density cm-2, dG_strain, dG_doping)."""
    dG = wG - CFG["wG0"]
    d2 = w2D - CFG["w2D0"]
    a = (d2 - CFG["slope_doping"] * dG) / (CFG["slope_strain"] - CFG["slope_doping"])
    b = dG - a
    return a / CFG["dwG_dstrain"], b / CFG["dwG_dn"], a, b


def is_twisted(f2D, ratio, fG, pos2d_cal, cal):
    """large-angle twisted bilayer: single narrow, strong, blue-shifted 2D with un-shifted G"""
    if not (fG["ok"] and f2D["ok"]):
        return False
    gcal = fG["x0"] + cal
    return bool(f2D["w"] < CFG["mono_fwhm2d_max"] and ratio > CFG["mono_ratio_min"]
                and np.isfinite(pos2d_cal) and pos2d_cal > CFG["twisted_2d_min"] and gcal < CFG["twisted_g_max"])


def layer_hint(f2D, ratio, fG, pos2d_cal=np.nan, cal=0.0):
    """Layer number from the 2D band (Ferrari et al. 2006 style, thresholds include instrument broadening).
    1L: 2D FWHM < 40 and I2D/IG > 0.7 | 2L: 40-62 (or twisted) | 3L: 62-74 | 4L+: > 74 or I2D/IG < 0.15"""
    if not fG["ok"] and not f2D["ok"]:
        return "no graphene"
    if not f2D["ok"] or (fG["ok"] and ratio < CFG["graphitic_ratio_max"]):
        return "4L+"
    w = f2D["w"]
    if not fG["ok"]:
        return "1L" if w < CFG["mono_fwhm2d_max"] else "2L"
    if is_twisted(f2D, ratio, fG, pos2d_cal, cal):
        return "2L"
    if w < CFG["mono_fwhm2d_max"]:
        return "1L" if ratio > CFG["doped_mono_ratio_min"] else "2L"
    if w < CFG["l2_fwhm2d_max"]:
        return "2L"
    if w < CFG["l3_fwhm2d_max"]:
        return "3L"
    return "4L+"


def derive(R, exc_nm):
    f = R["fits"]
    o = {}
    cal = CFG["si_reference"] - f["Si"]["x0"] if f["Si"]["ok"] else 0.0
    o["Si_cal_offset"] = cal
    for b in ("Si", "D", "G", "2D"):
        v = f[b]
        o[f"{b}_pos"] = v["x0"] if v["ok"] else np.nan
        o[f"{b}_pos_err"] = v["ex0"] if v["ok"] else np.nan
        o[f"{b}_pos_cal"] = v["x0"] + cal if v["ok"] else np.nan
        o[f"{b}_FWHM"] = v["w"] if v["ok"] else np.nan
        o[f"{b}_FWHM_err"] = v["ew"] if v["ok"] else np.nan
        o[f"{b}_height"] = v["A"] if v["ok"] else np.nan
        o[f"{b}_area"] = v["area"] if v["ok"] else np.nan
        o[f"{b}_SNR"] = v["snr"]
    dp = f["G"].get("Dp")
    o["Dp_pos"] = dp["x0"] if dp else np.nan
    o["Dp_height"] = dp["A"] if dp else np.nan
    o["Dp_FWHM"] = dp["w"] if dp else np.nan
    G, D, T = f["G"], f["D"], f["2D"]
    o["I2D/IG"] = T["A"] / G["A"] if (G["ok"] and T["ok"]) else np.nan
    o["A2D/AG"] = T["area"] / G["area"] if (G["ok"] and T["ok"]) else np.nan
    o["ID/IG"] = D["A"] / G["A"] if (G["ok"] and D["ok"]) else (0.0 if G["ok"] else np.nan)
    o["AD/AG"] = D["area"] / G["area"] if (G["ok"] and D["ok"]) else (0.0 if G["ok"] else np.nan)
    o["ID/ID'"] = D["A"] / dp["A"] if (D["ok"] and dp) else np.nan
    rr = o["I2D/IG"] if np.isfinite(o["I2D/IG"]) else 0.0
    o["layer_hint"] = layer_hint(T, rr, G, o["2D_pos_cal"], cal)
    o["twisted"] = is_twisted(T, rr, G, o["2D_pos_cal"], cal)
    # FWHM measured directly on the data: dx between the two half-maximum crossings
    for b in ("Si", "D", "G", "2D"):
        o[f"{b}_dx_halfmax"], o[f"{b}_halfmax_x"] = halfmax_width(R["x"], R["yc"], f[b])
    o["weak_bands"] = ",".join(b for b in ("D", "G", "2D") if f[b].get("weak"))
    if G["ok"] and T["ok"]:
        e, n, a, b = strain_doping(o["G_pos_cal"], o["2D_pos_cal"])
        o["strain_%_raw"], o["hole_density_raw_cm-2"] = e, n
        valid = o["layer_hint"] == "1L"
        o["strain_%"] = e if valid else np.nan
        o["hole_density_cm-2"] = n if valid else np.nan
        o["strain_doping_note"] = ("ok" if n >= 0 else "n<0: electron doping or reference offset") \
            if valid else f"not valid for {o['layer_hint']}"
    else:
        o["strain_%"] = o["hole_density_cm-2"] = o["strain_%_raw"] = o["hole_density_raw_cm-2"] = np.nan
        o["strain_doping_note"] = "G or 2D missing"
    lam4 = exc_nm ** 4
    if D["ok"] and G["ok"]:
        o["La_nm"] = 2.4e-10 * lam4 / o["AD/AG"]                  # Cancado 2006 (area ratio)
        o["LD_nm"] = np.sqrt(1.8e-3 * lam4 / o["ID/IG"])          # Cancado 2011 (height ratio, low-defect regime)
        o["nD_cm-2"] = 1.8e22 / lam4 * o["ID/IG"]
    else:
        o["La_nm"] = o["LD_nm"] = o["nD_cm-2"] = np.nan
    o["noise"] = R["noise"]
    o["spikes_removed"] = R["nspikes"]
    return o


# ============================================================================
# 4. MEASUREMENT ORDER AND PAIRING
# ============================================================================
def inside(fp, p, margin=0.0):
    return fp[0] - margin <= p[0] <= fp[1] + margin and fp[2] - margin <= p[1] <= fp[3] + margin


def build_inventory(wip):
    imgs, stitches = [], []
    for b in wip.bitmaps():
        fp = wip.footprint(b)
        (stitches if fp[1] - fp[0] > CFG["overview_min_fov"] else imgs).append((b, fp))
    singles, scans = [], []
    for g in wip.graphs():
        sx, sy = wip.size(g)
        (singles if sx * sy == 1 else scans).append(g)
    singles.sort(key=lambda o: o.seq)
    scans.sort(key=lambda o: o.seq)
    pairs = []
    for s in singles:
        pos = wip.to_world(s.tf_id, [[0, 0]])[0]
        cand = [(b, fp) for b, fp in imgs if inside(fp, pos)]
        best, relation, centered, dist = None, "no image", False, np.nan
        if cand:
            def center_dist(fp):
                return np.hypot((fp[0] + fp[1]) / 2 - pos[0], (fp[2] + fp[3]) / 2 - pos[1])
            cen = [(b, fp) for b, fp in cand if center_dist(fp) < CFG["centered_tol"]]
            pool = cen if cen else cand
            best, bfp = min(pool, key=lambda t: (abs(t[0].seq - s.seq), center_dist(t[1])))
            centered = bool(cen)
            dist = center_dist(bfp)
            relation = "image BEFORE spectrum" if best.seq < s.seq else "image AFTER spectrum"
        st = sorted([b for b, fp in stitches if inside(fp, pos)], key=lambda b: -wip.size(b)[0])
        label = s.caption.replace("--Spec.Data 1", "")
        if s.is_default_name and best is not None and not best.is_default_name:
            label = f"{label} ({best.caption})"
        pairs.append(dict(obj=s, pos=pos, image=best, relation=relation, centered=centered,
                          img_dist=dist, stitch=st[0] if st else None, label=label))
    return dict(imgs=imgs, stitches=stitches, singles=pairs, scans=scans)


def register_stitches(wip, inv):
    """Align every single video image onto each stitch by normalized cross-correlation.
    The stitch is then drawn shifted by the median offset, so spots (stage coordinates)
    land on the exact place seen in their own video image."""
    try:
        import cv2
    except ImportError:
        print("  (opencv not installed: stitch registration skipped, pip install opencv-python)")
        return
    wip.stitch_offset, wip.reg_table = {}, []
    hp = lambda a, sg: a - cv2.GaussianBlur(a, (0, 0), sg)
    for sb, sfp in inv["stitches"]:
        sx, sy = wip.size(sb)
        spx = (sfp[1] - sfp[0]) / sx
        S = None
        offs = []
        for ib, ifp in inv["imgs"]:
            if not (sfp[0] < ifp[0] and ifp[1] < sfp[1] and sfp[2] < ifp[2] and ifp[3] < sfp[3]):
                continue
            if S is None:
                S = hp(wip.bitmap_rgb(sb).astype(np.float32).mean(2), 8)
            ipx = (ifp[1] - ifp[0]) / wip.size(ib)[0]
            I = wip.bitmap_rgb(ib).astype(np.float32).mean(2)
            T = hp(cv2.resize(I, None, fx=ipx / spx, fy=ipx / spx, interpolation=cv2.INTER_AREA), 8)
            tl = wip.to_pixel(sb.tf_id, [[ifp[0], ifp[3]]])[0]
            m = int(45 / spx)
            x0, y0 = max(0, int(tl[0]) - m), max(0, int(tl[1]) - m)
            x1, y1 = min(sx, int(tl[0]) + T.shape[1] + m), min(sy, int(tl[1]) + T.shape[0] + m)
            R = S[y0:y1, x0:x1]
            if R.shape[0] <= T.shape[0] or R.shape[1] <= T.shape[1]:
                continue
            c = cv2.matchTemplate(R, T, cv2.TM_CCOEFF_NORMED)
            _, score, _, loc = cv2.minMaxLoc(c)
            dx = (loc[0] + x0 - tl[0]) * spx
            dy = -(loc[1] + y0 - tl[1]) * spx
            wip.reg_table.append((sb.caption, ib.caption, dx, dy, score))
            if score > 0.35:
                offs.append((dx, dy))
        if offs:
            o = np.median(np.array(offs), axis=0)
            wip.stitch_offset[sb.id] = o
            print(f"  {sb.caption}: video images found {o[0]:+.1f}, {o[1]:+.1f} um away from nominal "
                  f"({len(offs)} matches) -> stitch corrected")


def workflow_verdict(pairs):
    tight = [p for p in pairs if p["image"] is not None and p["centered"]
             and abs(p["image"].seq - p["obj"].seq) <= 2]
    nb = sum("BEFORE" in p["relation"] for p in tight)
    na = sum("AFTER" in p["relation"] for p in tight)
    if nb > na:
        v = "image first, then spectrum at that spot"
    elif na > nb:
        v = "spectrum first, then image of that spot"
    else:
        v = "undetermined"
    return v, nb, na


# ============================================================================
# 5. PLOTTING
# ============================================================================
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "figure.dpi": 110,
                     "font.family": "DejaVu Sans"})
A4 = (8.27, 11.69)
A4L = (11.69, 8.27)
LAYER_COLORS = {"no graphene": "#e6e6e6", "excluded": "#f2a900",   # each extra layer is darker
                "1L": "#8fd0ff", "2L": "#2b8cd6", "3L": "#0d4f8f", "4L+": "#061f3d"}


def show_bitmap(ax, wip, bmp, center=None, half=None, step=1):
    rgb = wip.bitmap_rgb(bmp, step)
    x0, x1, y0, y1 = wip.footprint(bmp)
    off = getattr(wip, "stitch_offset", {}).get(bmp.id)
    if off is not None:                       # draw stitch where it really is in stage coordinates
        x0, x1, y0, y1 = x0 - off[0], x1 - off[0], y0 - off[1], y1 - off[1]
    ax.imshow(rgb, extent=[x0, x1, y0, y1], origin="upper", interpolation="lanczos")
    if center is not None and half is not None:
        ax.set_xlim(center[0] - half, center[0] + half)
        ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_aspect("equal")


def rel_axes(ax, ref):
    """label axes in um relative to a reference point"""
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v - ref[0]:.0f}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v - ref[1]:.0f}"))
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")


def page_text(pdf, title, lines, fontsize=8.5):
    fig = plt.figure(figsize=A4)
    fig.text(0.07, 0.95, title, fontsize=15, weight="bold", va="top")
    y = 0.91
    for ln in lines:
        if ln.startswith("## "):
            y -= 0.008
            fig.text(0.07, y, ln[3:], fontsize=11, weight="bold", va="top")
            y -= 0.026
            continue
        fig.text(0.07, y, ln if ln.startswith("   ") else tex(ln), fontsize=fontsize, va="top",
                 family="DejaVu Sans Mono" if ln.startswith("   ") else "DejaVu Sans")
        y -= 0.0175
        if y < 0.04:
            pdf.savefig(fig); plt.close(fig)
            fig = plt.figure(figsize=A4); y = 0.95
    pdf.savefig(fig); plt.close(fig)


def table_page(pdf, title, df, cols, fmt, fontsize=6.5, rows_per_page=34):
    for start in range(0, len(df), rows_per_page):
        part = df.iloc[start:start + rows_per_page]
        fig, ax = plt.subplots(figsize=A4L)
        ax.axis("off")
        ax.set_title(tex(title), fontsize=12, weight="bold", loc="left")
        cell = [[tex(fmt.get(c, "{}").format(r[c])) if not (isinstance(r[c], float) and np.isnan(r[c])) else "-"
                 for c in cols] for _, r in part.iterrows()]
        names = {"object": "obj", "G_pos_cal": "G pos\n(Si-cal)", "G_FWHM": "G\nFWHM", "2D_pos_cal": "2D pos\n(Si-cal)",
                 "2D_FWHM": "2D\nFWHM", "2D_dx_halfmax": "2D dx\nat 1/2", "I2D/IG": "I2D/IG", "ID/IG": "ID/IG",
                 "layer_disp": "layers\n(Raman)", "label": "name", "layer_hint": "layers\n(Raman)", "twisted": "twisted", "opt_layers": "layers\n(optical)",
                 "opt_contrast_%": "optical\nC (%)", "strain_%": "strain\n(%)", "hole_density_cm-2": "holes\n(cm-2)",
                 "G_pos_cal": "G pos\n(Si corr.)", "2D_pos_cal": "2D pos\n(Si corr.)"}
        li = cols.index("label") if "label" in cols else 1
        wid = [0.075] * len(cols); wid[0] = 0.04; wid[li] = 0.2
        t = ax.table(cellText=cell, colLabels=[tex(names.get(c, c)) for c in cols], loc="upper center",
                     cellLoc="center", colWidths=wid[:len(cols)])
        t.auto_set_font_size(False); t.set_fontsize(fontsize); t.scale(1, 1.6)
        for (i, j), c in t.get_celld().items():
            if j == li and i > 0:
                c.set_text_props(ha="left"); c._loc = "left"
        for (i, j), c in t.get_celld().items():
            if i == 0:
                c.set_facecolor("#dde6f0"); c.set_text_props(weight="bold"); c.set_height(c.get_height() * 1.6)
        pdf.savefig(fig); plt.close(fig)


def plot_fit_zoom(ax, R, band, color, o):
    lo, hi, _ = CFG["bands"][band]
    m = (R["x"] >= lo - 20) & (R["x"] <= hi + 20)
    ax.plot(R["x"][m], R["yc"][m], "o", ms=2.6, color="0.25", label="data", zorder=3)
    f = R["fits"][band]
    xf = np.linspace(lo, hi, 800)
    if f["ok"]:
        if f.get("Dp"):
            dp = f["Dp"]
            ax.plot(xf, lorentz(xf, f["A"], f["x0"], f["w"], f["c"]), color=color, lw=1.3, label="G Lorentzian")
            ax.plot(xf, lorentz(xf, dp["A"], dp["x0"], dp["w"], f["c"]), color="m", lw=1, label="D' Lorentzian")
            ax.plot(xf, lorentz2(xf, f["A"], f["x0"], f["w"], dp["A"], dp["x0"], dp["w"], f["c"]),
                    "k--", lw=0.8, label="sum")
        else:
            ax.plot(xf, lorentz(xf, f["A"], f["x0"], f["w"], f["c"]), color=color, lw=1.4, label="Lorentzian fit")
        # fit FWHM (solid bar) at half of the fitted height
        half = f["A"] / 2 + f["c"]
        ax.annotate("", (f["x0"] - f["w"] / 2, half), (f["x0"] + f["w"] / 2, half),
                    arrowprops=dict(arrowstyle="<->", color=color, lw=1.1))
        # data half-max crossings (dashed, black ticks)
        hm = o.get(f"{band}_halfmax_x")
        if hm is not None:
            xl, xr, lev = hm
            ax.plot([xl, xr], [lev, lev], ls=(0, (2, 1.5)), color="k", lw=0.9)
            ax.plot([xl, xr], [lev, lev], "|", color="k", ms=7, mew=1.2)
        ax.axvline(f["x0"], color=color, lw=0.6, ls=":")
        ax.set_title(f"{band}  pos {f['x0']:.1f}" + (" (weak)" if f.get("weak") else "") +
                     f"\nFWHM {f['w']:.1f}, " + r"$dx_{1/2}$" + f" {fmt(o.get(f'{band}_dx_halfmax'), '.1f')} cm$^{{-1}}$",
                     fontsize=7, color="#b35900" if f.get("weak") else "k")
    else:
        ax.set_title(f"{band}: not detected\n(SNR {f['snr']:.1f})", fontsize=7, color="0.4")
    ax.set_xlim(lo - 20, hi + 20)
    ax.tick_params(labelsize=6)
    ax.set_xlabel(r"cm$^{-1}$", fontsize=6)


def single_correlation(ax, o):
    """G vs 2D plane for ONE spectrum: reference point, strain and doping axes, and the
    decomposition of this point into a strain step (red) plus a doping step (blue)."""
    g, t = o["G_pos_cal"], o["2D_pos_cal"]
    O = np.array([CFG["wG0"], CFG["w2D0"]])
    if not (np.isfinite(g) and np.isfinite(t)):
        ax.text(0.5, 0.5, "no G or 2D", ha="center", va="center", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
        return
    xl = (min(O[0], g) - 5, max(O[0], g) + 8)
    yl = (min(O[1], t) - 10, max(O[1], t) + 12)
    draw_strain_doping_axes(ax, xl, yl)
    valid = o["layer_hint"] == "1L"
    col = LAYER_COLORS.get(o["layer_hint"], "k")
    a, b = o.get("dG_strain", np.nan), o.get("dG_doping", np.nan)
    if valid and np.isfinite(a) and np.isfinite(b):
        P1 = O + a * np.array([1, CFG["slope_strain"]])
        ls = "-" if valid else ":"
        ax.annotate("", P1, O, arrowprops=dict(arrowstyle="->", color="C3", lw=1.6, ls=ls))
        ax.annotate("", (g, t), P1, arrowprops=dict(arrowstyle="->", color="C0", lw=1.6, ls=ls))
    ax.plot(g, t, "o", ms=9, color=col, mec="k", mew=1, zorder=5)
    if valid:
        msg = (f"strain {o['strain_%']:+.3f} %\n"
               f"holes {o['hole_density_cm-2'] / 1e13:.2f} x 1e13 cm-2")
    else:
        msg = f"{o['layer_hint']}" + (" (twisted)" if o.get("twisted") else "") + \
              "\nonly valid for 1L"
    ax.text(0.98, 0.03, tex(msg), transform=ax.transAxes, ha="right", va="bottom", fontsize=7,
            bbox=dict(fc="white", ec="0.7", alpha=0.9))
    ax.legend(fontsize=5, loc="upper left")
    ax.set_title("G vs 2D", fontsize=8)
    ax.tick_params(labelsize=6)
    ax.xaxis.label.set_size(7); ax.yaxis.label.set_size(7)


def single_page(pdf, wip, p, R, o, idx):
    import textwrap
    fig = plt.figure(figsize=A4)
    gs = fig.add_gridspec(4, 4, height_ratios=[1.05, 0.8, 0.85, 1.35], hspace=0.62, wspace=0.5,
                          left=0.08, right=0.97, top=0.90, bottom=0.035)
    s = p["obj"]
    fig.suptitle(f"S{idx:02d}  {p['label']}", fontsize=12, weight="bold", x=0.08, ha="left", y=0.975)
    fig.text(0.08, 0.945, f"{wip.dev}  |  {s.time[:16]}", fontsize=7.5, color="0.35")
    top = gs[0, :].subgridspec(1, 3, wspace=0.42, width_ratios=[1.25, 1.25, 0.8])
    ax1 = fig.add_subplot(top[0]); axo = fig.add_subplot(top[1]); ax2 = fig.add_subplot(top[2])
    if p["image"] is not None:
        show_bitmap(ax1, wip, p["image"], step=2)
        ax1.plot(*p["pos"], "+", color="yellow", ms=12, mew=1.5)
        rel_axes(ax1, p["pos"]); ax1.set_title(f"{p['image'].caption}", fontsize=7.5)
        if OPT is not None:
            lab = show_layer_map(axo, wip, p["image"])
            axo.plot(*p["pos"], "o", ms=7, mfc="none", mec="red", mew=1.6)
            axo.plot(*p["pos"], "+", color="red", ms=12, mew=1.0)
            rel_axes(axo, p["pos"]); opt_legend(axo, lab)
        else:
            axo.axis("off")
        axo.set_title(f"Optical layers (spot: {o.get('opt_layers', '-')})", fontsize=7.5)
        show_bitmap(ax2, wip, p["image"], center=p["pos"], half=8)
        ax2.add_patch(Circle(p["pos"], 0.5, fill=False, color="yellow", lw=1.4))
        ax2.plot(*p["pos"], "+", color="yellow", ms=18, mew=0.8)
        rel_axes(ax2, p["pos"]); ax2.set_title("Zoom 16 µm", fontsize=7.5)
    elif p["stitch"] is not None:
        st_ = p["stitch"]
        show_bitmap(ax1, wip, st_, center=p["pos"], half=40, step=1)
        ax1.plot(*p["pos"], "+", color="yellow", ms=12, mew=1.5)
        rel_axes(ax1, p["pos"]); ax1.set_title(f"{st_.caption} (stitch)", fontsize=7.5)
        lab = show_layer_map(axo, wip, st_, center=p["pos"], half=40)
        axo.plot(*p["pos"], "o", ms=7, mfc="none", mec="red", mew=1.6)
        axo.plot(*p["pos"], "+", color="red", ms=12, mew=1.0)
        rel_axes(axo, p["pos"]); opt_legend(axo, lab)
        axo.set_title(f"Optical layers (spot: {o.get('opt_layers', '-')})", fontsize=7.5)
        show_bitmap(ax2, wip, st_, center=p["pos"], half=8)
        ax2.add_patch(Circle(p["pos"], 0.5, fill=False, color="yellow", lw=1.4))
        ax2.plot(*p["pos"], "+", color="yellow", ms=18, mew=0.8)
        rel_axes(ax2, p["pos"]); ax2.set_title("Zoom 16 µm", fontsize=7.5)
    else:
        for a_ in (ax1, axo, ax2):
            a_.axis("off")
        ax1.text(0.5, 0.5, "no image covers this spot", ha="center")
    for a_ in (ax1, axo, ax2):
        a_.tick_params(labelsize=5.5); a_.xaxis.label.set_size(6.5); a_.yaxis.label.set_size(6.5)
    ax3 = fig.add_subplot(gs[1, :])
    ax3.plot(R["x"], R["y"], lw=0.7, color="C0", label="raw")
    ax3.plot(R["x"], R["base"], lw=1.0, color="C3", label="background")
    top = np.percentile(R["y"][R["x"] > 600], 99.9)
    lo_ = R["base"].min()
    ax3.set_ylim(lo_ - 0.05 * (top - lo_), top + 0.25 * (top - lo_))
    ax3.set_xlabel(r"Raman shift (cm$^{-1}$)", fontsize=7); ax3.set_ylabel("counts", fontsize=7)
    ax3.tick_params(labelsize=6); ax3.legend(fontsize=6, loc="upper right")
    ax3.set_title("Raw spectrum and background", fontsize=8)
    for k, (b, c) in enumerate(zip(("Si", "D", "G", "2D"), ("C7", "C1", "C2", "C0"))):
        plot_fit_zoom(fig.add_subplot(gs[2, k]), R, b, c, o)
    # bottom: table + text (left), correlation (right)
    ax5 = fig.add_subplot(gs[3, :]); ax5.axis("off")
    rows = []
    for b in ("Si", "D", "G", "2D"):
        wk = b in o.get("weak_bands", "").split(",")
        rows.append([b + (" *" if wk else ""), fmt(o[f"{b}_pos"], ".1f"), fmt(o[f"{b}_pos_err"], ".2f"),
                     fmt(o[f"{b}_pos_cal"], ".1f"), fmt(o[f"{b}_FWHM"], ".1f"), fmt(o[f"{b}_dx_halfmax"], ".1f"),
                     fmt(o[f"{b}_height"], ".0f"), fmt(o[f"{b}_SNR"], ".0f")])
    t = ax5.table(cellText=rows, colLabels=["band", r"$\omega_0$", r"$\pm$", r"$\omega_0$" + "\n(Si corr.)",
                                             r"FWHM", r"$dx_{1/2}$" + "\n(data)", "height", "SNR"],
                  loc="upper left", bbox=[0, 0.55, 0.72, 0.45], cellLoc="center")
    t.auto_set_font_size(False); t.set_fontsize(7)
    for (i, j), c in t.get_celld().items():
        if i == 0:
            c.set_facecolor("#dde6f0")
    lay = o["layer_hint"] + (" (twisted)" if o.get("twisted") else "")
    if o.get("layer_by_user"):
        lay += f" (set by hand; Raman rule gave {o['layer_auto']})"
    lines = [f"Si correction: {fmt(o['Si_cal_offset'], '+.2f')} cm-1",
             f"I2D/IG = {fmt(o['I2D/IG'], '.2f')}    ID/IG = {fmt(o['ID/IG'], '.2f')}",
             f"Layers: Raman {lay}, optical {o.get('opt_layers', '-')}"]
    if o.get("weak_bands"):
        lines.append("* weak band (3 < SNR < 5)")
    if o.get("low_signal"):
        lines.append("Low signal, likely out of focus")
    ax5.text(0.0, 0.47, "\n".join(tex(l) for l in lines), va="top", fontsize=8, transform=ax5.transAxes, linespacing=1.6)
    pdf.savefig(fig); plt.close(fig)


def fmt(v, f):
    try:
        return "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) else format(v, f)
    except Exception:
        return str(v)


def draw_strain_doping_axes(ax, xlim, ylim):
    O = np.array([CFG["wG0"], CFG["w2D0"]])
    se, sn = CFG["slope_strain"], CFG["slope_doping"]
    # iso-lines
    for eps in np.arange(-0.6, 0.61, 0.1):
        a = eps * CFG["dwG_dstrain"]
        p0 = O + a * np.array([1, se])
        t = np.linspace(-40, 60, 2)
        ax.plot(p0[0] + t, p0[1] + sn * t, color="C3", lw=0.4, alpha=0.35, zorder=0)
    for n13 in np.arange(0, 3.01, 0.25):
        b = n13 * 1e13 * CFG["dwG_dn"]
        p0 = O + b * np.array([1, sn])
        t = np.linspace(-40, 40, 2)
        ax.plot(p0[0] + t, p0[1] + se * t, color="C0", lw=0.4, alpha=0.35, zorder=0)
    t = np.linspace(-40, 40, 2)
    ax.plot(O[0] + t, O[1] + se * t, color="C3", lw=1.6, label="strain line")
    ax.plot(O[0] + t, O[1] + sn * t, color="C0", lw=1.6, label="doping line")
    for eps in (-0.2, -0.1, 0.1, 0.2):
        p = O + eps * CFG["dwG_dstrain"] * np.array([1, se])
        ax.annotate(f"{eps:+.1f}%", p, fontsize=6, color="C3", xytext=(3, 0), textcoords="offset points")
    for n13 in (0.5, 1.0, 1.5, 2.0):
        p = O + n13 * 1e13 * CFG["dwG_dn"] * np.array([1, sn])
        ax.annotate(rf"${n13:.1f}\times10^{{13}}$", p, fontsize=6, color="C0", xytext=(0, -9), textcoords="offset points")
    ax.plot(*O, "k*", ms=10, label="reference")
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.set_xlabel(r"G position, Si corrected (cm$^{-1}$)"); ax.set_ylabel(r"2D position, Si corrected (cm$^{-1}$)")


def scan_pages(pdf, wip, inv, scan, M, outdir):
    sx, sy = wip.size(scan)
    fp = wip.footprint(scan)
    ref = (fp[0], fp[3])       # top-left corner as origin
    ext = [0, fp[1] - fp[0], 0, fp[3] - fp[2]]
    step = (fp[1] - fp[0]) / sx
    name = f"Map {scan.seq:03d}"
    hints = M["layer_hint"]
    mono = hints == "1L"
    # ---- page A: optical + heat maps -----------------------------------------
    fig = plt.figure(figsize=A4)
    fig.suptitle(f"{wip.dev}, {name}: {ext[1]:.0f} x {ext[3]:.0f} µm, step {step:.2f} µm",
                 fontsize=11, weight="bold", x=0.06, ha="left", y=0.985)
    fig.text(0.06, 0.962, "Each pixel is one spectrum. x and y: position on the sample in µm, measured from the "
             "bottom-left corner of the map.\nThe colour bar next to each map gives the value and its unit."
             + ("\nMap taken on monolayer: only 1L spectra are shown. Points on wrinkles, dirt or without graphene "
                "are left blank." if REPORT.get("maps_mono") else ""),
             fontsize=7.5, color="0.3", va="top")
    gs = fig.add_gridspec(5, 3, left=0.07, right=0.94, top=0.905, bottom=0.04, hspace=0.6, wspace=0.55)
    # background image
    ax = fig.add_subplot(gs[0, 0])
    bmp, bg_small = None, False
    cands = [(b, f) for b, f in inv["imgs"] + inv["stitches"]
             if f[0] <= fp[0] and f[1] >= fp[1] and f[2] <= fp[2] and f[3] >= fp[3]]
    cx, cy = (fp[0] + fp[1]) / 2, (fp[2] + fp[3]) / 2
    bmp = bf = None
    if cands:
        bmp, bf = min(cands, key=lambda t: t[1][1] - t[1][0])
        bg_small = (bf[1] - bf[0]) < CFG["overview_min_fov"]
        half = max(fp[1] - fp[0], fp[3] - fp[2]) * 0.9
        stepb = 1 if (bf[1] - bf[0]) < 200 else 2
        show_bitmap(ax, wip, bmp, center=(cx, cy), half=half, step=stepb)
        ax.add_patch(Rectangle((fp[0], fp[2]), fp[1] - fp[0], fp[3] - fp[2], fill=False, color="yellow", lw=1.2))
        rel_axes(ax, ref); ax.set_title(f"Scan area on {bmp.caption}", fontsize=7)
    else:
        ax.axis("off")
    maps = [
        ("G_height", "G peak height", "counts", "inferno", None),
        ("G_pos_cal", "G position", "cm$^{-1}$", "viridis", None),
        ("G_FWHM", "G FWHM", "cm$^{-1}$", "magma", None),
        ("2D_height", "2D peak height", "counts", "inferno", None),
        ("2D_pos_cal", "2D position", "cm$^{-1}$", "viridis", None),
        ("2D_FWHM", "2D FWHM", "cm$^{-1}$", "magma", None),
        ("I2D/IG", "I2D / IG", "ratio", "cividis", None),
        ("ID/IG", "ID / IG", "ratio", "plasma", None),
        ("Si_height", "Si 520 peak height", "counts", "Greys_r", None),
        ("strain_%", "Strain (1L only)", "%", "RdBu_r", "mono"),
        ("hole_density_cm-2", "Hole density (1L only)", "10$^{12}$ cm$^{-2}$", "YlOrRd", "mono"),
    ]
    k = 1
    for key, title, unit, cmap, mask in maps:
        ax = fig.add_subplot(gs[k // 3, k % 3]); k += 1
        Z = np.array(M[key], float)
        if key == "hole_density_cm-2":
            Z = Z / 1e12
        if mask == "mono" or REPORT.get("maps_mono"):
            Z = np.where(mono, Z, np.nan)
        cm = plt.get_cmap(cmap).copy(); cm.set_bad("#d9d9d9")
        fin = Z[np.isfinite(Z)]
        if fin.size:
            vmin, vmax = np.percentile(fin, [2, 98])
            if key == "strain_%":
                v = max(abs(vmin), abs(vmax)); vmin, vmax = -v, v
            if key == "ID/IG":
                nz = fin[fin > 0]
                vmin, vmax = 0.0, max(np.percentile(nz, 99) if nz.size else 0.0, 0.05)
                title = f"ID / IG  (D found in {nz.size} px)"
            if vmin == vmax:
                vmax = vmin + 1e-6
        else:
            vmin, vmax = 0, 1
        im = ax.imshow(Z, extent=ext, origin="upper", cmap=cm, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(tex(title), fontsize=7.5)
        ax.tick_params(labelsize=6)
        ax.set_xlabel("x (µm)", fontsize=6, labelpad=1); ax.set_ylabel("y (µm)", fontsize=6, labelpad=1)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=6)
        cb.set_label(unit, fontsize=6, labelpad=2)
    # layer hint map
    ax = fig.add_subplot(gs[4, 0 if k % 3 == 0 else k % 3])
    cats = list(LAYER_COLORS)
    C = np.vectorize(lambda h: cats.index(h))(hints).astype(float)
    if REPORT.get("maps_mono"):
        C[~mono] = np.nan                       # only the 1L spectra that are used
    cm_l = ListedColormap([LAYER_COLORS[c] for c in cats]); cm_l.set_bad("white")
    ax.imshow(C, extent=ext, origin="upper", cmap=cm_l, vmin=-0.5, vmax=len(cats) - 0.5, interpolation="nearest")
    ax.set_title("Spectra used (1L)" if REPORT.get("maps_mono") else "Layers (Raman)", fontsize=7.5)
    ax.tick_params(labelsize=6)
    ax.set_xlabel("x (µm)", fontsize=6, labelpad=1); ax.set_ylabel("y (µm)", fontsize=6, labelpad=1)
    from matplotlib.patches import Patch
    present = [c for c in (["1L"] if REPORT.get("maps_mono") else cats) if (hints == c).any()]
    leg_handles = [Patch(color=LAYER_COLORS[c], label=f"{c}  ({(hints == c).sum()} spectra)") for c in present]
    # optical layer map of the same area (only possible on a single video image)
    ax = fig.add_subplot(gs[4, 1])
    if cands and (bg_small and OPT is None):            # video image but no calibration: use the stitch
        st_ = best_stitch(wip, inv, ((fp[0] + fp[1]) / 2, (fp[2] + fp[3]) / 2))
        bmp = st_ if st_ is not None else bmp
    elif cands and not bg_small:
        st_ = best_stitch(wip, inv, ((fp[0] + fp[1]) / 2, (fp[2] + fp[3]) / 2))
        bmp = st_ if st_ is not None else bmp
    if cands:
        lab = show_layer_map(ax, wip, bmp)
        ax.set_xlim(fp[0], fp[1]); ax.set_ylim(fp[2], fp[3])
        stepT = 10 if ext[1] > 25 else 2
        ax.set_xticks(fp[0] + np.arange(0, ext[1] + 0.01, stepT)); ax.set_yticks(fp[2] + np.arange(0, ext[3] + 0.01, stepT))
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v - fp[0]:.0f}"))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v - fp[2]:.0f}"))
        ax.set_title("Layers (optical, same area)", fontsize=7.5); ax.tick_params(labelsize=6)
        ax.set_xlabel("x (µm)", fontsize=6, labelpad=1); ax.set_ylabel("y (µm)", fontsize=6, labelpad=1)
        seen = {h.get_label().split()[0] for h in leg_handles}
        # classes present inside the map area only
        f_b = wip.footprint(bmp)
        q = wip.to_pixel(bmp.tf_id, [[fp[0], fp[3]], [fp[1], fp[2]]]) * lab.shape[1] / wip.size(bmp)[0]
        xa, xb = sorted(np.clip(q[:, 0].astype(int), 0, lab.shape[1])); ya, yb = sorted(np.clip(q[:, 1].astype(int), 0, lab.shape[0]))
        inmap = lab[ya:yb, xa:xb]
        leg_handles += [Patch(color=OPT_COLORS[c], label=f"{c}  (optical)") for k_, c in enumerate(OPT_CLASSES)
                        if (inmap == k_).any() and c not in seen]
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "no optical image\ncovers this area",
                ha="center", va="center", fontsize=7)
    axl = fig.add_subplot(gs[4, 2]); axl.axis("off")
    axl.legend(handles=leg_handles, title="Layer colours", title_fontsize=7.5, fontsize=7, loc="center left",
               frameon=False)
    pdf.savefig(fig)
    fig.savefig(os.path.join(outdir, f"{wip.name}_{name}_maps.png"), dpi=170)
    plt.close(fig)
    # ---- page B: correlation, histograms, mean spectra -----------------------
    fig = plt.figure(figsize=A4)
    fig.suptitle(f"{wip.dev}, {name}: statistics", fontsize=11, weight="bold", x=0.06, ha="left", y=0.985)
    gs = fig.add_gridspec(3, 2, left=0.09, right=0.96, top=0.95, bottom=0.05, hspace=0.38, wspace=0.3)
    ax = fig.add_subplot(gs[0:2, :])
    g, t = np.array(M["G_pos_cal"], float).ravel(), np.array(M["2D_pos_cal"], float).ravel()
    h = hints.ravel()
    ok = np.isfinite(g) & np.isfinite(t)
    if ok.any():
        xl = (min(1572, np.nanpercentile(g[ok], 1) - 3), max(1600, np.nanpercentile(g[ok], 99) + 3))
        yl = (min(2660, np.nanpercentile(t[ok], 1) - 5), max(2710, np.nanpercentile(t[ok], 99) + 5))
        draw_strain_doping_axes(ax, xl, yl)
        for c in (["1L"] if REPORT.get("maps_mono") else LAYER_COLORS):
            m = ok & (h == c)
            if m.any():
                ax.scatter(g[m], t[m], s=6, color="#2b8cd6" if REPORT.get("maps_mono") else LAYER_COLORS[c], alpha=0.6, label=f"{c} ({m.sum()} px)",
                           edgecolors="none")
        ax.legend(fontsize=6, loc="upper left")
    ax.set_title("G vs 2D (strain and doping valid for 1L only)")
    for j, (key, lab) in enumerate((("G_pos_cal", r"G position (cm$^{-1}$)"), ("2D_FWHM", r"2D FWHM (cm$^{-1}$)"))):
        ax = fig.add_subplot(gs[2, j])
        v = np.array(M[key], float).ravel()
        for c in (["1L"] if REPORT.get("maps_mono") else LAYER_COLORS):
            m = np.isfinite(v) & (h == c)
            if m.sum() > 2:
                ax.hist(v[m], bins=40, alpha=0.8 if REPORT.get("maps_mono") else 0.6,
                        color="#2b8cd6" if REPORT.get("maps_mono") else LAYER_COLORS[c], label=c)
        ax.set_xlabel(lab); ax.set_ylabel("pixels"); ax.legend(fontsize=6)
    pdf.savefig(fig)
    fig.savefig(os.path.join(outdir, f"{wip.name}_{name}_correlation.png"), dpi=170)
    plt.close(fig)
    # ---- page C: mean spectra per class ---------------------------------------
    fig, ax = plt.subplots(figsize=A4L)
    xs, yc = M["_x"], M["_yc"]
    off, top = 0, 10
    sel = (xs > 1200) & (xs < 3000)
    for c in (["1L"] if REPORT.get("maps_mono") else LAYER_COLORS):
        m = hints == c
        if m.sum() < 1:
            continue
        mean = yc[m].mean(0)
        ax.plot(xs, mean + off, color=LAYER_COLORS[c], lw=1.0, label=f"{c} (n={m.sum()})")
        top = max(top, np.nanmax(mean[sel]) + off)
        off += np.nanmax(mean[sel]) * 1.15 + 5
    ax.set_xlim(1200, 3000); ax.set_ylim(-10, top * 1.08)
    ax.set_xlabel(r"Raman shift (cm$^{-1}$)"); ax.set_ylabel("intensity (counts, offset)")
    ax.set_title(f"{wip.dev}, {name}: average spectrum" + (" (1L spectra used)" if REPORT.get("maps_mono")
                                                                 else " per layer number")); ax.legend()
    pdf.savefig(fig); plt.close(fig)


def overview_page(pdf, wip, inv, outdir):
    st = inv["stitches"]
    if not st:
        return
    # pick stitch that covers most spectra; prefer HQ
    def score(t):
        b, fp = t
        return (sum(inside(fp, p["pos"]) for p in inv["singles"]) +
                sum(inside(fp, wip.to_world(s.tf_id, [[0, 0]])[0]) for s in inv["scans"]),
                "HQ" in b.caption or "work" in b.caption)
    bmp, fp = max(st, key=score)
    pts = [p["pos"] for p in inv["singles"] if inside(fp, p["pos"])]
    fig, ax = plt.subplots(figsize=A4L)
    sxb, _ = wip.size(bmp)
    show_bitmap(ax, wip, bmp, step=max(1, sxb // 2500))
    for i, p in enumerate(inv["singles"], 1):
        if inside(fp, p["pos"]):
            ax.plot(*p["pos"], "o", ms=4, mfc="yellow", mec="k", mew=0.5)
            ax.annotate(f"S{i:02d}", p["pos"], fontsize=6.5, color="yellow", xytext=(3, 3),
                        textcoords="offset points", weight="bold")
    for s in inv["scans"]:
        f = wip.footprint(s)
        ax.add_patch(Rectangle((f[0], f[2]), f[1] - f[0], f[3] - f[2], fill=False, color="cyan", lw=1.2))
        ax.annotate(f"Map {s.seq:03d}", (f[0], f[3]), color="cyan", fontsize=7, xytext=(0, 3),
                    textcoords="offset points")
    # view = every spectrum and the FULL rectangle of every map, plus a margin
    allp = list(pts)
    for s_ in inv["scans"]:
        f_ = wip.footprint(s_)
        allp += [np.array([f_[0], f_[2]]), np.array([f_[1], f_[3]])]
    if allp:
        allp = np.array(allp)
        x0, y0 = allp.min(0) - 25
        x1, y1 = allp.max(0) + 25
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        hw = max(x1 - x0, (y1 - y0) * 1.4) / 2          # keep the landscape page aspect
        hh = hw / 1.4
        ax.set_xlim(cx - hw, cx + hw); ax.set_ylim(cy - hh, cy + hh)
    rel_axes(ax, ((fp[0] + fp[1]) / 2, (fp[2] + fp[3]) / 2))
    ax.set_title(f"{wip.dev}: overview (" + ("yellow = spectra, " if inv["singles"] else "") + "cyan = maps)")
    pdf.savefig(fig)
    fig.savefig(os.path.join(outdir, f"{wip.name}_overview.png"), dpi=170)
    plt.close(fig)


# ============================================================================
# 5a. OPTICAL LAYER IDENTIFICATION (video images, calibrated by Raman)
# ============================================================================
OPT = None
# material / substrate combinations the analysis is written for (peaks, layer rules, strain/doping, optical contrast)
SUPPORTED = [("Graphene", "SiO2/Si")]
REPORT = dict(title="Raman Spectroscopy of Graphene Devices", authors="", affiliation="")
PROGRESS = None          # optional callback(fraction 0..1, message) for the web app


def _progress(frac, msg):
    if PROGRESS is not None:
        try:
            PROGRESS(min(max(frac, 0.0), 1.0), msg)
        except Exception:
            pass


OPT_CLASSES = ["substrate", "1L", "2L", "3L", "4L+", "other"]
OPT_COLORS = {"substrate": "#d9d9d9", "1L": "#8fd0ff", "2L": "#2b8cd6", "3L": "#0d4f8f",
              "4L+": "#061f3d", "other": "#f2a900"}
OPT_STEP = 2          # work on every 2nd pixel (0.11 um), plenty for a ~1 um laser spot


class OpticalModel:
    """Flat-field corrected green-channel contrast, calibrated with Raman layer numbers.
    I_G(N) = I0 + s*N  (linear in layer number), C = (I0 - I) / I0."""

    def __init__(self, work):
        import cv2
        self.cv2 = cv2
        tiles = []
        for W in work:
            for b, fp in W["inv"]["imgs"]:
                tiles.append(W["wip"].bitmap_rgb(b, OPT_STEP).astype(np.float32))
        shape = min((t.shape for t in tiles), key=lambda t: t[0] * t[1])
        tiles = [t[:shape[0], :shape[1]] for t in tiles]
        flat = np.median(np.array(tiles), axis=0)
        flat = cv2.GaussianBlur(flat, (0, 0), 25)
        self.flat = flat / flat.reshape(-1, 3).mean(0)
        # calibration points: Raman-confident spots
        pts = []
        for W in work:
            for p, (R, o) in zip(W["inv"]["singles"], W["pre"]):
                if p["image"] is None:
                    continue
                rgb = self.sample(W["wip"], p["image"], p["pos"])
                o["opt_R"], o["opt_G"] = rgb[0], rgb[1]
                N = {"no graphene": 0, "1L": 1, "2L": 2, "3L": 3}.get(o["layer_hint"])
                if N is None or o.get("twisted") or o.get("low_signal") or o.get("weak_bands"):
                    continue
                if rgb[0] < np.median([q[1] for q in pts] or [rgb[0]]) - 12:
                    continue          # particle / dirt under the spot (red channel drops)
                pts.append((N, rgb[0], rgb[1], f"{W['wip'].dev} S{W['inv']['singles'].index(p) + 1:02d}"))
        self.cal = pts
        arr = np.array([(n, g) for n, r, g, _ in pts], float)
        meds = [(n, np.median(arr[arr[:, 0] == n, 1])) for n in sorted(set(arr[:, 0]))]
        meds = np.array(meds)
        self.s, self.I0 = np.polyfit(meds[:, 0], meds[:, 1], 1)
        self.meds = meds
        self.Rref = np.median([r for n, r, g, _ in pts])
        print(f"  optical model: I_G = {self.I0:.1f} {self.s:+.2f}*N  (contrast {-self.s / self.I0 * 100:.1f} %/layer, "
              f"{len(pts)} Raman spots)")
        for W in work:
            for p, (R, o) in zip(W["inv"]["singles"], W["pre"]):
                if "opt_G" in o:
                    o["opt_contrast_%"] = (self.I0 - o["opt_G"]) / self.I0 * 100
                    o["opt_layers"] = self.classify_value(o["opt_R"], o["opt_G"])
                else:
                    o["opt_contrast_%"], o["opt_layers"] = np.nan, "no image"

    def corrected(self, wip, bmp, sigma=1.2):
        im = wip.bitmap_rgb(bmp, OPT_STEP).astype(np.float32)
        f = self.flat[:im.shape[0], :im.shape[1]]
        return self.cv2.GaussianBlur(im / f, (0, 0), sigma)

    def sample(self, wip, bmp, pos, r_um=0.5):
        im = self.corrected(wip, bmp)
        px = wip.to_pixel(bmp.tf_id, [pos])[0] / OPT_STEP
        fp = wip.footprint(bmp)
        r = max(1, int(round(r_um / ((fp[1] - fp[0]) / wip.size(bmp)[0] * OPT_STEP))))
        x, y = int(round(px[0])), int(round(px[1]))
        return im[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].reshape(-1, 3).mean(0)

    def n_est(self, G):
        return (G - self.I0) / self.s

    def classify_value(self, R, G):
        n = self.n_est(G)
        if R < self.Rref - 12 or n < -0.6:
            return "other"
        for k, lim in enumerate((0.5, 1.5, 2.5, 3.5)):
            if n < lim:
                return OPT_CLASSES[k]
        return "4L+"

    def layer_map(self, wip, bmp):
        im = self.corrected(wip, bmp, sigma=2.5)       # ~0.3 um smoothing against camera noise
        n = self.n_est(im[..., 1])
        lab = np.digitize(n, [0.5, 1.5, 2.5, 3.5])            # 0 substrate .. 4 = 4L+
        lab[(im[..., 0] < self.Rref - 12) | (n < -0.6)] = 5   # particles, dirt, bright debris
        lab = self.cv2.medianBlur(lab.astype(np.uint8), 7)
        f = wip.footprint(bmp)
        px = (f[1] - f[0]) / wip.size(bmp)[0] * OPT_STEP
        line = wrinkle_lines(self.corrected(wip, bmp, sigma=0.5)[..., 1], px)
        lab[line & (lab == 1)] = 2                             # wrinkles / folds drawn as 2L, as on stitches
        return lab


CFG.setdefault("opt_contrast_1L", 0.0786)   # green-channel darkening per layer, calibrated with Raman on 29.11
CFG.setdefault("stitch_tile_um", 51.7)      # tile size of WITec video stitches with this objective
_STITCH_CACHE = {}


def _subperiod(profile, guess, frac=0.08):
    """tile period (px, sub-pixel) from the autocorrelation of a median profile"""
    import cv2
    p = profile - cv2.GaussianBlur(profile.reshape(1, -1).astype(np.float32), (0, 0), guess).ravel()
    p = p - p.mean()
    ac = np.correlate(p, p, "full")[len(p) - 1:]
    lo, hi = int(guess * (1 - frac)), min(int(guess * (1 + frac)) + 1, len(ac) - 2)
    if hi <= lo + 2:
        return float(guess)
    k = lo + int(np.argmax(ac[lo:hi]))
    y0, y1, y2 = ac[k - 1], ac[k], ac[k + 1]
    den = y0 - 2 * y1 + y2
    return k + (0.5 * (y0 - y2) / den if den != 0 else 0.0)


def _tile_flat(img, Px, Py, nb=48):
    """flat field of a stitched image: median over all tiles, folded onto one tile"""
    import cv2
    H, W = img.shape
    u = ((np.arange(W) % Px) / Px * nb).astype(int).clip(0, nb - 1)
    v = ((np.arange(H) % Py) / Py * nb).astype(int).clip(0, nb - 1)
    U, V = np.meshgrid(u, v)
    idx = (V * nb + U).ravel()
    order = np.argsort(idx, kind="stable")
    vals = img.ravel()[order]
    bounds = np.searchsorted(idx[order], np.arange(nb * nb + 1))
    med = np.array([np.median(vals[bounds[i]:bounds[i + 1]]) if bounds[i + 1] > bounds[i] else np.nan
                    for i in range(nb * nb)]).reshape(nb, nb)
    med = med / np.nanmedian(med)
    med = cv2.GaussianBlur(np.nan_to_num(med, nan=1.0).astype(np.float32), (0, 0), 1.0)
    return med[V, U]


def wrinkle_lines(gc, px, tiles=None):
    """Wrinkles and folds (thermal-expansion lines): thin, long, slightly darker lines in the green channel.
    Each pixel is averaged along short segments in 15 directions (4 um long), which lifts faint straight
    lines above the camera noise; the darkest direction is kept and thresholded, and only lines longer than
    3 um remain. For stitched images, straight lines lying on the tile seams are removed."""
    import cv2
    gsm = cv2.GaussianBlur(gc, (0, 0), max(0.7, 0.12 / px))
    hp = gsm - cv2.GaussianBlur(gsm, (0, 0), 2.0 / px)
    L = max(5, int(round(4.0 / px)) | 1)
    resp = np.full(hp.shape, np.inf, np.float32)
    for th in np.radians(np.arange(0, 180, 12)):
        ker = np.zeros((L, L), np.float32); c_ = L // 2
        cv2.line(ker, (int(round(c_ - c_ * np.cos(th))), int(round(c_ - c_ * np.sin(th)))),
                 (int(round(c_ + c_ * np.cos(th))), int(round(c_ + c_ * np.sin(th)))), 1.0, 1)
        resp = np.minimum(resp, cv2.filter2D(hp, -1, ker / ker.sum()))
    rn = 1.4826 * np.median(np.abs(resp - np.median(resp)))
    strong = resp < np.median(resp) - CFG.get("wrinkle_sigma", 3.0) * rn
    # faint parts of a line are kept only close to a clearly detected part (joins the gaps, no flooding)
    near = cv2.dilate(strong.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                      (max(3, int(round(2.0 / px)) | 1),) * 2)).astype(bool)
    weak = resp < np.median(resp) - CFG.get("wrinkle_sigma_low", 2.0) * rn
    cand = (strong | (weak & near)).astype(np.uint8)
    n_, cc, stats, cent = cv2.connectedComponentsWithStats(cand, connectivity=8)
    has_strong = np.zeros(n_, bool)
    has_strong[np.unique(cc[strong])] = True
    keep = np.zeros(n_, bool)
    wpx, hpx = stats[1:, cv2.CC_STAT_WIDTH], stats[1:, cv2.CC_STAT_HEIGHT]
    area = stats[1:, cv2.CC_STAT_AREA]
    thick = area / np.maximum(np.hypot(wpx, hpx), 1) * px        # mean width of the component in um
    keep[1:] = (np.hypot(wpx, hpx) * px > 3.0) & has_strong[1:] & (thick < 2.0)
    if tiles is not None:                              # drop tile seams of stitched images
        Px, Py = tiles
        tol = max(2.0, 1.2 / px)
        dy = np.abs(((cent[1:, 1] + Py / 2) % Py) - Py / 2)
        dx = np.abs(((cent[1:, 0] + Px / 2) % Px) - Px / 2)
        seam_h = (hpx * px < 1.5) & (wpx > 3 * hpx) & (dy < tol)
        seam_v = (wpx * px < 1.5) & (hpx > 3 * wpx) & (dx < tol)
        keep[1:] &= ~(seam_h | seam_v)
    hn = 1.4826 * np.median(np.abs(hp - np.median(hp)))
    line = keep[cc] & (hp < -0.8 * hn)                 # thin the lines to their dark core
    return cv2.morphologyEx(line.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)).astype(bool)


def stitch_layer_map(wip, bmp):
    """Optical layer classes on a video stitch. Tile vignetting is removed with a flat field folded over the
    tile grid; the local film level (median over ~80 um) is taken as monolayer, and each further layer darkens
    the green channel by the calibrated contrast. Classes as OPT_CLASSES (0 substrate .. 4 = 4L+, 5 other)."""
    key = (wip.path, bmp.id)
    if key in _STITCH_CACHE:
        return _STITCH_CACHE[key]
    import cv2
    rgb = wip.bitmap_rgb(bmp).astype(np.float32)
    bf = wip.footprint(bmp)
    px = (bf[1] - bf[0]) / wip.size(bmp)[0]
    c1 = (-OPT.s / OPT.I0) if OPT is not None else CFG["opt_contrast_1L"]
    g, r = rgb[..., 1], rgb[..., 0]
    guess = CFG["stitch_tile_um"] / px
    Px = _subperiod(np.median(g, axis=0), guess)
    Py = _subperiod(np.median(g, axis=1), Px)
    gc, rc = g / _tile_flat(g, Px, Py), r / _tile_flat(r, Px, Py)

    def local_ref(a):
        k = max(3, int(80 / px / 10) | 1)
        small = cv2.resize(a, None, fx=0.1, fy=0.1, interpolation=cv2.INTER_AREA)
        ref = cv2.medianBlur(np.clip(small, 0, 255).astype(np.uint8), k).astype(np.float32)
        return cv2.resize(ref, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR)

    sig = max(1.0, 0.3 / px)
    ratio = cv2.GaussianBlur(gc, (0, 0), sig) / np.maximum(local_ref(gc), 1)
    N = (1 - (1 - c1) * ratio) / c1
    lab = np.digitize(N, [0.5, 1.5, 2.5, 3.5])
    lab[(cv2.GaussianBlur(rc, (0, 0), sig) < local_ref(rc) - 12) | (N < -0.6)] = 5
    lab = cv2.medianBlur(lab.astype(np.uint8), 5 if px > 0.3 else 9)
    line = wrinkle_lines(gc, px, tiles=(Px, Py))
    lab[line & (lab == 1)] = 2
    _STITCH_CACHE[key] = lab
    return lab


def is_stitch(wip, bmp):
    f = wip.footprint(bmp)
    return (f[1] - f[0]) > CFG["overview_min_fov"]


def layer_map(wip, bmp):
    if is_stitch(wip, bmp) or OPT is None:
        return stitch_layer_map(wip, bmp)
    return OPT.layer_map(wip, bmp)


def layer_at(wip, bmp, pos, r_um=0.5):
    """optical class name at a stage position (majority in a ~1 um spot)"""
    lab = layer_map(wip, bmp)
    f = wip.footprint(bmp)
    sx, sy = wip.size(bmp)
    step = sx / lab.shape[1]
    p = wip.to_pixel(bmp.tf_id, [pos])[0] / step
    r = max(1, int(round(r_um / ((f[1] - f[0]) / lab.shape[1]))))
    x, y = int(round(p[0])), int(round(p[1]))
    patch = lab[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].ravel()
    return OPT_CLASSES[int(np.bincount(patch).argmax())] if patch.size else "no image"


def best_stitch(wip, inv, pos):
    st = [b for b, fp in inv["stitches"] if inside(fp, pos)]
    return max(st, key=lambda b: wip.size(b)[0]) if st else None


def show_layer_map(ax, wip, bmp, center=None, half=None):
    lab = layer_map(wip, bmp)
    rgb = np.array([matplotlib.colors.to_rgb(OPT_COLORS[c]) for c in OPT_CLASSES])[lab]
    x0, x1, y0, y1 = wip.footprint(bmp)
    off = getattr(wip, "stitch_offset", {}).get(bmp.id)
    if off is not None:
        x0, x1, y0, y1 = x0 - off[0], x1 - off[0], y0 - off[1], y1 - off[1]
    ax.imshow(rgb, extent=[x0, x1, y0, y1], origin="upper", interpolation="nearest")
    if center is not None:
        ax.set_xlim(center[0] - half, center[0] + half); ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_aspect("equal")
    return lab


def opt_legend(ax, lab=None, fontsize=5.5):
    from matplotlib.patches import Patch
    present = OPT_CLASSES if lab is None else [c for k, c in enumerate(OPT_CLASSES) if (lab == k).any()]
    ax.legend(handles=[Patch(color=OPT_COLORS[c], label=c) for c in present], fontsize=fontsize,
              loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, handlelength=1.2)


def optical_calibration_page(pdf):
    fig = plt.figure(figsize=A4)
    
    h, t, eq = _eq_writer(fig, 0.965)
    h("11. Layer number from the optical images")
    t("Each extra graphene layer makes the image a bit darker in the green channel. The video")
    t("images were corrected for uneven illumination, then calibrated with the spots whose")
    t("layer number is known from Raman:")
    eq(rf"$I_G(N) = {OPT.I0:.1f} {OPT.s:+.2f}\,N, \qquad C = \dfrac{{I_0 - I_G}}{{I_0}} = {-OPT.s / OPT.I0 * 100:.1f}\ \%\ \mathrm{{per\ layer}}$", dy=0.05)
    t("Each pixel gets the closest N. Colours: grey substrate, light blue 1L, darker for each")
    t("added layer. Amber marks particles or dirt.")
    ax = fig.add_axes([0.12, 0.10, 0.74, 0.50])
    arr = OPT.cal
    for n, r, g, lab in arr:
        ax.plot(n, g, "o", color=OPT_COLORS[OPT_CLASSES[n]], mec="k", ms=8)
        ax.annotate(lab.replace("Device ", "D").replace(" ", "-"), (n, g), fontsize=6, xytext=(6, -2), textcoords="offset points")
    nn = np.linspace(-0.3, 4.5, 10)
    ax.plot(nn, OPT.I0 + OPT.s * nn, "k--", lw=1, label=f"fit: I_G = {OPT.I0:.1f} {OPT.s:+.2f} N")
    for b in (0.5, 1.5, 2.5, 3.5):
        ax.axhline(OPT.I0 + OPT.s * b, color="0.7", lw=0.6, ls=":")
    for k in range(5):
        ax.text(4.55, OPT.I0 + OPT.s * k, OPT_CLASSES[k], va="center", fontsize=8, color=OPT_COLORS[OPT_CLASSES[k]],
                weight="bold")
    ax.set_xticks(range(5)); ax.set_xticklabels(["substrate", "1L", "2L", "3L", "4L"])
    ax.set_xlabel("Layers (Raman)"); ax.set_ylabel("Green intensity")
    ax.set_xlim(-0.4, 5.0); ax.legend(fontsize=8)
    ax.set_title("Optical calibration (Raman spots from both devices)", fontsize=9)
    pdf.savefig(fig); plt.close(fig)


# ============================================================================
# 5b. REPORT PAGES (title, equations, device sections)
# ============================================================================
class NumberedPdf:
    """PdfPages wrapper that stamps a footer with section name and page number."""
    def __init__(self, pdf):
        self.pdf, self.n, self.section = pdf, 0, ""

    def savefig(self, fig, **kw):
        self.n += 1
        fig.text(0.5, 0.006, f"Raman analysis  |  {self.section}  |  page {self.n}", ha="center",
                 va="bottom", fontsize=6.5, color="0.45")
        self.pdf.savefig(fig, **kw)


def instrument_strings(wip):
    """objective and grating names stored in the acquisition trace"""
    out = set()
    try:
        root = _parse(wip.buf, 8, len(wip.buf))[0]
        for e in root["Trace"].children[:6]:
            for ps in e.get("ParamSets").children if e.get("ParamSets") else []:
                if ps.get("Params") is None:
                    continue
                for p in ps["Params"].children:
                    sv = p.get("StringValue")
                    if sv is not None:
                        v = sv.val()
                        if isinstance(v, str) and ("x /" in v or "g/mm" in v):
                            out.add(v)
    except Exception:
        pass
    obj = next((v for v in out if "x /" in v), "n/a")
    grat = next((v for v in out if "g/mm" in v), "n/a")
    return obj, grat


def layer_counts(series):
    order = ["1L", "2L", "3L", "4L+", "no graphene"]
    vc = series.value_counts()
    return ", ".join(f"{k}: {int(vc[k])}" for k in order if k in vc)


def _pct(v):
    v = 0.0 if abs(v) < 0.005 else v
    return f"{v:+.2f}"


def device_key_results(W):
    df = W["df"]
    L = []
    if len(df):
        vc = df["layer_hint"].value_counts()
        parts = [f"{int(vc[k])} x {k}" for k in ["1L", "2L", "3L", "4L+"] if k in vc]
        ntw = int(df["twisted"].sum())
        items = parts + ([f"{int(vc['no graphene'])} without graphene"] if "no graphene" in vc else [])
        L.append(f"Spectra: {', '.join(items)}" + (f" ({ntw} of the 2L twisted)" if ntw else ""))
    for sc, dfm, M in W["scans"]:
        fr = dfm["layer_hint"].value_counts() / len(dfm) * 100
        frs = ", ".join(f"{fr[k]:.0f}% {k}" for k in ["1L", "2L", "3L", "4L+"] if k in fr and fr[k] >= 1)
        mm = dfm[dfm["layer_hint"] == "1L"]
        if REPORT.get("maps_mono"):
            txt = f"Map {sc.seq:03d}: {len(mm)} of {len(dfm)} spectra used as 1L ({100 * len(mm) / len(dfm):.0f}%)"
        else:
            txt = f"Map {sc.seq:03d}: Raman {frs}"
            if "opt_layers" in dfm:
                fo = dfm["opt_layers"].value_counts() / len(dfm) * 100
                txt += "; optical " + ", ".join(f"{fo[k]:.0f}% {k}" for k in ["1L", "2L", "3L", "4L+", "substrate"]
                                                if k in fo and fo[k] >= 1)
        if len(mm):
            txt += (f". 1L: holes {mm['hole_density_cm-2'].median() / 1e13:.2f} x 1e13 cm-2, "
                    f"strain {_pct(mm['strain_%'].median())} %")
        L.append(txt)
    return L


def wrap_lines(lines, width):
    import textwrap
    out = []
    for ln in lines:
        out += textwrap.wrap(ln, width, subsequent_indent="   ") or [""]
    return out


def section_page_count(W):
    n_s = len(W["inv"]["singles"])
    has_map_1l = any(len(mono_pixels(d)) for _, d, _ in W["scans"])
    return (1 + (1 if W["inv"]["stitches"] else 0) + int(np.ceil(n_s / 34)) + (1 if has_map_1l else 0)
            + n_s + 3 * len(W["scans"]))


def title_page(pdf, work, args):
    import datetime
    pdf.section = "Summary"
    fig = plt.figure(figsize=A4)
    fig.text(0.08, 0.93, REPORT["title"], fontsize=19, weight="bold")
    days = sorted({o.time[:10] for w in work for o in [p["obj"] for p in w["inv"]["singles"]] + w["inv"]["scans"]
                   if getattr(o, "time", "")}, key=lambda d: d[6:] + d[3:5] + d[:2])
    who = "  |  ".join(x for x in (REPORT["authors"], REPORT["affiliation"]) if x)
    if who:
        fig.text(0.08, 0.897, who, fontsize=11)
    fig.text(0.08, 0.875, f"Measured {', '.join(days)}  |  Report {datetime.date.today().strftime('%d.%m.%Y')}",
             fontsize=9, color="0.35")
    obj, grat = instrument_strings(work[0]["wip"])
    obj = obj.split("Dic ")[-1] if "Dic " in obj else obj
    grat = grat.split(":")[-1].split("BLZ")[0].strip() if ":" in grat else grat
    y = 0.83
    fig.text(0.08, y, "Setup", fontsize=12, weight="bold"); y -= 0.025
    sub_ = REPORT.get("substrate", "SiO2/Si").replace("SiO2", "SiO$_2$")
    for ln in ([f"Sample: {REPORT.get('material', 'Graphene')} on {sub_}",
                f"WITec Raman, {work[0]['wip'].excitation:.0f} nm laser, {obj} objective, {grat} grating"]
               + [f"{w['wip'].dev}: {w['wip'].name}.wip" for w in work]):
        fig.text(0.08, y, ln, fontsize=9); y -= 0.019
    y -= 0.015
    fig.text(0.08, y, "Results", fontsize=12, weight="bold"); y -= 0.027
    for w in work:
        fig.text(0.08, y, w["wip"].dev, fontsize=10, weight="bold"); y -= 0.021
        for ln in device_key_results(w):
            fig.text(0.10, y, tex("- " + ln), fontsize=8.6); y -= 0.0185
        y -= 0.01
    y -= 0.01
    fig.text(0.08, y, "Contents", fontsize=12, weight="bold"); y -= 0.025
    if REPORT.get("methods"):
        page = 1 + 1 + N_EQ_PAGES - (0 if OPT is not None else 1)
        toc = [("Methods", 2)]
    else:
        page, toc = 2, []
    if any(len(mono_pixels(d)) for w in work for _, d, _ in w["scans"]):
        toc.append(("Comparison of samples", page))
        page += 2
    for w in work:
        toc.append((w["wip"].dev, page))
        page += section_page_count(w)
    if REPORT.get("methods"):
        toc.append(("References", page))
    for t, pg in toc:
        fig.text(0.10, y, t, fontsize=9)
        fig.text(0.60, y, str(pg), fontsize=9, ha="right"); y -= 0.02
    pdf.savefig(fig); plt.close(fig)


N_EQ_PAGES = 3


def _eq_writer(fig, y0=0.95):
    st = {"y": y0}

    def h(t):
        st["y"] -= 0.012
        fig.text(0.07, st["y"], t, fontsize=11, weight="bold", va="top")
        st["y"] -= 0.026

    def t(txt, size=8.3, indent=0.07):
        import textwrap
        for ln in textwrap.wrap(txt, 112):
            fig.text(indent, st["y"], tex(ln), fontsize=size, va="top"); st["y"] -= 0.0165

    def eq(m, size=10.5, dy=0.034):
        fig.text(0.12, st["y"], m, fontsize=size, va="top"); st["y"] -= dy
    return h, t, eq


def pick_example(work):
    best = None
    for w in work:
        for (p, (R, o)), (_, r) in zip(zip(w["inv"]["singles"], w["pre"]), w["df"].iterrows()):
            if o["layer_hint"] == "1L" and np.isfinite(o["hole_density_cm-2"]) and not o.get("weak_bands"):
                if best is None or o["hole_density_cm-2"] > best[2]["hole_density_cm-2"]:
                    best = (w, r, o)
    return best


def equations_pages(pdf, work):
    pdf.section = "Methods"
    fig = plt.figure(figsize=A4)
    fig.text(0.07, 0.965, "Methods", fontsize=15, weight="bold", va="top")
    h, t, eq = _eq_writer(fig, 0.935)
    h("1. Data")
    t("Spectra, maps and video images were read directly from the WITec .wip files.")
    eq(r"$\omega\ [\mathrm{cm^{-1}}] = 10^{7}/\lambda_{exc} - 10^{7}/\lambda$  (wavelengths in nm)")
    h("2. Preprocessing")
    t("Cosmic spikes (1 to 2 pixels wide) were removed. The background was fitted with arPLS")
    t("(smoothness 1e5) and subtracted.")
    h("3. Peak fitting")
    t("Each band (Si, D, G, 2D) was fitted with a Lorentzian:")
    eq(r"$L(\omega) = \dfrac{A}{1 + \left(\dfrac{\omega - \omega_0}{\Gamma/2}\right)^2} + c$", dy=0.055)
    t(r"$\omega_0$ = peak position, $A$ = peak height above the background, $\Gamma$ = FWHM, $c$ = small offset.")
    t("The +/- values are the fit errors.")
    h("4. FWHM")
    t("Full width at half maximum: the width of the peak at half its height. It is the fit")
    t(r"parameter $\Gamma$. As a check it was also measured directly on the data points:")
    eq(r"$dx_{1/2} = \omega_{right} - \omega_{left}$  at  $y = A/2$")
    t("Widths include about 8 cm-1 of instrument broadening (Si measures 10 instead of 3 cm-1).")
    h("5. Noise and SNR")
    t("Noise was taken from 1750 to 2300 cm-1 of the corrected spectrum, where there are no bands:")
    eq(r"$\sigma = 1.4826 \cdot \mathrm{median}\,|y - \mathrm{median}(y)|, \qquad \mathrm{SNR} = A/\sigma$")
    t("A is the peak height from the Lorentzian fit (section 3), measured from the background up.")
    t("A band counts as detected if SNR > 5. Bands with 3 < SNR < 5 are kept only if they")
    t("are statistically significant, and are marked weak (*).")
    h("6. Si calibration")
    t("Bulk Si sits at 520.7 cm-1. Each spectrum is shifted by its own Si offset:")
    eq(r"$\Delta = 520.7 - \omega_{Si}, \qquad \omega_{cal} = \omega_0 + \Delta$")
    h("7. Layer number from Raman")
    rows = [("1L", "2D FWHM < 40 and I2D/IG > 0.7"), ("2L", "2D FWHM 40 to 62, or twisted bilayer"),
            ("3L", "2D FWHM 62 to 74"), ("4L+", "2D FWHM > 74, or I2D/IG < 0.15")]
    for lab, rule in rows:
        t(f"{lab}:  {rule}", indent=0.10)
    t("Twisted bilayer: narrow, strong 2D above 2686 cm-1 while G stays below 1588 cm-1.")
    pdf.savefig(fig); plt.close(fig)

    fig = plt.figure(figsize=A4)
    h, t, eq = _eq_writer(fig, 0.965)
    h("8. Strain and doping (monolayer only)")
    t("We use the G vs 2D plot (Lee et al. 2012). The reference point is undoped, unstrained graphene")
    t("at 532 nm, (1581.6, 2668.9) cm-1 (Gebeyehu et al. 2024). Strain moves a point along slope 2.2, hole doping")
    t("along slope 0.7. Each point is split into the two steps a (strain) and b (doping):")
    eq(r"$\Delta_G = \omega_G - 1581.6, \qquad \Delta_{2D} = \omega_{2D} - 2668.9$")
    eq(r"$\Delta_G = a + b, \qquad \Delta_{2D} = 2.2\,a + 0.7\,b$")
    eq(r"$a = \dfrac{\Delta_{2D} - 0.7\,\Delta_G}{1.5}, \qquad b = \Delta_G - a$", dy=0.05)
    eq(r"$\varepsilon\,[\%] = \dfrac{a}{-69.1}, \qquad n\,[\mathrm{cm^{-2}}] = \dfrac{b}{1.04 \times 10^{-12}}$", dy=0.055)
    t("Positive strain is tensile. A valid point lies below the red (strain) line.")
    t("Constants: -69.1 cm-1 per % biaxial strain and 1.04 cm-1 per 1e12 holes/cm2 (Lee et al. 2012,")
    t("from gated graphene measurements by Das et al. 2008). Holes raise the G frequency because")
    t("they block the electron-phonon coupling that normally softens it (Pisana et al. 2007).")
    ex = pick_example(work)
    if ex:
        w, r, o = ex
        dG = o["G_pos_cal"] - CFG["wG0"]; d2 = o["2D_pos_cal"] - CFG["w2D0"]
        a_ = (d2 - CFG["slope_doping"] * dG) / (CFG["slope_strain"] - CFG["slope_doping"]); b_ = dG - a_
        h(f"9. Example: {w['wip'].dev}, {r['ID']}")
        t(f"Si = {o['Si_pos']:.2f}, so the correction is {o['Si_cal_offset']:+.2f} cm-1. "
          f"G = {o['G_pos_cal']:.2f}, 2D = {o['2D_pos_cal']:.2f} cm-1.")
        eq(rf"$\Delta_G = {dG:.2f}, \qquad \Delta_{{2D}} = {d2:.2f}$")
        eq(rf"$a = ({d2:.2f} - 0.7 \times {dG:.2f})/1.5 = {a_:.2f}, \qquad b = {b_:.2f}$")
        eq(rf"$\varepsilon = {a_ / -69.1:+.3f}\ \%, \qquad n = {b_ / 1.04e-12 / 1e13:.2f} \times 10^{{13}}\ \mathrm{{cm^{{-2}}}}$")
    h("10. Defects")
    vals = [w["df"]["ID/IG"].to_numpy(float) for w in work if len(w["df"])]
    vals += [d["ID/IG"].to_numpy(float) for w in work for _, d, _ in w["scans"]]
    allv = np.concatenate(vals) if vals else np.array([])
    allv = allv[np.isfinite(allv)]
    if allv.size:
        frac = 100 * np.mean(allv > 0)
        t(f"A D band was detected in {frac:.1f} % of all spectra (singles and maps). Median ID/IG = "
          f"{np.median(allv):.2f}, 99th percentile {np.percentile(allv, 99):.2f}.")
        t("The defect density is therefore low." if np.percentile(allv, 99) < 0.2 else
          "Where the D band appears, the defect values are listed per spectrum and in the ID/IG maps.")
    pdf.savefig(fig); plt.close(fig)


def device_intro_page(pdf, W):
    wip, inv = W["wip"], W["inv"]
    ns, nm_ = len(inv["singles"]), len(inv["scans"])
    lines = [f"File: {wip.name}.wip  |  {ns} spectr{'um' if ns == 1 else 'a'}, {nm_} map{'' if nm_ == 1 else 's'}",
             "## Results"]
    lines += ["- " + t for t in device_key_results(W)]
    if ns:
        lines += ["## Spectra",
                  f"   {'ID':<4} {'name':<34} {'Raman':<14} {'optical':<9} {'image'}"]
        for i, (p, (_, o)) in enumerate(zip(inv["singles"], W["pre"]), 1):
            lay = o["layer_hint"] + (" (twisted)" if o.get("twisted") else "")
            im = p["image"].caption if p["image"] is not None else "-"
            nm = p["label"].split(" (")[0] if p["label"].startswith("Spectrum") and "(" in p["label"] else p["label"]
            lines.append(f"   {f'S{i:02d}':<4} {nm[:34]:<34} {lay:<14} {o.get('opt_layers', '-'):<9} {im[:24]}")
    lines += ["## Maps"]
    for sc in inv["scans"]:
        sx, sy = wip.size(sc); f = wip.footprint(sc)
        lines.append(f"   Map {sc.seq:03d}: {f[1] - f[0]:.0f} x {f[3] - f[2]:.0f} µm, {sx} x {sy} points")
    page_text(pdf, f"{wip.dev}", lines, fontsize=8)


SAMPLE_COLORS = ["#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#e377c2", "#17becf"]


def mono_pixels(dfm):
    """1L map pixels with a valid strain/doping point"""
    return dfm[(dfm["layer_hint"] == "1L") & np.isfinite(dfm["G_pos_cal"]) & np.isfinite(dfm["2D_pos_cal"])]


def _limits(gs, ts):
    g, t = np.concatenate(gs), np.concatenate(ts)
    xl = (min(CFG["wG0"] - 3, np.percentile(g, 0.5) - 2), max(CFG["wG0"] + 6, np.percentile(g, 99.5) + 2))
    yl = (min(CFG["w2D0"] - 8, np.percentile(t, 0.5) - 4), max(CFG["w2D0"] + 10, np.percentile(t, 99.5) + 4))
    return xl, yl


def scatter_groups(ax, groups):
    """groups: list of (label, colour, dataframe of 1L pixels)"""
    xl, yl = _limits([d["G_pos_cal"].to_numpy() for _, _, d in groups], [d["2D_pos_cal"].to_numpy() for _, _, d in groups])
    draw_strain_doping_axes(ax, xl, yl)
    for lab, col, d in groups:
        ax.scatter(d["G_pos_cal"], d["2D_pos_cal"], s=6, color=col, alpha=0.35, edgecolors="none", zorder=3)
        gm, tm = d["G_pos_cal"].median(), d["2D_pos_cal"].median()
        ax.errorbar(gm, tm, xerr=d["G_pos_cal"].std(), yerr=d["2D_pos_cal"].std(), fmt="o", ms=9, color=col,
                    mec="k", mew=1, ecolor="k", elinewidth=0.8, capsize=3, zorder=5,
                    label=f"{lab} ({len(d)} spectra), median" + r" $\pm$ std")
    ax.legend(fontsize=7, loc="upper left")


def device_correlation_page(pdf, W, outdir):
    wip = W["wip"]
    groups = []
    for k, (sc, dfm, M) in enumerate(W["scans"]):
        d = mono_pixels(dfm)
        if len(d):
            groups.append((f"Map {sc.seq:03d}", SAMPLE_COLORS[k % len(SAMPLE_COLORS)], d))
    if not groups:
        return
    fig, ax = plt.subplots(figsize=A4L)
    scatter_groups(ax, groups)
    ax.set_title(f"{wip.dev}: G vs 2D from the maps (monolayer pixels only)")
    pdf.savefig(fig)
    fig.savefig(os.path.join(outdir, f"{wip.dev.replace(' ', '')}_G_vs_2D_maps.png"), dpi=170)
    plt.close(fig)


def comparison_pages(pdf, work, outdir):
    """All samples on one plot (maps, monolayer only), distributions and a numbers table."""
    groups, rows = [], []
    for k, W in enumerate(work):
        if not W["scans"]:
            continue
        dfm = pd.concat([d for _, d, _ in W["scans"]], ignore_index=True)
        d = mono_pixels(dfm)
        if not len(d):
            continue
        col = SAMPLE_COLORS[k % len(SAMPLE_COLORS)]
        groups.append((W["wip"].dev, col, d))
        e, n = d["strain_%"].to_numpy(float), d["hole_density_cm-2"].to_numpy(float) / 1e13
        import textwrap as _tw
        rows.append(["\n".join(_tw.wrap(W["wip"].dev, 13)), ", ".join(f"{sc.seq:03d}" for sc, _, _ in W["scans"]), f"{len(d)}",
                     f"{100 * len(d) / len(dfm):.0f}",
                     f"{d['G_pos_cal'].median():.1f}", f"{d['2D_pos_cal'].median():.1f}",
                     f"{d['2D_FWHM'].median():.1f}", f"{d['I2D/IG'].median():.2f}",
                     f"{np.nanmean(e):+.3f} $\\pm$ {np.nanstd(e):.3f}",
                     f"{np.nanmean(n):.2f} $\\pm$ {np.nanstd(n):.2f}"])
    if not groups:
        return 0
    pdf.section = "Comparison"
    fig, ax = plt.subplots(figsize=A4L)
    scatter_groups(ax, groups)
    ax.set_title("Comparison of samples: G vs 2D from the maps (monolayer pixels only)")
    pdf.savefig(fig)
    fig.savefig(os.path.join(outdir, "Comparison_G_vs_2D_maps.png"), dpi=170)
    plt.close(fig)

    fig = plt.figure(figsize=A4)
    fig.text(0.07, 0.965, "Comparison of samples (maps, monolayer only)", fontsize=14, weight="bold", va="top")
    gsp = fig.add_gridspec(3, 1, left=0.1, right=0.95, top=0.92, bottom=0.05, hspace=0.45, height_ratios=[1, 1, 0.9])
    for j, (key, lab, sc_) in enumerate((("strain_%", "Strain (%)", 1.0), ("hole_density_cm-2",
                                                                            r"Hole density ($10^{13}$ cm$^{-2}$)", 1e13))):
        ax = fig.add_subplot(gsp[j])
        allv = np.concatenate([d[key].to_numpy(float) / sc_ for _, _, d in groups])
        bins = np.linspace(np.nanpercentile(allv, 0.5), np.nanpercentile(allv, 99.5), 45)
        for name, col, d in groups:
            v = d[key].to_numpy(float) / sc_
            ax.hist(v, bins=bins, color=col, alpha=0.5, label=name, weights=np.full(len(v), 100.0 / len(v)))
        ax.set_xlabel(lab); ax.set_ylabel("% of 1L spectra"); ax.legend(fontsize=8)
    ax = fig.add_subplot(gsp[2]); ax.axis("off")
    hdr = ["sample", "maps", "1L\nspectra", "1L\n(%)", "G\n(cm-1)", "2D\n(cm-1)", "2D FWHM\n(cm-1)", "I2D/IG",
           "strain (%)\nmean +/- std", "holes (1e13 cm-2)\nmean +/- std"]
    t = ax.table(cellText=rows, colLabels=[tex(h) for h in hdr], loc="upper center", cellLoc="center",
                 colWidths=[0.15, 0.06, 0.07, 0.05, 0.08, 0.08, 0.09, 0.07, 0.17, 0.18])
    t.auto_set_font_size(False); t.set_fontsize(7); t.scale(1, 2.2)
    for (i, j), c in t.get_celld().items():
        if i == 0:
            c.set_facecolor("#dde6f0")
    ax.text(0.0, 0.02, tex("G, 2D, 2D FWHM and I2D/IG are medians. Only monolayer pixels are used, as strain and "
                           "doping are only valid for 1L."), fontsize=7.5, transform=ax.transAxes, color="0.3")
    pdf.savefig(fig); plt.close(fig)
    return 2


# ============================================================================
# 6. MAIN
# ============================================================================
def refresh_hints(df, M):
    """re-apply the current layer rules and strain/doping validity to cached fit tables"""
    e_, n_, a_, b_ = strain_doping(df["G_pos_cal"].to_numpy(float), df["2D_pos_cal"].to_numpy(float))
    df["strain_%_raw"], df["hole_density_raw_cm-2"], df["dG_strain"], df["dG_doping"] = e_, n_, a_, b_
    hints, eps, nn = [], [], []
    for _, r in df.iterrows():
        cal = r["Si_cal_offset"] if np.isfinite(r["Si_cal_offset"]) else 0.0
        fG = dict(ok=np.isfinite(r["G_pos"]), x0=r["G_pos"])
        f2 = dict(ok=np.isfinite(r["2D_pos"]), w=r["2D_FWHM"])
        ratio = r["I2D/IG"] if np.isfinite(r["I2D/IG"]) else 0.0
        h = layer_hint(f2, ratio, fG, r["2D_pos_cal"], cal)
        hints.append(h)
        ok = h == "1L" and np.isfinite(r.get("strain_%_raw", np.nan))
        eps.append(r["strain_%_raw"] if ok else np.nan)
        nn.append(r["hole_density_raw_cm-2"] if ok else np.nan)
    df["layer_hint"], df["strain_%"], df["hole_density_cm-2"] = hints, eps, nn
    sy, sx = M["layer_hint"].shape
    for c in ("layer_hint", "strain_%", "hole_density_cm-2"):
        M[c] = df[c].to_numpy().reshape(sy, sx)
    return df, M


_SCAN_STATE = dict(done=0, total=1, label="")


def process_scan(wip, scan, cache_dir=None):
    import pickle
    cp = os.path.join(cache_dir, f"cache_{wip.name}_{scan.seq:03d}.pkl") if cache_dir else None
    if cp and os.path.exists(cp):
        print(f"    using cached fits {cp}")
        with open(cp, "rb") as fh:
            return refresh_hints(*pickle.load(fh))
    data, shift = wip.graph_data(scan)
    sy, sx, n = data.shape
    rows, ycs = [], []
    t0 = __import__("time").time()
    for iy in range(sy):
        for ix in range(sx):
            R = process_spectrum(shift, data[iy, ix])
            o = derive(R, wip.excitation)
            w = wip.to_world(scan.tf_id, [[ix, iy]])[0]
            o = {k: v for k, v in o.items() if not k.endswith("_halfmax_x")}
            o.update(ix=ix, iy=iy, x_um=w[0], y_um=w[1])
            rows.append(o); ycs.append(R["yc"].astype(np.float32))
        done = (iy + 1) * sx
        el = __import__("time").time() - t0
        if PROGRESS is not None:
            _SCAN_STATE["done"] += sx
            _progress(_SCAN_STATE["done"] / max(_SCAN_STATE["total"], 1),
                      f"Fitting {_SCAN_STATE['label']}: {done}/{sx * sy} spectra")
        print(f"\r    {scan.caption}: {done}/{sx * sy} px  ({el:.0f}s, ~{el / done * (sx * sy - done):.0f}s left)",
              end="", flush=True)
    print()
    df = pd.DataFrame(rows)
    M = {c: df[c].to_numpy().reshape(sy, sx) for c in df.columns}
    M["layer_hint"] = df["layer_hint"].to_numpy().reshape(sy, sx)
    M["_x"] = R["x"]; M["_yc"] = np.array(ycs).reshape(sy, sx, -1)
    if cp:
        with open(cp, "wb") as fh:
            pickle.dump((df, M), fh)
    return df, M


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("-o", "--out", default="raman_results")
    ap.add_argument("--no-maps", action="store_true", help="skip large-area scans (fast)")
    ap.add_argument("--only-scan", type=int, default=None,
                    help="only fit scan with this object number and cache it (e.g. 46), then exit")
    ap.add_argument("--title", default=REPORT["title"])
    ap.add_argument("--authors", default="Yazan Sarhan, Muhammad Mahmood")
    ap.add_argument("--affiliation", default="Technion")
    ap.add_argument("--names", default="", help="comma separated device names, in file order")
    ap.add_argument("--methods", action="store_true", help="include the methods/equations and references pages")
    ap.add_argument("--no-singles", default="",
                    help="comma separated file numbers (1 = first file) whose single spectra are left out")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.only_scan is not None:
        for path in args.files:
            wip = WipFile(path)
            for s in build_inventory(wip)["scans"]:
                if s.seq == args.only_scan:
                    process_scan(wip, s, args.out)
        return
    names = [n.strip() for n in args.names.split(",")] if args.names else None
    run_report(args.files, args.out, title=args.title, authors=args.authors, affiliation=args.affiliation,
               device_names=names, maps=not args.no_maps, methods=args.methods,
               singles=[str(k + 1) not in args.no_singles.split(",") for k in range(len(args.files))])


def run_report(files, out, title=None, authors="", affiliation="", device_names=None, maps=True, methods=False,
               singles=None, layer_overrides=None, maps_mono=True, material="Graphene", substrate="SiO2/Si"):
    """singles: optional list of booleans, one per file; False drops that file's single spectra
    (for example test or focusing shots taken before a map)."""
    """Full analysis + PDF + Excel. Returns dict with paths and key results."""
    os.makedirs(out, exist_ok=True)
    if (material, substrate) not in SUPPORTED:
        raise ValueError(f"{material} on {substrate} is not supported yet. Supported: "
                         + ", ".join(f"{m} on {s_}" for m, s_ in SUPPORTED))
    REPORT.update(title=title or REPORT["title"], authors=authors or "", affiliation=affiliation or "",
                  methods=bool(methods), material=material, substrate=substrate)
    args = argparse.Namespace(files=list(files), out=out, no_maps=not maps)
    all_single, spectra_cols, scan_tables = [], {}, {}
    # ---------------- pass 1: compute everything ----------------
    work = []
    # progress bookkeeping: singles count as 30 spectra each (cheap), map pixels as 1
    _SCAN_STATE.update(done=0, total=1, label="")
    wips = [WipFile(p) for p in args.files]
    invs = [build_inventory(w) for w in wips]
    for k_, inv_ in enumerate(invs):
        if singles is not None and k_ < len(singles) and not singles[k_]:
            inv_["singles"] = []
    tot = 0
    for w_, inv_ in zip(wips, invs):
        tot += 30 * len(inv_["singles"])
        if not args.no_maps:
            tot += sum(int(np.prod(w_.size(sc))) for sc in inv_["scans"])
    _SCAN_STATE["total"] = max(tot, 1)
    for k, path in enumerate(args.files, 1):
        print(f"Reading {path}")
        wip = wips[k - 1]
        wip.dev = (device_names[k - 1] if device_names and k - 1 < len(device_names) and device_names[k - 1]
                   else f"Device {k}")
        inv = invs[k - 1]
        _progress(_SCAN_STATE["done"] / _SCAN_STATE["total"], f"{wip.dev}: aligning images")
        register_stitches(wip, inv)
        verdict, nb, na = workflow_verdict(inv["singles"])
        pre = []
        # repeated shots on the same point (stage position within 0.2 um): keep one spot, the last shot
        groups = []
        for p in inv["singles"]:
            for g_ in groups:
                if np.hypot(*(np.asarray(g_[0]["pos"]) - p["pos"])) < 0.2:
                    g_.append(p)
                    break
            else:
                groups.append([p])
        merged = []
        for g_ in groups:
            p = dict(g_[-1])
            if len(g_) > 1:
                earlier = ", ".join(f"{q['obj'].seq:03d}" for q in g_[:-1])
                p["label"] = f"{p['label']} (same point as {earlier}, kept once)"
            merged.append(p)
        inv["singles"] = merged
        for p in inv["singles"]:
            data, shift = wip.graph_data(p["obj"])
            R = process_spectrum(shift, data[0, 0])
            pre.append((R, derive(R, wip.excitation)))
            _SCAN_STATE["done"] += 30
            _progress(_SCAN_STATE["done"] / _SCAN_STATE["total"], f"{wip.dev}: fitting single spectra")
        si_med = np.nanmedian([o["Si_height"] for _, o in pre])
        for p, (R, o) in zip(inv["singles"], pre):
            o["Si_rel"] = o["Si_height"] / si_med if si_med else np.nan
            o["low_signal"] = bool(np.isfinite(o["Si_rel"]) and o["Si_rel"] < CFG["low_signal_frac"]
                                   and "000" not in p["label"])
        # layer numbers the user set by hand (e.g. checked optically), keyed by (device name, "S01")
        for i_, (p, (R, o)) in enumerate(zip(inv["singles"], pre), 1):
            lab_ = (layer_overrides or {}).get((wip.dev, f"S{i_:02d}"))
            if lab_:
                o["layer_auto"] = o["layer_hint"] + (" (twisted)" if o.get("twisted") else "")
                o["layer_hint"], o["twisted"], o["layer_by_user"] = lab_, False, True
        scans = []
        if not args.no_maps:
            for sc in inv["scans"]:
                print(f"Scan {sc.caption} in {wip.name}")
                _SCAN_STATE["label"] = f"{wip.dev}, map {sc.seq:03d}"
                dfm, M = process_scan(wip, sc, args.out)
                scans.append((sc, dfm, M))
                scan_tables[f"{wip.name}|{sc.caption.split('--Spec')[0]}"] = dfm
        work.append(dict(wip=wip, inv=inv, verdict=verdict, nb=nb, na=na, pre=pre, df=None, scans=scans))

    global OPT
    try:
        OPT = OpticalModel(work)
        if len(OPT.cal) < 3:                 # too few Raman spots on single video images to calibrate
            raise ValueError("not enough calibration spots")
    except ValueError:
        OPT = None
    # spots without a usable video image get their optical layer from the stitch
    for W_ in work:
        for p, (R, o) in zip(W_["inv"]["singles"], W_["pre"]):
            if OPT is None or p["image"] is None:
                o["opt_contrast_%"] = np.nan
                o["opt_layers"] = layer_at(W_["wip"], p["stitch"], p["pos"]) if p["stitch"] is not None else "no image"
        # share of each optical class inside every map
        for sc, dfm, M in W_["scans"]:
            fp_ = W_["wip"].footprint(sc)
            st_ = best_stitch(W_["wip"], W_["inv"], ((fp_[0] + fp_[1]) / 2, (fp_[2] + fp_[3]) / 2))
            if st_ is None:
                continue
            pts = dfm[["x_um", "y_um"]].to_numpy()
            dfm["opt_layers"] = [layer_at(W_["wip"], st_, q, r_um=0.3) for q in pts]
    # Maps are taken on monolayer areas only: every map spectrum that shows graphene (G and 2D found) is
    # treated as 1L, unless the optical image shows something else at that point (substrate, fold, dirt).
    # The Raman layer rule is kept as "layer_raman" for reference.
    if maps_mono:
        for W_ in work:
            for k_, (sc, dfm, M) in enumerate(W_["scans"]):
                dfm["layer_raman"] = dfm["layer_hint"]
                has = np.isfinite(dfm["G_pos"]) & np.isfinite(dfm["2D_pos"])
                ok_opt = dfm["opt_layers"].eq("1L") if "opt_layers" in dfm else True
                mono = has & ok_opt
                dfm["layer_hint"] = np.where(mono, "1L", np.where(has, "excluded", "no graphene"))
                e_, n_, a_, b_ = strain_doping(dfm["G_pos_cal"].to_numpy(float), dfm["2D_pos_cal"].to_numpy(float))
                dfm["strain_%_raw"], dfm["hole_density_raw_cm-2"], dfm["dG_strain"], dfm["dG_doping"] = e_, n_, a_, b_
                dfm["strain_%"] = np.where(mono, dfm["strain_%_raw"], np.nan)
                dfm["hole_density_cm-2"] = np.where(mono, dfm["hole_density_raw_cm-2"], np.nan)
                sy_, sx_ = M["layer_hint"].shape
                for c in ("layer_hint", "strain_%", "hole_density_cm-2"):
                    M[c] = dfm[c].to_numpy().reshape(sy_, sx_)
                W_["scans"][k_] = (sc, dfm, M)
    REPORT["maps_mono"] = bool(maps_mono)
    for W_ in work:
        wip, inv = W_["wip"], W_["inv"]
        recs = []
        for i, (p, (R, o)) in enumerate(zip(inv["singles"], W_["pre"]), 1):
            o_x = {kk: v for kk, v in o.items() if not kk.endswith("_halfmax_x")}
            recs.append(dict(device=wip.dev, file=wip.name, ID=f"S{i:02d}", object=f"#{p['obj'].seq:03d}",
                             label=p["label"], time=p["obj"].time, x_um=p["pos"][0], y_um=p["pos"][1],
                             image=p["image"].caption if p["image"] is not None else "",
                             **o_x))
            spectra_cols[f"{wip.name}|S{i:02d} {p['label']}"] = (R["x"], R["yc"], R["y"], R["base"])
        W_["df"] = pd.DataFrame(recs)
        all_single.append(W_["df"])

    # ---------------- pass 2: report ----------------
    _progress(0.97, "Writing the PDF report")
    pdf_path = os.path.join(args.out, "Raman_report.pdf")
    with PdfPages(pdf_path) as raw_pdf:
        pdf = NumberedPdf(raw_pdf)
        title_page(pdf, work, args)
        if REPORT.get("methods"):
            equations_pages(pdf, work)
            if OPT is not None:
                optical_calibration_page(pdf)
        comparison_pages(pdf, work, args.out)
        for W_ in work:
            wip, inv, df = W_["wip"], W_["inv"], W_["df"]
            pdf.section = f"{wip.dev} ({wip.name})"
            device_intro_page(pdf, W_)
            overview_page(pdf, wip, inv, args.out)
            df = df.copy()
            df["layer_disp"] = [h + (" tw" if tw else "") for h, tw in zip(df["layer_hint"], df["twisted"])] if len(df) else []
            cols = ["ID", "label", "G_pos_cal", "G_FWHM", "2D_pos_cal", "2D_FWHM", "I2D/IG",
                    "layer_disp", "opt_layers"]
            f = {"G_pos_cal": "{:.1f}", "G_FWHM": "{:.1f}", "2D_pos_cal": "{:.1f}", "2D_FWHM": "{:.1f}",
                 "2D_dx_halfmax": "{:.1f}", "I2D/IG": "{:.2f}", "ID/IG": "{:.3f}", "strain_%": "{:+.3f}",
                 "hole_density_cm-2": "{:.2e}", "label": "{:.34}", "opt_contrast_%": "{:.1f}", "twisted": "{}"}
            if len(df):
                table_page(pdf, f"{wip.dev}: summary (positions and widths in cm-1, Si corrected; tw = twisted)", df, cols, f)
            device_correlation_page(pdf, W_, args.out)
            for i, (p, (R, o)) in enumerate(zip(inv["singles"], W_["pre"]), 1):
                single_page(pdf, wip, p, R, o, i)
            for sc, dfm, M in W_["scans"]:
                scan_pages(pdf, wip, inv, sc, M, args.out)
        if REPORT.get("methods"):
            pdf.section = "References"
            page_text(pdf, "References", METHODS_TEXT, fontsize=9)

    # ---------------- Excel ----------------
    xl = os.path.join(args.out, "Raman_results.xlsx")
    with pd.ExcelWriter(xl, engine="openpyxl") as W:
        singles = pd.concat(all_single, ignore_index=True)
        singles.to_excel(W, sheet_name="Single spectra", index=False)
        for key, df in scan_tables.items():
            fn, sc = key.split("|")
            dv = [w_["wip"].dev for w_ in work if w_["wip"].name == fn][0].replace("Device ", "D")
            nm = (dv + " " + sc)[:31]
            df.drop(columns=[c for c in df.columns if c.startswith("_")]).to_excel(W, sheet_name=nm, index=False)
        # corrected spectra, one sheet per file
        byfile = {}
        for k, (x, yc, y, b) in spectra_cols.items():
            fn, lab = k.split("|")
            byfile.setdefault(fn, {"Raman shift (cm-1)": x})[lab[:60]] = yc
        for fn, d in byfile.items():
            dv = [w_["wip"].dev for w_ in work if w_["wip"].name == fn][0].replace("Device ", "D")
            nm = ("Spectra " + dv)[:31]
            pd.DataFrame({k: pd.Series(v) for k, v in d.items()}).to_excel(W, sheet_name=nm, index=False)
        reg = [dict(file=w_["wip"].name, stitch=a, video_image=b, dx_um=c, dy_um=d, match_score=e)
               for w_ in work for a, b, c, d, e in getattr(w_["wip"], "reg_table", [])]
        if reg:
            pd.DataFrame(reg).to_excel(W, sheet_name="Image registration", index=False)
        pd.DataFrame({"References": METHODS_TEXT}).to_excel(W, sheet_name="References", index=False)
        for ws in W.book.worksheets:
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = min(
                    max(len(str(c.value)) if c.value is not None else 0 for c in col[:60]) + 2, 45)
            ws.freeze_panes = "A2"
    print(f"\nDone.\n  {pdf_path}\n  {xl}")
    _progress(1.0, "Done")
    return dict(pdf=pdf_path, xlsx=xl,
                results={w_["wip"].dev: device_key_results(w_) for w_ in work},
                files={w_["wip"].dev: w_["wip"].name for w_ in work})


METHODS_TEXT = [
    "1. Gebeyehu Z. M. et al., Adv. Mater. 36, 2404590 (2024). Reference point at 532 nm (1581.6, 2668.9 cm-1).",
    "2. Lee J. E. et al., Nat. Commun. 3, 1024 (2012). Strain and doping slopes and conversion factors.",
    "3. Das A. et al., Nat. Nanotechnol. 3, 210 (2008). Raman of gated graphene.",
    "4. Pisana S. et al., Nat. Mater. 6, 198 (2007). Doping and the G band.",
    "5. Ferrari A. C. et al., Phys. Rev. Lett. 97, 187401 (2006). Raman and layer number.",
    "6. Baek S.-J. et al., Analyst 140, 250 (2015). arPLS background.",
]

if __name__ == "__main__":
    main()
