"""Mesh hair for the browser version's figures, step 2 of 3 (tools/web_hair.sh runs all of them): strands to ribbons.

    tools/polychromy_venv/bin/python tools/web_hair.py <figure>        Hadrian, GuardA, GuardB, Gladiator

The web's mobile renderer draws no strand grooms. This turns the grooms the Mac version wears (ue/scripts/emperor.py LIB_GROOMS
and the figures' own) into one opaque mesh a figure, in three layers:
1. the hair painted into a web copy of the head's skin (T_Web<name>_Head_BC): brows, stubble, the fading hairline;
2. a closed shell over the hair's roots at 0.7 of the local hair's height, its rim under the skin, with every strand drawn into
   its texture (T_Web<name>_Hair: red the shade, green the grey), so neither skin nor sky shows between the ribbons;
3. ribbons: an even choice of the strands themselves, simplified and widened, with normals turned towards the skin's.
Opaque on purpose: a phone draws with 4x MSAA and no temporal smoothing, where cut-out cards shimmer.

A library strand moves from the head it was made on to the figure's as the groom binding does: its root by UV (every MetaHuman
face shares its UVs), its shape by the rigid fit of the skin round the root. Hair is pressed down under a wreath or a helmet,
and left to the painted skin where the neck slides under the head (the mesh hangs on the head bone; the jaw, the lips and
the brows do not move in these animations). Vertex colour: red the shade, green the grey, blue 1 on ribbons and 0 on the
shell (no highlight), alpha 0 on a helmet's crest.

Reads and writes assets/emperor/web_hair (not in the repository: MetaHuman-derived): work/ holds the strands, the heads and the
animations' reach (ue/scripts/web_hair.py export, blender/web_hair.py prepare); blender/web_hair.py finish makes the FBX files.
"""

import json
import os
import struct
import sys
import time

import numpy as np
import scipy.sparse as sp
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "assets", "emperor", "web_hair", "")
L = os.path.join(OUT, "work", "")

FIG = dict(
    Hadrian=dict(
        sk="SK_Hadrian",
        head="T_Hadrian_Head_BC",
        move=("Hadrian_Idle", "Hadrian_Salute"),
        block=("Gold",),
        sets=[("scalp", "Hair_S_Coil"), ("beard", "Beard_M_Curly"), ("lip", "Mustache_S_Full"), ("brow", "Eyebrows_M_Full")],
    ),
    GuardA=dict(
        sk="SK_GuardA",
        head="T_GuardA_Head_BC",
        move=("GuardA_Idle",),
        block=("Iron", "Bronze"),
        crest="GuardA_Crest",
        count=dict(scalp=520),
        sets=[("scalp", "GuardA_Hair"), ("beard", "Beard_S_Curly"), ("lip", "Mustache_S_Curly"), ("brow", "Eyebrows_M_Natural")],
    ),
    GuardB=dict(
        sk="SK_GuardB",
        head="T_GuardB_Head_BC",
        move=("GuardB_Idle",),
        block=("Iron", "Bronze"),
        crest="GuardB_Crest",
        count=dict(scalp=620),
        sets=[("scalp", "GuardB_Hair"), ("beard", "Beard_S_Curly"), ("lip", "Mustache_S_Full"), ("brow", "Eyebrows_M_Full")],
    ),
    # the net fighter, the one bare head: cropped strands over his painted scalp, both grooms made on his own mesh
    Gladiator=dict(sk="SK_Gladiator", count=dict(scalp=2600, brow=300), sets=[("scalp", "Glad_Hair"), ("brow", "Glad_Brows")]),
)
# per part: ribbons at LOD0, width cm, simplification tolerance cm
RIB = dict(scalp=(2800, 0.12, 0.10), beard=(1800, 0.09, 0.065), lip=(420, 0.055, 0.03), brow=(260, 0.035, 0.03))
LODS = ((1.0, 1.0, 1.0), (0.42, 1.7, 2.0), (0.13, 3.2, 3.5), (0, 1, 1))  # share of ribbons, width, tolerance
# the shade: LIGHT x (depth in the hair x the strand's own tone) ** CONTRAST; the shell's; how strongly the brows are painted
LIGHT = dict(scalp=0.50, beard=0.85, lip=0.75, brow=0.8)
CONTRAST = dict(scalp=2.0, beard=1.1, lip=1.0, brow=1.0)
SHELL_SHADE = dict(scalp=0.17, beard=0.55, lip=0.55, brow=0.55)
BROW_PAINT = 0.3
GAIN = dict(scalp=0.8, beard=1.25, lip=1.2, brow=1.0)
THICK = dict(scalp=1.0, beard=0.7, lip=0.1, brow=0.05)
RES = 2048


def read_cgs(path):
    """strands (list of (n, 3) arrays, Unreal cm) and radii (list of (n,) arrays), all groups together"""
    b = open(path, "rb").read()
    assert b[:4] == b"CGS1", path
    k = 4
    (groups,) = struct.unpack_from("<i", b, k)
    k += 4
    strands, radii = [], []
    for _ in range(groups):
        curves, points = struct.unpack_from("<ii", b, k)
        k += 8
        counts = np.frombuffer(b, "<i4", curves, k)
        k += 4 * curves
        pts = np.frombuffer(b, "<f4", points * 4, k).reshape(points, 4)
        k += 16 * points
        off = np.concatenate([[0], np.cumsum(counts)])
        for c in range(curves):
            strands.append(pts[off[c] : off[c + 1], :3].astype(np.float64))
            radii.append(pts[off[c] : off[c + 1], 3].astype(np.float64))
    return strands, radii


def head(n):
    d = np.load(L + n + ".npz")
    m = d["m"] == 0
    return dict(p=d["p"], t=d["t"][m], uv=d["uv"][m], all=d)


def uv_grid(uv, res=2048):
    """triangle id per texel of the UV square (the figure's own map), -1 outside"""
    g = np.full((res, res), -1, np.int32)
    e = 1e-4
    q = uv * res - 0.5
    lo = np.floor(q.min(1)).astype(int)
    hi = np.ceil(q.max(1)).astype(int)
    for i in range(len(uv)):
        x0, y0 = np.maximum(lo[i], 0)
        x1, y1 = np.minimum(hi[i], res - 1)
        if x1 < x0 or y1 < y0:
            continue
        X, Y = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        a, b, c = q[i]
        d = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(d) < 1e-12:
            continue
        w1 = ((X - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (Y - a[1])) / d
        w2 = ((b[0] - a[0]) * (Y - a[1]) - (X - a[0]) * (b[1] - a[1])) / d
        k = (w1 >= -e) & (w2 >= -e) & (w1 + w2 <= 1 + e)
        g[y0 : y1 + 1, x0 : x1 + 1][k] = i
    return g


def bary2(uvt, q):
    a, b, c = uvt[:, 0], uvt[:, 1], uvt[:, 2]
    d = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    d = np.where(abs(d) < 1e-14, 1e-14, d)
    w1 = ((q[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (q[:, 1] - a[:, 1])) / d
    w2 = ((b[:, 0] - a[:, 0]) * (q[:, 1] - a[:, 1]) - (q[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])) / d
    return np.c_[1 - w1 - w2, w1, w2]


def by_uv(h, g, uv):
    r = g.shape[0]
    ij = np.clip((uv * r).astype(int), 0, r - 1)
    t = g[ij[:, 1], ij[:, 0]]
    miss = t < 0
    if miss.any():
        fy, fx = np.where(g >= 0)
        k = cKDTree(np.c_[fx, fy])
        _, n = k.query(ij[miss])
        t[miss] = g[fy[n], fx[n]]
    w = np.clip(bary2(h["uv"][t], uv), 0, 1)
    w /= w.sum(1, keepdims=True)
    return t, w, np.einsum("nk,nkd->nd", w, h["p"][h["t"][t]])


def closest(p, t, q, k=12):
    """nearest point of the skin to each q: triangle, barycentric, point"""
    c = p[t].mean(1)
    _, n = cKDTree(c).query(q, k=k)
    best = np.full(len(q), 1e9)
    bt = np.zeros(len(q), int)
    bw = np.zeros((len(q), 3))
    for j in range(k):
        T = p[t[n[:, j]]]
        a = T[:, 0]
        ab = T[:, 1] - a
        ac = T[:, 2] - a
        ap = q - a
        d00 = (ab * ab).sum(1)
        d01 = (ab * ac).sum(1)
        d11 = (ac * ac).sum(1)
        d20 = (ap * ab).sum(1)
        d21 = (ap * ac).sum(1)
        de = d00 * d11 - d01 * d01
        de = np.where(de < 1e-14, 1e-14, de)
        v = (d11 * d20 - d01 * d21) / de
        w = (d00 * d21 - d01 * d20) / de
        W = np.clip(np.c_[1 - v - w, v, w], 0, None)
        W /= W.sum(1, keepdims=True)
        P = np.einsum("nk,nkd->nd", W, T)
        d = np.linalg.norm(P - q, axis=1)
        m = d < best
        best[m] = d[m]
        bt[m] = n[m, j]
        bw[m] = W[m]
    return bt, bw, np.einsum("nk,nkd->nd", bw, p[t[bt]]), best


def vnormals(p, t):
    n = np.zeros_like(p)
    f = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    # vertices split at UV seams share their normal
    key = np.unique(np.round(p, 3), axis=0, return_inverse=True)[1].ravel()
    s = np.zeros((key.max() + 1, 3))
    for k in range(3):
        np.add.at(s, key[t[:, k]], f)
    n = s[key]
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def orient(h):
    """winding so that face normals point out of the head"""
    c = h["p"][h["t"]]
    f = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
    m = c.mean(1)
    o = ((m - m.mean(0)) * f).sum()
    if o < 0:
        h["t"] = h["t"][:, ::-1]
        h["uv"] = h["uv"][:, ::-1]
    return h


_G = {}


def fig(n):
    if n not in _G:
        h = orient(head(n))
        h["g"] = uv_grid(h["uv"])
        h["n"] = vnormals(h["p"], h["t"])
        _G[n] = h
    return _G[n]


def heads():
    return dict(l.split() for l in open(L + "heads.txt"))


def transfer(groom, figure):
    s, r = read_cgs(L + groom + ".cgs")
    src = fig(heads()[groom]) if groom in heads() else None
    dst = fig(figure)
    if src is None:  # made on the figure itself
        cnt = np.array([len(q) for q in s])
        off = np.r_[0, np.cumsum(cnt)]
        P = np.concatenate(s)
        t, w, pt, d = closest(dst["p"], dst["t"], P[off[:-1]])
        return dict(
            p=P,
            off=off,
            cnt=cnt,
            r=np.concatenate(r),
            sid=np.repeat(np.arange(len(s)), cnt),
            uv=np.einsum("nk,nkd->nd", w, dst["uv"][t]),
            root=pt,
            info=dict(root_off_mm=float(np.median(d) * 10)),
        )
    cnt = np.array([len(q) for q in s])
    off = np.r_[0, np.cumsum(cnt)]
    P = np.concatenate(s)
    R = np.concatenate(r)
    roots = P[off[:-1]]
    t, w, pt, d = closest(src["p"], src["t"], roots)
    uv = np.einsum("nk,nkd->nd", w, src["uv"][t])
    tt, tw, tp = by_uv(dst, dst["g"], uv)
    # vertex map source -> target
    sv = np.unique(src["t"])
    inv = np.full(len(src["p"]), -1)
    inv[sv] = np.arange(len(sv))
    vu = np.zeros((len(src["p"]), 2))
    vu[src["t"].ravel()] = src["uv"].reshape(-1, 2)
    _, _, vt = by_uv(dst, dst["g"], vu[sv])
    vs = src["p"][sv]
    k = cKDTree(vs)
    near = k.query(roots, k=60)[1]
    A = vs[near]
    B = vt[near]
    a0 = A.mean(1)
    b0 = B.mean(1)
    H = np.einsum("nki,nkj->nij", B - b0[:, None], A - a0[:, None])
    U, S, V = np.linalg.svd(H)
    D = np.eye(3)[None].repeat(len(U), 0)
    D[:, 2, 2] = np.sign(np.linalg.det(U @ V))
    Q = U @ D @ V
    fit = np.linalg.norm(np.einsum("nij,nkj->nki", Q, A - a0[:, None]) - (B - b0[:, None]), axis=2).mean()
    sid = np.repeat(np.arange(len(s)), cnt)
    # a root sits as far off (or under) the skin as on its own head
    N = np.einsum("nij,nj->ni", Q, roots - pt)
    out = np.einsum("nij,nj->ni", Q[sid], P - roots[sid]) + (tp + N)[sid]
    info = dict(root_off_mm=float(np.median(d) * 10), fit_mm=float(fit * 10), shift=(tp - roots).mean(0))
    return dict(p=out, off=off, cnt=cnt, r=R, sid=sid, uv=uv, root=tp, tri=tt, w=tw, info=info)


def on_skin(groom, figure):
    """transfer() with every point's height over the figure's skin, its place in the UV square and the skin's normal"""
    h = fig(figure)
    x = transfer(groom, figure)
    n = len(x["p"])
    H = np.empty(n)
    UV = np.empty((n, 2))
    N = np.empty((n, 3))
    for i in range(0, n, 200000):
        s = slice(i, i + 200000)
        bt, bw, pp, d = closest(h["p"], h["t"], x["p"][s], 8)
        nn = norm(np.einsum("nk,nkd->nd", bw, h["n"][h["t"][bt]]))
        sg = ((x["p"][s] - pp) * nn).sum(1)
        H[s] = np.where(sg < 0, -d, d)
        UV[s] = np.einsum("nk,nkd->nd", bw, h["uv"][bt])
        N[s] = nn
    print(groom, {k: v for k, v in x["info"].items() if k != "shift"})
    return dict(p=x["p"], off=x["off"], h=H, uv=UV, n=N, ruv=x["uv"])


def norm(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)


def sm(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def surface(h):
    """the skin welded across its UV seams: positions, triangles, corner uv"""
    k, i, inv = np.unique(np.round(h["p"], 3), axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    return h["p"][i], inv[h["t"]], h["n"][i]


def subdivide(p, t, uv):
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    u, inv = np.unique(e, axis=0, return_inverse=True)
    inv = inv.ravel()
    n = len(t)
    a, b, c = inv[:n] + len(p), inv[n : 2 * n] + len(p), inv[2 * n :] + len(p)
    P = np.r_[p, (p[u[:, 0]] + p[u[:, 1]]) / 2]
    ua, ub, uc = (uv[:, 0] + uv[:, 1]) / 2, (uv[:, 1] + uv[:, 2]) / 2, (uv[:, 2] + uv[:, 0]) / 2
    T = np.concatenate([np.c_[t[:, 0], a, c], np.c_[a, t[:, 1], b], np.c_[c, b, t[:, 2]], np.c_[a, b, c]])
    U = np.concatenate([np.stack([uv[:, 0], ua, uc], 1), np.stack([ua, uv[:, 1], ub], 1), np.stack([uc, ub, uv[:, 2]], 1), np.stack([ua, ub, uc], 1)])
    return P, T, U


def smooth(t, n, x, it, lam=0.5):
    A = sp.coo_matrix(
        (
            np.ones(6 * len(t)),
            (np.r_[t[:, 0], t[:, 1], t[:, 1], t[:, 2], t[:, 2], t[:, 0]], np.r_[t[:, 1], t[:, 0], t[:, 2], t[:, 1], t[:, 0], t[:, 2]]),
        ),
        (n, n),
    ).tocsr()
    A.data[:] = 1
    D = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1))
    A = D @ A
    for _ in range(it):
        x = x * (1 - lam) + lam * (A @ x)
    return x


def rdp(q, tol):
    keep = np.zeros(len(q), bool)
    keep[[0, -1]] = True
    st = [(0, len(q) - 1)]
    while st:
        a, b = st.pop()
        if b <= a + 1:
            continue
        d = q[b] - q[a]
        l = d @ d
        r = q[a + 1 : b] - q[a]
        s = np.clip((r @ d) / l, 0, 1) if l > 1e-12 else np.zeros(len(r))
        e = ((r - s[:, None] * d) ** 2).sum(1)
        k = e.argmax()
        if e[k] > tol * tol:
            m = a + 1 + k
            keep[m] = True
            st += [(a, m), (m, b)]
    return q[keep], np.where(keep)[0]


def crest(g, L_):
    """a helmet's plume: three upright sheets through the strands (the middle and either side) and ribbons over them"""
    r = np.random.default_rng(11)
    st, _ = read_cgs(L + g + ".cgs")
    m = 11
    q = np.array([np.stack([np.interp(np.linspace(0, 1, m), np.linspace(0, 1, len(a)), a[:, k]) for k in range(3)], 1) for a in st])
    ay = q[:, 0, 1]
    nb = (26, 16, 10, 7)[L_]
    ns = (6, 4, 3, 3)[L_]
    ed = np.quantile(ay, np.linspace(0, 1, nb + 1))
    V = []
    T = []
    N = []
    U = []
    C = []
    base = 0
    iu = np.linspace(0, m - 1, ns).round().astype(int)
    for side in (-1, 0, 1) if L_ < 2 else (-1, 1):
        rows = []
        for b in range(nb + 1):
            lo, hi = ed[max(b - 1, 0)], ed[min(b + 1, nb)]
            k = (ay >= lo) & (ay <= hi)
            z = q[k][:, iu]
            c = np.median(z, 0)
            sx = z[:, :, 0].std(0)
            c[:, 0] += side * sx * 0.9
            c[-1] = c[-1] * 0.75 + c[-2] * 0.25
            rows.append(c)
        R = np.array(rows)
        v = R.reshape(-1, 3)
        a = np.arange((nb + 1) * ns).reshape(nb + 1, ns)
        t = np.r_[
            np.c_[a[:-1, :-1].ravel(), a[1:, :-1].ravel(), a[1:, 1:].ravel()], np.c_[a[:-1, :-1].ravel(), a[1:, 1:].ravel(), a[:-1, 1:].ravel()]
        ]
        up = norm(R[:, -1] - R[:, 0])
        n = norm(np.repeat(up[:, None], ns, 1) * 0.45 + np.array([side * 1.0, 0, 0]) + 1e-6)
        w = np.tile(np.linspace(0, 1, ns), nb + 1)
        V.append(v)
        T.append(t + base)
        N.append(n.reshape(-1, 3))
        U.append(np.c_[np.repeat(np.linspace(0, 0.98, nb + 1), ns), np.full(len(v), 0.012)])
        C.append(np.c_[0.22 + 0.35 * w, np.zeros(len(v)), np.zeros(len(v)), np.zeros(len(v))])
        base += len(v)
    nr = (900, 380, 130, 40)[L_]
    wd = (0.11, 0.2, 0.42, 0.7)[L_]
    js = (6, 4, 3, 3)[L_]
    order = np.random.default_rng(3).permutation(len(q))
    iu = np.linspace(0, m - 1, js).round().astype(int)
    mid = np.median(q[:, :, 0])
    for a in q[order[:nr]][:, iu]:
        tg = norm(np.gradient(a, axis=0))
        out = norm(np.array([1.0, 0, 0]) * np.sign(a[-1, 0] - mid + 1e-9) * 0.8 + tg * 0.35 + r.normal(0, 0.25, 3))
        sd = norm(np.cross(tg, out))
        w = wd * np.array([0.8] + [1] * (js - 2) + [0.25])[:, None] / 2
        u0 = r.random() * 0.9
        tn = np.clip(np.exp(r.normal(0, 0.35)), 0.4, 1.8)
        h_ = np.linspace(0, 1, js)
        c = np.c_[np.clip((0.30 + 0.55 * h_) * tn, 0, 1), np.zeros(js), np.ones(js) * 0.6, np.zeros(js)]
        V.append(np.r_[a - sd * w, a + sd * w])
        N.append(np.r_[norm(out - sd * 0.4), norm(out + sd * 0.4)])
        U.append(np.r_[np.c_[np.full(js, u0), 0.004 + 0.02 * h_], np.c_[np.full(js, u0 + 0.05), 0.004 + 0.02 * h_]])
        C.append(np.r_[c, c])
        i = np.arange(js - 1) + base
        T.append(np.r_[np.c_[i, i + js, i + 1], np.c_[i + 1, i + js, i + js + 1]])
        base += 2 * js
    return [np.concatenate(z) for z in (V, T, N, U, C)]


def main(name):
    rng = np.random.default_rng(5)
    F = FIG[name]
    h = fig(F["sk"])
    al = h["all"]
    t0 = time.time()
    sp_p, sp_t, sp_n = surface(h)
    # how much each skin point slips against the head in the animations (cm)
    if "move" in F:
        m = np.load(L + "move_A_%s.npz" % F["move"][0])
        k = np.where(m["skin"])[0]
        slip = np.max([np.load(L + "move_A_%s.npz" % a)["mx"][k] for a in F["move"]], 0) / 10
        slipk = cKDTree(m["uv"][k])
    else:
        slip = np.zeros(1)
        slipk = cKDTree(np.zeros((1, 2)))
    # what the hair must stay under: the wreath or the helmet, as points with their place on the skin
    if "block" in F:
        T = al["t"][np.isin(al["m"], [list(al["mats"]).index(b) for b in F["block"]])]
        T = T[(al["p"][T][:, :, 2].min(1) > np.median(sp_p[:, 2]) - 15)]
        bl = al["p"][T]
        w = rng.dirichlet((1, 1, 1), (len(T), 12))
        bp = np.einsum("nsk,nkd->nsd", w, bl).reshape(-1, 3)
        bp = np.r_[bp, al["p"][np.unique(T)]]
        bt, bw, bs, _ = closest(h["p"], h["t"], bp)
        bn = norm(np.einsum("nk,nkd->nd", bw, h["n"][h["t"][bt]]))
        bh = ((bp - bs) * bn).sum(1)
        ok = (bh > 0.05) & (np.linalg.norm(bp - bs - bn * bh[:, None], axis=1) < 0.2)
        bk = cKDTree(bs[ok])
        bh = bh[ok]

    def cap(s):
        """height allowed over skin points s: under the lowest thing near, easing off beside it"""
        if "block" not in F:
            return np.full(len(s), 99.0)
        d, i = bk.query(s, k=40, distance_upper_bound=2.2)
        hh = np.where(np.isfinite(d), bh[np.minimum(i, len(bh) - 1)] - 0.2 + np.maximum(d - 0.2, 0) * 2.2, 99.0).min(1)
        return np.maximum(hh, 0.05)

    tex_h = np.full(RES * RES, -1.0, np.float32)
    tex_s = np.zeros(RES * RES, np.float32)
    tex_g = np.zeros(RES * RES, np.float32)
    parts = []
    for part, g in F["sets"]:
        x = on_skin(g, F["sk"])
        n = len(x["off"]) - 1
        cnt = np.diff(x["off"])
        sid = np.repeat(np.arange(n), cnt)
        H = x["h"].astype(float)
        foot = x["p"] - x["n"] * H[:, None]
        # the strands as they are (free), and pressed down to what is free under the wreath or helmet: a ribbon takes the pressed
        # shape only where its own would touch the metal (blender/web_hair.py finish)
        c = cap(foot)
        tall = np.maximum(H, 1e-6)
        H2 = np.where(tall > c * 0.6, c * 0.6 + (c * 0.4) * (1 - np.exp(-(tall - c * 0.6) / (c * 0.4))), H)
        H2 = np.maximum(H2, 0.01)
        p = foot + x["n"] * H2[:, None]
        x.update(p=p, free=foot + x["n"] * np.maximum(H, 0.01)[:, None], h=H2, foot=foot, sid=sid, cnt=cnt, part=part, slip=slip[slipk.query(x["ruv"])[1]])
        parts.append(x)
    # local hair height: from the strands' samples round each skin vertex
    allf = np.concatenate([x["foot"] for x in parts if x["part"] != "brow"])
    allh = np.concatenate([x["h"] for x in parts if x["part"] != "brow"])
    s = rng.choice(len(allf), min(1200000, len(allf)), False)
    kt = cKDTree(allf[s])
    hs = allh[s]
    roots = np.concatenate([x["foot"][x["off"][:-1]][x["slip"] < 0.35] for x in parts if x["part"] in ("scalp", "beard")])
    rk = cKDTree(roots)
    rq = roots[rng.choice(len(roots), 6000, False)]
    rpart = np.concatenate([np.full(int((x["slip"] < 0.35).sum()), k) for k, x in enumerate(parts) if x["part"] in ("scalp", "beard")])
    dens0 = np.array([len(z) for z in rk.query_ball_point(rq, 0.45)]) / (np.pi * 0.45**2)
    pq = rpart[rk.query(rq)[1]]
    med = {k: np.median(dens0[pq == k]) for k in np.unique(pq)}
    print("roots per cm2", med)

    def dref(P):
        return np.array([med[k] for k in rpart[rk.query(P)[1]]])

    def isbeard(P):
        return np.array([parts[k]["part"] == "beard" for k in rpart[rk.query(P)[1]]])

    P, TT, U = sp_p, sp_t, h["uv"]
    near = kt.query(P, k=1)[0] < 1.2
    keep = near[TT].any(1)
    TT, U = TT[keep], U[keep]
    used, inv = np.unique(TT, return_inverse=True)
    P = P[used]
    TT = inv.reshape(-1, 3)

    def shell(P, TT, U, rad, frac, extra):
        N = np.zeros_like(P)
        f = np.cross(P[TT[:, 1]] - P[TT[:, 0]], P[TT[:, 2]] - P[TT[:, 0]])
        [np.add.at(N, TT[:, k], f) for k in range(3)]
        N = norm(N)
        d, i = kt.query(P, k=90, distance_upper_bound=rad, workers=-1)
        fin = np.isfinite(d)
        q = np.where(fin, hs[np.minimum(i, len(hs) - 1)], 0)
        num = fin.sum(1)
        q = np.sort(q, 1)
        ix = np.clip(90 - num + (num * 0.72).astype(int), 0, 89)
        hh = np.where(num > 0, q[np.arange(len(q)), ix], 0)
        sl = slip[slipk.query(uvof(TT, U, len(P)))[1]]
        rd = np.array([len(z) for z in rk.query_ball_point(P, 0.45)]) / (np.pi * 0.45**2)
        rd = smooth(TT, len(P), rd, 2)
        rd = rd / dref(P)
        # (on the scalp counted 1 cm round: half at the hairline, and no thin spot inside opens a hole)
        wide = smooth(TT, len(P), np.array([len(z) for z in rk.query_ball_point(P, 1.0)]) / np.pi, 2) / dref(P)
        hh = smooth(TT, len(P), hh * np.where(isbeard(P), 0.72, frac), extra) * np.where(isbeard(P), sm(rd, 0.72, 1.08), sm(wide, 0.6, 0.95)) * (1 - sm(sl, 0.15, 0.4))
        hh = np.where(hh < 0.16, 0, hh)
        # the rim goes under the skin
        e = np.sort(np.concatenate([TT[:, [0, 1]], TT[:, [1, 2]], TT[:, [2, 0]]]), 1)
        u, ct = np.unique(e, axis=0, return_counts=True)
        rim = np.unique(u[ct == 1])
        hh[rim] = 0
        off = np.where(hh < 0.30, hh - 0.14 * (1 - hh / 0.30), hh) - 0.02
        off = np.minimum(off, cap(P) - 0.12)
        nn = smooth(TT, len(P), N, 6)
        return P + norm(nn) * off[:, None], norm(nn), off

    def uvof(TT, U, n):
        o = np.zeros((n, 2))
        o[TT.ravel()] = U.reshape(-1, 2)
        return o

    P1, T1, U1 = subdivide(P, TT, U)
    shells = []
    for PP, Tt, Uu, rad, it in ((P1, T1, U1, 0.35, 1), (P, TT, U, 0.5, 1)):
        q, nn, off = shell(PP, Tt, Uu, rad, 0.86, it)
        k = (off[Tt] > -0.04).any(1)
        shells.append((q, nn, off, Tt[k], Uu[k]))
    # ---- textures: every strand drawn into the head's UV square, higher over lower
    hloc = cKDTree(allf[s][::4])
    hl = hs[::4]
    lines = []
    for x in parts:
        a = np.arange(len(x["p"]) - 1)
        a = a[x["sid"][a] == x["sid"][a + 1]]
        ua, ub = x["uv"][a], x["uv"][a + 1]
        ln = np.linalg.norm(ub - ua, axis=1)
        ok = ln < 0.03
        a, ua, ub, ln = a[ok], ua[ok], ub[ok], ln[ok]
        d, i = hloc.query(x["foot"], k=8, workers=-1)
        top = np.maximum(hl[i].max(1), 0.05)
        rel = np.clip(x["h"] / top, 0, 1)
        st = np.maximum(np.ceil(ln * RES * 1.0).astype(int), 1)
        id = np.repeat(np.arange(len(a)), st)
        fr = (np.arange(len(id)) - np.repeat(np.r_[0, np.cumsum(st)[:-1]], st) + 0.5) / np.repeat(st, st)
        q = ua[id] * (1 - fr[:, None]) + ub[id] * fr[:, None]
        hh = x["h"][a][id] * (1 - fr) + x["h"][a + 1][id] * fr
        rr = rel[a][id] * (1 - fr) + rel[a + 1][id] * fr
        tone = rng.normal(1, 0.16, len(x["cnt"]))[x["sid"][a]][id]
        tz = norm(x["p"][a + 1] - x["p"][a])
        lit = (0.62 + 0.38 * np.sqrt(np.clip(1 - (tz * x["n"][a]).sum(1) ** 2, 0, 1)))[id]
        gray = (rng.random(len(x["cnt"])) < 0.10)[x["sid"][a]][id]
        ij = np.clip((q * RES).astype(int), 0, RES - 1)
        lines.append((ij[:, 1] * RES + ij[:, 0], hh, (0.16 + 0.84 * rr**1.3) * tone * lit, gray, np.full(len(ij), x["part"] == "brow")))
    ix, hh, ss, gg, bb = [np.concatenate(c) for c in zip(*lines)]
    o = np.argsort(hh, kind="stable")
    ix, hh, ss, gg, bb = ix[o], hh[o], ss[o], gg[o], bb[o]
    tex_h[ix] = hh
    tex_s[ix] = ss
    tex_g[ix] = gg
    cov = tex_h > -1
    img = lambda a: a.reshape(RES, RES)[::-1]
    c = img(cov).astype(np.float32)
    S = img(tex_s)
    G = img(tex_g)
    # painted on the skin: cover of the strands' lower part, softened by half a texel
    low = np.zeros(RES * RES, np.float32)
    lo = hh < 1.0
    np.add.at(low, ix[lo], np.where(bb[lo], BROW_PAINT, 1.0))
    lc = 1 - np.exp(-gaussian_filter(img(low), 0.9) * 2.2)
    # (and a soft shadow over the whole of the hair's ground, so no pale skin shows between the ribbons at its edge)
    lc = np.maximum(lc, 0.8 * (1 - np.exp(-gaussian_filter(img(low), 5) * 1.6)))
    # holes in the baked hair take the dark between the strands
    fill = np.where(c > 0, S, 0.10)
    fill = np.where((gaussian_filter(c, 2) < 0.02), 0.35, fill)
    if "head" in F:
        BC = (
            np.asarray(
                Image.open(os.path.join(ROOT, "assets", "emperor", "textures", F["head"] + ".png")).convert("RGB").resize((RES, RES), Image.LANCZOS)
            ).astype(np.float32)
            / 255
        )
        lin = np.where(BC <= 0.04045, BC / 12.92, ((BC + 0.055) / 1.055) ** 2.4)
        hair = np.array([0.040, 0.021, 0.013])
        shade = np.clip(gaussian_filter(np.where(c > 0, S, 0.5), 0.6), 0.25, 1.3)[..., None]
        a = np.clip(lc, 0, 1)[..., None] * 0.93
        lin = lin * (1 - a) + hair * shade * a
        srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.maximum(lin, 1e-9) ** (1 / 2.4) - 0.055)
        Image.fromarray((np.clip(srgb, 0, 1) * 255 + 0.5).astype(np.uint8)).save(OUT + "T_Web%s_Head_BC.png" % name)
    # hair texture: R shade, G grey; a band of fibres for the ribbons where the neck's lower edge is (v < 0.03)
    n1 = 1024
    R1 = np.asarray(Image.fromarray(fill.astype(np.float32)).resize((n1, n1), Image.BOX))
    G1 = np.asarray(Image.fromarray((G * c).astype(np.float32)).resize((n1, n1), Image.BOX))
    R1 = R1.copy()
    G1 = G1.copy()
    fib = np.repeat(gaussian_filter(rng.normal(0, 1, (1, n1)), (0, 1.2)), 32, 0)
    fib = 0.86 + 0.16 * fib / np.abs(fib).max()
    R1[-32:] = fib
    G1[-32:] = 0
    Image.fromarray(np.dstack([np.clip(R1, 0, 1) * 255, np.clip(G1, 0, 1) * 255, np.zeros_like(R1)]).astype(np.uint8)).save(
        OUT + "T_Web%s_Hair.png" % name
    )
    # ---- ribbons
    cand = {}
    for x in parts:
        nr = F.get("count", {}).get(x["part"], RIB[x["part"]][0])
        Ln = np.array([0] * len(x["cnt"]), float)
        e = np.linalg.norm(np.diff(x["p"], axis=0), axis=1)
        np.add.at(Ln, x["sid"][:-1][x["sid"][:-1] == x["sid"][1:]], e[x["sid"][:-1] == x["sid"][1:]])
        hm = np.maximum.reduceat(x["h"], x["off"][:-1])
        ok = (x["slip"] < 0.35) & (Ln > (0.25 if x["part"] in ("lip", "brow") else 0.5))
        if x["part"] in ("scalp", "beard"):
            ok &= hm > 0.18
        c0 = np.where(ok)[0]
        pt = x["foot"][x["off"][:-1]][c0]
        # spread evenly: farthest-first on a random pool, so every prefix is an even cover (the LODs take prefixes)
        pool = rng.choice(len(c0), min(len(c0), nr * 6), False)
        q = pt[pool]
        # (the taller strands before the shorter, which make the outline; closer together beside the wreath, to close round it)
        w = np.clip(hm[c0][pool] / np.median(hm[c0]), 0.6, 1.8) ** 2
        if x["part"] == "scalp":
            w = np.where(cap(q) < 4, w * 3, w)
        d = np.full(len(pool), 1e9)
        order = []
        i = 0
        for _ in range(min(nr, len(pool))):
            order.append(i)
            d = np.minimum(d, ((q - q[i]) ** 2).sum(1))
            d[i] = -1
            i = int((d * w * (0.6 + 0.8 * rng.random(len(d)))).argmax())
        cand[x["part"]] = c0[pool[order]]
    out = {}
    rep = {}
    for L_, (share, wm, tm) in enumerate(LODS):
        V = []
        TR = []
        NN = []
        UVv = []
        C = []
        RI = []
        base = 0
        cr = {}
        PR = []
        for x in parts:
            nr, wd, tol = RIB[x["part"]]
            ids = cand[x["part"]][: int(len(cand[x["part"]]) * share)]
            n0 = sum(map(len, TR))
            if x["part"] == "brow" and L_ > 2:
                ids = ids[:0]
            for s_ in ids:
                a, b = x["off"][s_], x["off"][s_ + 1]
                p0 = x["free"][a:b]
                pp, ki2 = rdp(p0, tol * tm)
                if len(pp) < 2:
                    continue
                nrm = x["n"][a:b][ki2].astype(float)
                hh = x["h"][a:b][ki2]
                tg = np.gradient(pp, axis=0) if len(pp) > 2 else np.repeat((pp[1] - pp[0])[None], 2, 0)
                tg = norm(tg)
                side = norm(np.cross(tg, nrm))
                for j in range(1, len(side)):
                    if side[j] @ side[j - 1] < 0:
                        side[j] = -side[j]
                top0 = x["h"][a:b].max()
                u = np.linspace(0, 1, len(pp))
                wv = wd * wm * (1 - 0.75 * np.maximum(u - 0.55, 0) / 0.45) * (0.75 + 0.5 * rng.random()) * np.clip(top0 / THICK[x["part"]], 0.45, 1)
                axis = p0.mean(0) + (p0[-1] - p0[0]) * (u[:, None] - 0.5)
                rad = pp - axis
                rad = rad / max(np.linalg.norm(rad, axis=1).max(), 1e-6)
                nv = norm(nrm * 0.62 + rad * 0.45)
                m_ = len(pp)
                l = pp - side * wv[:, None] / 2
                r = pp + side * wv[:, None] / 2
                top = max(x["h"][a:b].max(), 0.05)
                ao = np.clip(0.18 + 0.82 * (hh / max(top, 0.4 if x["part"] in ("scalp", "beard") else 0.05)) ** 1.3, 0.18, 1)
                tone = float(np.clip(np.exp(rng.normal(-0.25, 0.55)), 0.25, 1.9)) * GAIN[x["part"]]
                g_ = float(rng.random() < 0.10) * 0.8
                V.append(np.r_[l, r])
                press = x["p"][a:b][ki2] - p0[ki2]
                PR.append(np.r_[l + press, r + press])
                NN.append(np.r_[norm(nv - side * 0.35), norm(nv + side * 0.35)])
                u0 = rng.random() * 0.9
                du = 0.04 if x["part"] != "brow" else 0.01
                UVv.append(np.r_[np.c_[np.full(m_, u0), 0.004 + 0.02 * u], np.c_[np.full(m_, u0 + du), 0.004 + 0.02 * u]])
                col = np.c_[np.clip(LIGHT[x["part"]] * np.clip(ao * tone, 0, 1.6) ** CONTRAST[x["part"]], 0, 1), np.full(m_, g_), np.ones(m_), np.ones(m_)]
                C.append(np.r_[col, col])
                i = np.arange(m_ - 1) + base
                TR.append(np.r_[np.c_[i, i + m_, i + 1], np.c_[i + 1, i + m_, i + m_ + 1]])
                base += 2 * m_
                RI.append(np.full(2 * (m_ - 1), len(RI)))
            cr[x["part"]] = (len(ids), sum(map(len, TR)) - n0)
        if "crest" in F:
            v_, t_, n_, u_, c_ = crest(F["crest"], L_)
            V.append(v_)
            PR.append(v_)
            TR.append(t_ + base)
            NN.append(n_)
            UVv.append(u_)
            C.append(c_)
            RI.append(np.full(len(t_), -1))
            base += len(v_)
            cr["crest"] = len(t_)
        if not TR:
            continue
        V, PR, NN, UVv, C, TR = [np.concatenate(z) for z in (V, PR, NN, UVv, C, TR)]
        for k_, v_ in dict(p=V, w=PR, n=NN, uv=UVv, c=C, t=TR, r=np.concatenate(RI)).items():
            out["%s%d" % (k_, L_)] = v_
        rep[L_] = dict(tris=len(TR), verts=len(V), **{k: v for k, v in cr.items()})
        print("LOD%d" % L_, rep[L_])
    np.savez(
        L + "%s.npz" % name,
        **out,
        bone=al["heads"][list(al["bones"]).index("head")],
        sp=shells[0][0],
        sn=shells[0][1],
        st=shells[0][3],
        su=shells[0][4],
        sc=np.array([SHELL_SHADE[parts[q]["part"]] for q in rpart[rk.query(shells[0][0])[1]]]),
    )
    json.dump({str(k): v for k, v in rep.items()}, open(L + "%s.json" % name, "w"), default=int)
    print("%s: %.0f s" % (name, time.time() - t0))


if __name__ == "__main__":
    main(sys.argv[1])
