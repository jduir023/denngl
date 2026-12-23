"""Standalone procedural PBR texture generator for DennGL."""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np
from ._paths import pbr_detail_dir

_TEX_SIZE = 256
# Generated texture bytes, keyed by (name, kind, size). Base colours are
# applied in the material, so one texture serves every colour of a finish.
_TEX_CACHE: dict = {}


def _rng(name):
    """Same texture every run (no hash randomisation)."""
    return np.random.default_rng(sum(ord(c) * (i + 1) for i, c in enumerate(name)))


def _noise(rng, n, octaves=4):
    out = np.zeros((n, n), np.float32)
    amp = 1.0
    total = 0.0
    for o in range(octaves):
        cells = 4 * (2 ** o)
        g = rng.random((cells + 1, cells + 1)).astype(np.float32)
        g[-1, :] = g[0, :]
        g[:, -1] = g[:, 0]
        xs = np.linspace(0, cells, n, endpoint=False)
        i = xs.astype(int)
        t = xs - i
        t = t * t * (3 - 2 * t)
        a = g[i][:, i] * (1 - t)[None, :] + g[i][:, i + 1] * t[None, :]
        b = g[i + 1][:, i] * (1 - t)[None, :] + g[i + 1][:, i + 1] * t[None, :]
        out += amp * (a * (1 - t)[:, None] + b * t[:, None])
        total += amp
        amp *= 0.5
    return out / total


def _rgb_of(hexstr):
    s = str(hexstr or '#888888').strip().lstrip('#')
    if len(s) == 3:
        s = ''.join(c * 2 for c in s)
    if len(s) != 6:
        return np.array([0.533, 0.533, 0.533], np.float32)
    try:
        return np.array([int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0], np.float32)
    except ValueError:
        return np.array([0.533, 0.533, 0.533], np.float32)


def _course_edges(rng, lo, hi, total=48.0):
    """Normalised 0..1 edges of random-size courses that fill ``total`` in."""
    e = [0.0]
    while e[-1] < total - 1e-6:
        e.append(e[-1] + float(rng.uniform(lo, hi)))
    if len(e) > 2 and total - e[-2] < lo * 0.6:
        e.pop(-2)
    e[-1] = total
    return np.asarray(e, np.float64) / total


def _wain_masonry_maps(kind, arg, rng, n, uu, vv, fine):
    """(height, tint rgb) for coloured wainscot masonry. The maker's color is
    in the texture name, so mortar stays light while the units take the color."""
    ramp = lambda d, w: np.clip(d / w, 0.0, 1.0)
    if kind == 'wbrick':
        return _wain_brick_maps(_rgb_of(arg), rng, n, uu, vv, fine)
    if kind == 'wblock':
        return _wain_block_maps(_rgb_of(arg), rng, n, uu, vv, fine)
    # wstone: natural ledgestone / dry-stack. Irregular stones are Voronoi cells
    # around jittered, staggered seeds (so heights, lengths and edges all vary),
    # each stone with its own tone, a gentle face tilt and a deep, dark joint.
    style, _, hx = arg.partition(':')
    base = _rgb_of(hx)
    ledge = style.startswith('ledge')
    return _wain_stone_maps(base, ledge, rng, n, uu, vv, fine)


def _noise_aniso(rng, n, cu, cv, octaves=3):
    """Periodic value noise with ``cu`` cells across u and ``cv`` along v
    (stretched noise: wood grain, rock strata, brushed metal)."""
    out = np.zeros((n, n), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        au, av = max(1, cu * (2 ** o)), max(1, cv * (2 ** o))
        g = rng.random((av + 1, au + 1)).astype(np.float32)
        g[-1, :] = g[0, :]
        g[:, -1] = g[:, 0]
        xs = np.linspace(0, au, n, endpoint=False)
        ys = np.linspace(0, av, n, endpoint=False)
        xi, yi = xs.astype(int), ys.astype(int)
        tx, ty = xs - xi, ys - yi
        tx, ty = tx * tx * (3 - 2 * tx), ty * ty * (3 - 2 * ty)
        top = g[yi][:, xi] * (1 - tx)[None, :] + g[yi][:, xi + 1] * tx[None, :]
        bot = g[yi + 1][:, xi] * (1 - tx)[None, :] + g[yi + 1][:, xi + 1] * tx[None, :]
        out += amp * (top * (1 - ty)[:, None] + bot * ty[:, None])
        tot += amp
        amp *= 0.5
    return out / tot


def _smooth01(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


_MORTAR = np.array([0.56, 0.54, 0.50], np.float32)
_MORTAR_STONE = np.array([0.62, 0.54, 0.42], np.float32)   # buff/tan (maker photos)
_MORTAR_BRICK = np.array([0.70, 0.66, 0.58], np.float32)


def _wain_stone_maps(base, ledge, rng, n, uu, vv, fine):
    """Cut-and-split ledgestone / stacked ledger panel.

    Square-ish stones in staggered courses (real product sizes: ledgestone
    2-4.5 in high, 7-20 in long; stacked panel 1.7-2.6 in high strips, 9-24 in),
    chipped irregular edges, a recessed sandy mortar line, pitted split faces
    with sedimentary strata, per-stone tone, and AO at every joint.
    """
    T = 48.0
    if ledge:
        h_lo, h_hi, l_lo, l_hi, jw = 2.2, 4.6, 7.0, 20.0, 0.34
    else:
        h_lo, h_hi, l_lo, l_hi, jw = 1.7, 2.6, 9.0, 24.0, 0.14
    ce = _course_edges(rng, h_lo, h_hi) * T
    nc = len(ce) - 1
    warp, warp2 = _noise(rng, n, 4), _noise(rng, n, 5)
    grit = rng.random((n, n)).astype(np.float32)
    pit = _noise(rng, n, 6)
    ux = (uu * T + (warp - 0.5) * 1.0 + (fine - 0.5) * 0.4) % T
    vy = (vv * T + (warp2 - 0.5) * 0.8 + (fine - 0.5) * 0.3) % T
    course = np.clip(np.searchsorted(ce, vy, side='right') - 1, 0, nc - 1)
    edge_y = np.minimum(vy - ce[course], ce[course + 1] - vy)
    edge_x = np.zeros((n, n), np.float32)
    sid = np.zeros((n, n), np.int32)
    rnd = []
    sc = 0
    for c in range(nc):
        k = max(3, int(round(T / (0.5 * (l_lo + l_hi)))))
        lens = rng.uniform(l_lo, l_hi, size=k)
        lens *= T / float(lens.sum())
        e = np.concatenate([[0.0], np.cumsum(lens)])
        off = float(rng.uniform(0.0, T))
        m = course == c
        xs = (ux[m] - off) % T
        si = np.clip(np.searchsorted(e, xs, side='right') - 1, 0, k - 1)
        edge_x[m] = np.minimum(xs - e[si], e[si + 1] - xs)
        sid[m] = sc + si
        for _ in range(k):
            rnd.append(rng.random(10))
        sc += k
    r = np.asarray(rnd, np.float32)[sid]
    corner = np.exp(-(edge_x * edge_y) / 0.9) * 0.35          # rounded, chipped corners
    chip = _noise(rng, n, 7)
    spall = _noise_aniso(rng, n, 30, 22, 2)
    edge = (np.minimum(edge_x, edge_y) - corner + (grit - 0.5) * 0.18 + (fine - 0.5) * 0.45
            + (chip - 0.5) * 0.85 + (spall - 0.5) * 0.55)
    thr = 0.5 * jw * (0.55 + 0.9 * r[..., 7])                  # joint width varies stone to stone
    joint = edge < thr
    e_in = edge - thr
    strata = _noise_aniso(rng, n, 3, 44, 2)
    chisel = _noise_aniso(rng, n, 26, 9, 3)
    shade = 0.90 + 0.50 * r[..., 0]
    warm = (r[..., 1] - 0.5) * 0.10
    cool = (r[..., 2] - 0.5) * 0.06
    tone = np.stack([1.0 + warm, 1.0 + 0.3 * warm + 0.4 * cool, 1.0 - warm * 0.9 + cool], -1)
    fam = r[..., 8][..., None]                                   # maker blends: tan / gray / brown stones
    tan_ = np.array([1.14, 1.02, 0.80], np.float32)
    brn_ = np.array([0.84, 0.76, 0.68], np.float32)
    gry_ = np.array([0.97, 0.99, 1.02], np.float32)
    mixf = np.where(fam < 0.30, tan_, np.where(fam < 0.55, brn_, np.where(fam < 0.80, gry_, np.ones(3, np.float32))))
    tone = tone * (0.55 + 0.45 * mixf)
    rust = (r[..., 3] > 0.80)[..., None]
    tone = np.where(rust, tone * np.array([0.90, 0.84, 0.76], np.float32), tone)
    tilt = ((r[..., 4] - 0.5) * 0.30 * ((vv - 0.5) * 2.0) + (r[..., 5] - 0.5) * 0.22 * ((uu - 0.5) * 2.0))
    inner = (0.90 + 0.20 * fine) * (0.94 + 0.12 * strata) * (0.95 + 0.10 * chisel)
    spec = np.where(grit > 0.975, 0.72, np.where(grit < 0.02, 1.16, 1.0))
    ao = 0.62 + 0.38 * _smooth01(e_in / (1.1 if ledge else 0.7))
    face = base[None, None, :] * (shade * (inner + tilt) * spec * ao)[..., None] * tone
    under = np.where(edge_y <= edge_x, 0.70, 0.90)             # horizontal joints sit in the overhang's shadow
    mort = _MORTAR_STONE[None, None, :] * (under * (0.80 + 0.35 * grit))[..., None]
    tint = np.where(joint[..., None], mort, face)
    bev = _smooth01(e_in / (0.45 if ledge else 0.30))
    face_h = (0.38 + 0.34 * bev + 0.20 * (0.55 * pit + 0.45 * chisel) + 0.10 * (grit - 0.5)
              + 0.34 * (r[..., 6] - 0.5) + 0.22 * tilt + 0.22 * (spall - 0.5))
    height = np.where(joint, 0.04 + 0.08 * grit, face_h)
    return np.clip(height, 0, 1).astype(np.float32), np.clip(tint, 0, 1).astype(np.float32)


def _wain_brick_maps(base, rng, n, uu, vv, fine):
    """Thin brick (2-1/4 x 7-5/8, 3/8 joint): kiln-run colour families, flashed
    (dark) and light units, sand-struck faces, arris chips, recessed raked joint."""
    rows, per = 16, 6
    row = np.minimum((vv * rows).astype(int), rows - 1)
    t = (vv * rows) % 1.0
    xx = (uu * per + (row % 2) * 0.5) % per
    bi = np.minimum(xx.astype(int), per - 1)
    x = xx % 1.0
    uid = row * per + bi
    tab = rng.random((rows * per, 6)).astype(np.float32)
    q = tab[uid]
    shade = 0.80 + 0.36 * q[..., 0]
    shade = np.where(q[..., 1] > 0.88, shade * 0.74, shade)          # flashed / clinker
    shade = np.where(q[..., 1] < 0.07, shade * 1.14, shade)          # light unit
    warm = (q[..., 2] - 0.5) * 0.14
    tone = np.stack([1.0 + warm, 1.0 - 0.15 * warm, 1.0 - warm * 0.9], -1)
    grad = 1.0 + 0.10 * (q[..., 3] - 0.5) * (t - 0.5) * 2.0
    sand = _noise(rng, n, 6)
    pores = rng.random((n, n)).astype(np.float32)
    speck = np.where(pores > 0.985, 0.70, np.where(pores < 0.012, 1.15, 1.0))
    cloud = 0.93 + 0.14 * fine
    ey = np.minimum(t, 1.0 - t) * 3.0                     # inches (3 in course)
    ex = np.minimum(x, 1.0 - x) * 8.0                     # inches (8 in unit incl. joint)
    edge = np.minimum(ey, ex) + (sand - 0.5) * 0.12 - np.exp(-(ex * ey) / 0.25) * 0.10
    joint = (t < 0.125) | (x < 0.047)
    e_in = np.minimum(np.minimum((t - 0.125) * 3.0, (1.0 - t) * 3.0), np.minimum((x - 0.047) * 8.0, (1.0 - x) * 8.0))
    ao = 0.66 + 0.34 * _smooth01(e_in / 0.45)
    face = base[None, None, :] * (shade * grad * cloud * speck * ao)[..., None] * tone
    mort = _MORTAR_BRICK[None, None, :] * (0.84 + 0.30 * pores)[..., None]
    tint = np.where(joint[..., None], mort, face)
    face_h = 0.62 + 0.20 * _smooth01(e_in / 0.4) + 0.12 * (sand - 0.5) + 0.05 * (pores - 0.5) + 0.04 * (q[..., 4] - 0.5)
    height = np.where(joint, 0.0 + 0.06 * pores, face_h)
    return np.clip(height, 0, 1).astype(np.float32), np.clip(tint, 0, 1).astype(np.float32)


def _wain_block_maps(base, rng, n, uu, vv, fine):
    """Split-face CMU (8 x 16 in unit, 3/8 joint): fractured rock face between
    smooth top/bottom margins, aggregate speckle, block-to-block tone, recessed mortar."""
    rows, cols = 6, 3
    row = np.minimum((vv * rows).astype(int), rows - 1)
    t = (vv * rows) % 1.0
    xx = (uu * cols + (row % 2) * 0.5) % cols
    bi = np.minimum(xx.astype(int), cols - 1)
    x = xx % 1.0
    uid = row * cols + bi
    tab = rng.random((rows * cols, 5)).astype(np.float32)
    q = tab[uid]
    joint = (t < 0.047) | (x < 0.023)
    frac = _noise_aniso(rng, n, 7, 4, 4)                  # rock-face relief, wider than tall
    pitting = rng.random((n, n)).astype(np.float32)
    mid = _noise(rng, n, 6)
    e_in = np.minimum(np.minimum((t - 0.047) * 8.0, (1.0 - t) * 8.0), np.minimum((x - 0.023) * 16.0, (1.0 - x) * 16.0))
    margin = _smooth01((e_in - 0.15) / 0.35)               # smooth 3/8 in margin, split face inside
    relief = (0.55 * frac + 0.30 * mid + 0.15 * pitting) * margin + 0.35 * (1.0 - margin)
    gritf = rng.random((n, n)).astype(np.float32)
    shade = (0.82 + 0.30 * q[..., 0]) * (0.42 + 1.05 * relief) * (0.80 + 0.40 * gritf)
    warm = (q[..., 1] - 0.5) * 0.06
    tone = np.stack([1.0 + warm, np.ones_like(warm), 1.0 - warm], -1)
    agg = np.where(pitting > 0.965, 0.66, np.where(pitting < 0.03, 1.18, 1.0))
    ao = 0.80 + 0.20 * _smooth01(e_in / 0.6)
    face = base[None, None, :] * (shade * agg * ao)[..., None] * tone
    mort = base[None, None, :] * 0.55 + _MORTAR[None, None, :] * 0.55
    mort = mort * (0.62 + 0.3 * pitting)[..., None]
    tint = np.where(joint[..., None], mort, face)
    height = np.where(joint, 0.03 * pitting, 0.30 + 0.62 * relief)
    return np.clip(height, 0, 1).astype(np.float32), np.clip(tint, 0, 1).astype(np.float32)


def _wain_shake_maps(rng, n, uu, vv, fine):
    """Cedar-shake style shingle courses (7 in exposure): staggered random widths,
    ragged butts, vertical grain, per-shingle colour, a deep shadow under every butt."""
    rows = 7
    T = 48.0
    t = (vv * rows) % 1.0                                 # 0 at the butt, 1 at the course top
    row = np.minimum((vv * rows).astype(int), rows - 1)
    warp = _noise(rng, n, 5)
    grain = _noise_aniso(rng, n, 70, 3, 3)
    fibre = _noise_aniso(rng, n, 140, 2, 2)
    x = ((uu * T + (warp - 0.5) * 0.35) + row * 7.9) % T
    sid = np.zeros((n, n), np.int32)
    edge = np.zeros((n, n), np.float32)
    rnd, sc = [], 0
    for r_ in range(rows):
        widths = []
        while sum(widths) < T - 1e-6:
            widths.append(float(rng.uniform(3.2, 10.5)))
        if len(widths) > 1 and T - sum(widths[:-1]) < 3.0:
            widths.pop()
        widths = np.asarray(widths) * (T / float(np.sum(widths)))
        e = np.concatenate([[0.0], np.cumsum(widths)])
        m = row == r_
        xs = x[m]
        si = np.clip(np.searchsorted(e, xs, side='right') - 1, 0, len(widths) - 1)
        edge[m] = np.minimum(xs - e[si], e[si + 1] - xs)
        sid[m] = sc + si
        for _ in widths:
            rnd.append(rng.random(6))
        sc += len(widths)
    q = np.asarray(rnd, np.float32)[sid]
    butt = 0.34 * (q[..., 1] - 0.5) * 2.0 / rows           # ragged butt line, +-0.18 of a course
    tt = np.clip(t - butt * 0.5, 0.0, 1.0)
    shade = 0.70 + 0.52 * q[..., 0]
    taper = 1.0 + 0.10 * (q[..., 2] - 0.5) * (uu * 0.0 + 1.0)
    streak = 0.72 + 0.56 * grain + 0.22 * (fibre - 0.5)
    dark_under = 0.30 + 0.70 * _smooth01(tt / 0.20)          # shadow gathers under the butt
    gap = edge < 0.10
    lum = shade * streak * taper * dark_under * (0.92 + 0.10 * fine)
    lum = np.where(gap, 0.30, lum)
    height = (0.30 + 0.60 * (1.0 - tt) ** 0.7) * (0.92 + 0.10 * grain) + 0.05 * (fibre - 0.5)
    height = np.where(gap, 0.0, height)
    height = np.where(tt < 0.035, height * 0.4, height)
    return np.clip(height, 0, 1).astype(np.float32), lum.astype(np.float32), np.clip(0.60 + 0.30 * (1.0 - dark_under) + 0.12 * (1 - streak), 0, 1)


def _wain_batten_maps(sp, bw, grade, rng, n, uu, vv, fine):
    """Board and batten: boards full height, battens over the seams. ``grade``
    1 = smooth fiber cement (faint embossed grain), 2 = LP embossed wood grain,
    3 = real cedar (heavy grain, knots, board-to-board colour, shrink checks)."""
    T = 48.0
    cols = max(1, int(round(T / sp)))
    xs = (uu * cols) % 1.0 * sp
    bd = np.minimum((uu * cols).astype(int), cols - 1)
    on = np.abs(xs - sp / 2.0) < bw / 2.0
    ed = np.abs(np.abs(xs - sp / 2.0) - bw / 2.0)         # distance to a batten edge (in)
    amp = {1: 0.35, 2: 0.7, 3: 1.0}.get(grade, 0.5)
    g1 = _noise_aniso(rng, n, cols * 14, 2, 3)
    g2 = _noise_aniso(rng, n, cols * 40, 3, 2)
    streak = g1 * 0.65 + g2 * 0.35
    shade_tab = rng.uniform(0.86, 1.10, size=cols + 1) if grade == 3 else rng.uniform(0.97, 1.03, size=cols + 1)
    shade = shade_tab[bd]
    lum = shade * (1.0 + amp * 0.22 * (streak - 0.5) * 2.0)
    if grade == 3:
        kn = np.zeros((n, n), np.float32)
        for _ in range(7):
            cx, cy = rng.random(), rng.random()
            dx = np.minimum(np.abs(uu - cx), 1.0 - np.abs(uu - cx)) * T / 1.0
            dy = np.minimum(np.abs(vv - cy), 1.0 - np.abs(vv - cy)) * T
            kn = np.maximum(kn, np.exp(-((dx / 0.45) ** 2 + (dy / 0.9) ** 2)))
        lum = lum * (1.0 - 0.45 * kn)
        check = (_noise_aniso(rng, n, cols * 25, 1, 2) > 0.80) & (_noise(rng, n, 6) > 0.5)
        lum = np.where(check, lum * 0.62, lum)
    lum = lum * (0.97 + 0.05 * fine)
    shadow = np.exp(-(ed / 0.45) ** 2) * np.where(on, 0.0, 1.0)      # batten casts onto the board
    lum = lum * (1.0 - 0.38 * shadow)
    lum = np.where(on, lum * 1.03, lum)
    rise = _smooth01(np.where(on, (bw / 2.0 - np.abs(xs - sp / 2.0)) / 0.5, 0.0))
    height = 0.30 + 0.55 * rise + amp * 0.10 * (streak - 0.5)
    seam = (np.abs(xs - 0.0) < 0.07) | (np.abs(xs - sp) < 0.07)
    height = np.where(seam & ~on, 0.12, height)
    rough = np.clip(0.70 + 0.2 * (0.5 - streak) * amp + 0.1 * (1.0 - rise), 0, 1)
    return height.astype(np.float32), np.clip(lum, 0, 1.2).astype(np.float32), rough.astype(np.float32)


def _wain_metal_maps(rng, n, uu, vv, fine):
    """Residential 9 in rib wall panel (36 in cover): trapezoid majors with lit flats
    (no dark valleys), a stiffening mini-rib in each pan, small fasteners, oil-canning."""
    period = 9.0
    x = (uu * 36.0) % period

    def trap(d, hb, ht, h):
        out = np.where(d <= ht, h, 0.0)
        sl = (d > ht) & (d < hb)
        return np.where(sl, h * (1.0 - (d - ht) / max(hb - ht, 1e-6)), out)

    major = trap(np.abs(x - period / 2.0), 1.1, 0.40, 1.0)
    minor = np.maximum(trap(np.abs(x - 2.25), 0.30, 0.10, 0.18), trap(np.abs(x - 6.75), 0.30, 0.10, 0.18))
    can = _noise(rng, n, 3)
    height = np.maximum(major, minor) + 0.05 * (can - 0.5)
    lum = np.ones((n, n), np.float32) * (0.97 + 0.06 * can) * (0.99 + 0.02 * fine)
    slope = (major > 0.03) & (major < 0.97)
    lum = np.where(slope, lum * 0.93, lum)
    lum = np.where(major >= 0.97, lum * 1.04, lum)
    y_in = vv * 36.0
    dist = np.sqrt((x - 3.15) ** 2 + np.minimum.reduce([np.abs(y_in - c) for c in (6.0, 18.0, 30.0)]) ** 2)
    lum = lum * (1.0 - 0.25 * np.clip(1.0 - dist / 0.14, 0, 1))
    rough = 0.22 + 0.12 * major + 0.04 * np.abs(can - 0.5)
    return np.clip(height, 0, 1).astype(np.float32), lum.astype(np.float32), np.clip(rough, 0, 1).astype(np.float32)


def _wain_stucco_maps(rng, n, uu, vv, fine):
    """Sand-float stucco: fine sand grit over soft trowel waves."""
    sand = rng.random((n, n)).astype(np.float32)
    wave = _noise(rng, n, 4)
    swirl = _noise_aniso(rng, n, 5, 9, 3)
    grains = _noise(rng, n, 6)
    height = 0.30 * wave + 0.25 * swirl + 0.55 * grains + 0.30 * sand
    lum = 0.88 + 0.10 * wave + 0.08 * (swirl - 0.5) + 0.16 * (grains - 0.5) + 0.10 * (sand - 0.5)
    lum = np.where(sand > 0.992, lum * 0.8, lum)
    return np.clip(height, 0, 1).astype(np.float32), lum.astype(np.float32)


def _wain_lap_maps(exposure, grade, rng, n, uu, vv, fine):
    """Fiber-cement / engineered-wood lap: horizontal cedarmill grain (wavy
    cathedral streaks along the board), crisp dark shadow under every butt,
    satin face. grade 1 = fiber cement (fine), 2 = LP cedar texture (deeper)."""
    courses = max(1, int(round(48.0 / float(exposure))))
    t = (vv * courses) % 1.0                              # 0 at the butt, 1 at the top edge
    row = np.minimum((vv * courses).astype(int), courses - 1)
    amp = 0.55 if grade == 1 else 1.0
    g1 = _noise_aniso(rng, n, 3, courses * 26, 3)         # long streaks along u
    g2 = _noise_aniso(rng, n, 7, courses * 60, 2)
    warp = _noise_aniso(rng, n, 2, courses * 3, 2)
    caths = np.sin((t * 5.5 + warp * 2.2 + g1 * 0.8) * math.pi * 2.0) * 0.5 + 0.5
    streak = 0.45 * g1 + 0.25 * g2 + 0.30 * caths
    board = rng.uniform(0.97, 1.03, size=courses)[row] if grade == 1 else rng.uniform(0.95, 1.05, size=courses)[row]
    lum = board * (1.0 + amp * 0.22 * (streak - 0.5) * 2.0) * (0.98 + 0.04 * fine)
    shadow = 0.28 + 0.72 * _smooth01(t / 0.07)           # dark crisp line under the butt
    lum = lum * shadow
    lum = lum * (0.94 + 0.08 * t)                         # face tilts up a touch toward the top
    height = np.where(t < 0.07, 0.10 + 6.0 * t, 0.52 + 0.30 * (1.0 - t)) + amp * 0.10 * (streak - 0.5)
    rough = np.clip(0.55 + 0.12 * (0.5 - streak) * amp + 0.25 * (1.0 - shadow), 0, 1)
    return np.clip(height, 0, 1).astype(np.float32), np.clip(lum, 0, 1.2).astype(np.float32), rough.astype(np.float32)


def texture_maps(name, n=None):
    """(height, albedo_rgb) float arrays (rows = v from 0 at the bottom)."""
    n = int(n or _TEX_SIZE)
    rng = _rng(name)
    v = (np.arange(n) + 0.5) / n
    vv, uu = np.meshgrid(v, v, indexing='ij')
    fine = _noise(rng, n, 5)
    kind, _, arg = name.partition(':')
    rough_override = None
    lum = np.ones((n, n), np.float32)
    height = np.zeros((n, n), np.float32)
    tint = None
    if kind == 'lap':
        e_s, _, joint = arg.partition(':')
        e = float(e_s)
        courses = max(1, int(round(48.0 / e)))
        t = (vv * courses) % 1.0                     # 0 at the butt, 1 at the top
        height = 1.0 - t
        # A sharp step at the course butt so clapboard reads in the normal map.
        height = np.where(t < 0.08, 0.05 + 3.0 * t, 0.45 + 0.55 * (1.0 - t))
        if joint == 'top':                            # dutch lap cove
            height = np.where(t > 0.55, 0.45 - (t - 0.55), 1.0 - t * 0.6)
            height = np.where(t < 0.06, height + 0.4, height)
        lum = 0.86 + 0.1 * t
        lum = np.where(t < 0.06, 0.55 + t * 3.0, lum)
        lum *= 0.96 + 0.06 * fine
    elif kind == 'batten':
        sp_s, _, bw_s = arg.partition(':')
        try:
            sp, bw = float(sp_s), float(bw_s)
        except (TypeError, ValueError):
            sp, bw = 12.0, 2.5
        cols = max(1, int(round(48.0 / sp)))
        x = (uu * cols) % 1.0 * sp
        on = np.abs(x - sp / 2.0) < bw / 2.0
        if bw < 1.2:
            # Vertical channel: recessed narrow vertical groove every sp inches.
            height = np.where(on, 0.0, 1.0)
            lum = np.where(on, 0.80, 1.0) * (0.98 + 0.04 * fine)
        else:
            height = np.where(on, 1.0, 0.0)
            lum = np.where(on, 1.0, 0.93) * (0.98 + 0.04 * fine)
    elif kind == 'shake':
        rows = 6
        t = (vv * rows) % 1.0
        row = (vv * rows).astype(int)
        widths = rng.uniform(5, 11, size=(rows, 16))
        edges = np.cumsum(widths, axis=1) / 48.0
        x = (uu + row * 0.37) % 1.0
        idx = np.zeros_like(x, dtype=int)
        for r in range(rows):
            sel = row == r
            idx[sel] = np.searchsorted(edges[r], x[sel])
        shade = rng.uniform(0.82, 1.05, size=(rows, 17))
        lum = shade[row, np.minimum(idx, 16)] * (0.92 + 0.12 * fine)
        gap = np.zeros_like(x, bool)
        for r in range(rows):
            sel = row == r
            d = np.min(np.abs(x[sel][:, None] - edges[r][None, :]), axis=1)
            gap[sel] = d < 0.004
        lum = np.where(gap, 0.45, lum)
        lum = np.where(t < 0.05, lum * 0.6, lum)
        height = 1.0 - t
    elif kind == 'shingle':
        rows = 6
        t = (vv * rows) % 1.0
        row = (vv * rows).astype(int)
        x = (uu * 3.0 + (row % 2) * 0.5 + row * 0.13) % 1.0
        tab = ((uu * 3.0 + (row % 2) * 0.5 + row * 0.13).astype(int) + row * 7) % 11
        shade = rng.uniform(0.7, 1.15, size=11)[tab]
        lum = shade * (0.85 + 0.3 * fine)
        lum = np.where(np.abs(x - 0.5) > 0.49, 0.5, lum)
        lum = np.where(t < 0.07, lum * 0.55, lum)
        grit = rng.random((n, n)).astype(np.float32)
        lum *= 0.9 + 0.2 * grit
        height = (1.0 - t) * 1.15 + 0.35 * grit
        height = np.where(np.abs(x - 0.5) > 0.49, height * 0.25, height)
        height = np.where(t < 0.07, height * 0.3, height)
    elif kind == 'standingseam':
        # Standing seam metal roof: 3 vertical lock seams across 48 in (16 in o.c.).
        per = 16.0
        x = (uu * 48.0) % per
        d = np.abs(x - per / 2.0)
        seam = np.clip(1.0 - np.maximum(d - 0.22, 0.0) / 0.35, 0.0, 1.0)
        height = seam
        sidewall = (d > 0.22) & (d < 0.70)
        lum = np.where(sidewall, 0.82, np.where(d <= 0.22, 1.05, 1.0)) * (0.99 + 0.02 * fine)
        rough_override = np.where(seam > 0.4, 0.20, 0.28).astype(np.float32)
    elif kind == 'metalrib':
        ribs = METAL_COVER_IN / METAL_RIB_OC_IN       # tile = one 3' sheet
        x = (uu * ribs) % 1.0 * METAL_RIB_OC_IN       # major rib every 12 in
        major = np.clip(1.0 - np.abs(x - METAL_RIB_OC_IN / 2) / 0.75, 0, 1)
        minor = np.clip(1.0 - np.abs(((x + 3.0) % 6.0) - 3.0) / 0.35, 0, 1) * 0.25
        height = np.maximum(major, minor)
    elif kind == 'macdrib':
        # Mac-D / AG rib: tall trapezoid majors 9 in o.c., two pencil
        # minors in each pan, exposed hex-head screws in the flats.
        period = MACD_RIB_OC_IN
        x = (uu * METAL_COVER_IN) % period            # 0..9 in within one module

        def _trap(d, half_base, half_top, h):
            out = np.zeros_like(d)
            out = np.where(d <= half_top, h, out)
            sl = (d > half_top) & (d < half_base)
            out = np.where(
                sl, h * (1.0 - (d - half_top) / max(half_base - half_top, 1e-6)), out)
            return out

        major = _trap(np.abs(x - period / 2.0), 1.15, 0.38, 1.0)
        minor = np.maximum(
            _trap(np.abs(x - 2.25), 0.28, 0.08, 0.22),
            _trap(np.abs(x - 6.75), 0.28, 0.08, 0.22),
        )
        height = np.maximum(major, minor)
        y_in = vv * METAL_COVER_IN

        def _circ(a, b, per):
            d = np.abs(a - b)
            return np.minimum(d, per - d)

        # One fastener per 9 in module, just left of the major, 12 in o.c.
        # along the sheet (rows at 6, 18, 30 in so the tile seam is clean).
        dx = _circ(x, 3.15, period)
        dy = np.minimum.reduce((
            _circ(y_in, 6.0, METAL_COVER_IN),
            _circ(y_in, 18.0, METAL_COVER_IN),
            _circ(y_in, 30.0, METAL_COVER_IN),
        ))
        dist = np.sqrt(dx * dx + dy * dy)
        washer = np.clip(1.0 - dist / 0.32, 0, 1)
        head = np.clip(1.0 - dist / 0.16, 0, 1)
        height = np.maximum(height, 0.14 * washer + 0.10 * head)
        # Sidewalls of the trapezoid read darker than the flat pan and the
        # rib cap so the 9 in pattern holds up at a distance, not only in
        # the normal map.
        # Keep mean luminance near 1 so tint_mode 1 shows the user's paint
        # colour (Light Stone, not a crushed olive). Ribs still read through
        # a modest sidewall darkening plus the normal map.
        lum = 1.0 - 0.04 * minor
        slope = (major > 0.02) & (major < 0.97)
        lum = np.where(slope, lum * 0.88, lum)
        lum = np.where(major >= 0.97, lum * 1.02, lum)
        lum = lum * (1.0 - 0.40 * washer) + 0.35 * head
    elif kind == 'stone':
        cols = STONE_COLORS.get(arg, STONE_COLORS['limestone'])
        cells = rng.random((40, 2))
        d = np.full((n, n), 9.0, np.float32)
        d2 = np.full((n, n), 9.0, np.float32)
        owner = np.zeros((n, n), int)
        # Wrap-around distance to 40 seeds (tiles seamlessly, 9x fewer passes).
        for k, (px, py) in enumerate(cells):
            dx = np.abs(uu - px)
            dx = np.minimum(dx, 1.0 - dx) * 1.4
            dy = np.abs(vv - py)
            dy = np.minimum(dy, 1.0 - dy)
            dist = (dx * dx + dy * dy).astype(np.float32)
            closer = dist < d
            d2 = np.where(closer, d, np.minimum(d2, dist))
            owner = np.where(closer, k, owner)
            d = np.where(closer, dist, d)
        edge = np.sqrt(d2) - np.sqrt(d)
        mortar = edge < 0.012
        pal = np.array([_rgb_of(c) for c in cols], np.float32)
        pick = rng.integers(0, len(cols), size=40)
        tint = pal[pick[owner]] * (0.85 + 0.25 * fine)[..., None]
        tint = np.where(mortar[..., None], np.array([0.62, 0.6, 0.56]), tint)
        height = np.where(mortar, 0.0, np.clip(edge * 25.0, 0, 1) * (0.7 + 0.3 * fine))
    elif kind == 'cutstone':
        rows = 8
        row = (vv * rows).astype(int)
        t = (vv * rows) % 1.0
        x = (uu * 3.0 + row * 0.41) % 1.0
        joint = (t < 0.04) | (np.abs(x - 0.5) > 0.485)
        lum = (0.8 + 0.3 * fine) * rng.uniform(0.85, 1.1, size=rows)[row]
        lum = np.where(joint, 0.55, lum)
        height = np.where(joint, 0.0, 0.8 + 0.2 * fine)
        tint = np.stack([lum * 0.78, lum * 0.74, lum * 0.68], -1)
    elif kind == 'brick':
        rows = 12
        row = (vv * rows).astype(int)
        t = (vv * rows) % 1.0
        x = (uu * 4.0 + (row % 2) * 0.5) % 1.0
        brick_id = ((uu * 4.0 + (row % 2) * 0.5).astype(int) * 13 + row * 7) % 23
        joint = (t < 0.14) | (x < 0.045)
        shade = rng.uniform(0.75, 1.1, size=23)[brick_id] * (0.9 + 0.15 * fine)
        tint = np.stack([0.62 * shade, 0.30 * shade, 0.24 * shade], -1)
        tint = np.where(joint[..., None], np.array([0.72, 0.70, 0.66]), tint)
        height = np.where(joint, 0.0, 1.0)
    elif kind in ('wbrick', 'wblock', 'wstone'):
        height, tint = _wain_masonry_maps(kind, arg, rng, n, uu, vv, fine)
        rough_override = np.clip(0.74 + 0.22 * (1.0 - height) + 0.06 * (fine - 0.5), 0.0, 1.0)
    elif kind == 'wlap':
        e_s, _, g_s = arg.partition(':')
        height, lum, rough_override = _wain_lap_maps(float(e_s), int(g_s or 1), rng, n, uu, vv, fine)
    elif kind == 'wshake':
        height, lum, rough_override = _wain_shake_maps(rng, n, uu, vv, fine)
    elif kind == 'wbatten':
        sp_s, _, rest = arg.partition(':')
        bw_s, _, g_s = rest.partition(':')
        height, lum, rough_override = _wain_batten_maps(
            float(sp_s), float(bw_s or 2.5), int(g_s or 1), rng, n, uu, vv, fine)
    elif kind == 'wmetal':
        height, lum, rough_override = _wain_metal_maps(rng, n, uu, vv, fine)
    elif kind == 'wstucco':
        height, lum = _wain_stucco_maps(rng, n, uu, vv, fine)
    elif kind == 'stucco':
        height = fine * 0.6 + 0.4 * rng.random((n, n)).astype(np.float32)
        lum = 0.94 + 0.08 * fine
    elif kind == 'concrete':
        height = fine * 0.5
        lum = 0.88 + 0.16 * fine
    elif kind == 'grass':
        blades = rng.random((n, n)).astype(np.float32)
        patches = _noise(_rng(name + ':patches'), n, 3)
        dry = _noise(_rng(name + ':dry'), n, 2)
        lum = 0.55 + 0.40 * fine + 0.18 * blades
        lum *= 0.78 + 0.40 * patches
        green = np.stack([lum * 0.70, lum * 1.05, lum * 0.48], -1)
        khaki = np.stack([lum * 1.05, lum * 0.95, lum * 0.45], -1)
        tint = green * (1.0 - dry[..., None] * 0.55) + khaki * (dry[..., None] * 0.55)
        height = blades * 0.85 + fine * 0.35 + 0.2 * patches
    elif kind == 'beadboard':
        # 3-1/2 in tongue-and-groove planks: a V-groove at each joint, a round bead
        # beside it, brush-marked paint on the flats (porch ceilings).
        cols = 14
        x = (uu * cols) % 1.0
        groove = _smooth01(1.0 - np.abs(x - 0.03) / 0.045)
        bead = np.exp(-((x - 0.15) / 0.045) ** 2)
        brush = _noise_aniso(rng, n, cols * 5, 2, 3)
        lum = (0.97 + 0.05 * (brush - 0.5)) * (1.0 - 0.60 * groove) * (1.0 + 0.10 * bead)
        lum = lum * (0.985 + 0.03 * fine)
        height = 0.70 - 0.62 * groove + 0.18 * bead + 0.02 * (brush - 0.5)
    elif kind == 'boards':
        cols = 9
        x = (uu * cols) % 1.0
        b = (uu * cols).astype(int)
        gap = (x < DECK_GAP_FRAC / 2) | (x > 1.0 - DECK_GAP_FRAC / 2)       # QB-A08: 1/8 in
        g1 = _noise_aniso(rng, n, cols * 12, 2, 3)
        g2 = _noise_aniso(rng, n, cols * 36, 4, 2)
        streak = 0.6 * g1 + 0.4 * g2
        # per-board colour and an end-to-end tone drift along the board
        bt = rng.uniform(0.84, 1.12, size=cols)[b]
        drift = 0.94 + 0.12 * _noise_aniso(rng, n, cols, 3, 1)
        kn = np.zeros((n, n), np.float32)
        for _ in range(5):
            cx, cy = rng.random(), rng.random()
            dx = np.minimum(np.abs(uu - cx), 1.0 - np.abs(uu - cx)) * 48.0
            dy = np.minimum(np.abs(vv - cy), 1.0 - np.abs(vv - cy)) * 48.0
            kn = np.maximum(kn, np.exp(-((dx / 0.5) ** 2 + (dy / 1.1) ** 2)))
        lum = bt * drift * (1.0 + 0.30 * (streak - 0.5) * 2.0) * (1.0 - 0.40 * kn)
        edge_d = np.minimum(x, 1.0 - x) * 5.33
        lum = lum * (0.78 + 0.22 * _smooth01(edge_d / 0.35))
        lum = np.where(gap, 0.28, lum)
        height = np.where(gap, 0.0, 0.62 + 0.18 * _smooth01(edge_d / 0.3) + 0.14 * (streak - 0.5) - 0.12 * kn)
    elif kind in ('wcomps', 'wcompg'):
        # Composite decking: capstock colour is even from board to board, a fine embossed grain
        # runs the length, edges are eased, gaps are narrow and dark.  'g' adds the grooved face.
        cols = 9
        x = (uu * cols) % 1.0
        b = (uu * cols).astype(int)
        gap = (x < DECK_GAP_FRAC / 2) | (x > 1.0 - DECK_GAP_FRAC / 2)       # QB-A08: 1/8 in
        emb = 0.6 * _noise_aniso(rng, n, cols * 30, 3, 2) + 0.4 * _noise_aniso(rng, n, cols * 70, 6, 2)
        bt = rng.uniform(0.95, 1.05, size=cols)[b]
        drift = 0.97 + 0.06 * _noise_aniso(rng, n, cols, 2, 1)
        edge_d = np.minimum(x, 1.0 - x) * 5.33
        lum = bt * drift * (1.0 + 0.16 * (emb - 0.5) * 2.0) * (0.84 + 0.16 * _smooth01(edge_d / 0.30))
        height = 0.7 + 0.12 * (emb - 0.5) + 0.1 * _smooth01(edge_d / 0.3)
        if kind == 'wcompg':
            xb = (x - 0.03) / 0.955
            gr = np.zeros_like(x)
            for k in range(7):
                c = 0.10 + k * 0.133
                gr = np.maximum(gr, np.exp(-((xb - c) / 0.014) ** 2))
            lum = lum * (1.0 - 0.30 * gr)
            height = height - 0.30 * gr
        lum = np.where(gap, 0.22, lum)
        height = np.where(gap, 0.0, height)
    elif kind == 'grain':
        g1 = _noise_aniso(rng, n, 6, 1, 3)
        g2 = _noise_aniso(rng, n, 26, 2, 2)
        warpd = _noise(rng, n, 3)
        rings = np.sin((uu * 14.0 + warpd * 0.9 + g1 * 0.5) * math.pi * 2.0) * 0.5 + 0.5
        lum = 0.82 + 0.16 * rings + 0.14 * (g2 - 0.5) + 0.06 * (fine - 0.5)
        height = 0.5 + 0.25 * rings + 0.15 * (g2 - 0.5)
    elif kind == 'glassrefl':
        # Soft diagonal light streaks, as on real panes by day. Periodic in
        # u + v, so it tiles with no seam whatever the pane size.
        d = (uu + vv) % 1.0
        b1 = np.exp(-((d - 0.30) / 0.07) ** 2)
        b2 = np.exp(-((d - 0.44) / 0.025) ** 2)
        b3 = np.exp(-((d - 0.80) / 0.12) ** 2)
        lum = 0.5 + 0.38 * b1 + 0.3 * b2 + 0.14 * b3 + 0.04 * fine
    elif kind == 'osb':
        flakes = _noise(rng, n, 12)          # same chip size on the 96 in tile
        lum = 0.8 + 0.35 * flakes
        height = flakes * 0.3
        # 4x8 panel joints (QB-A19): courses 48 in up, 96 in panels staggered half a panel.
        jw = max(1.5 / n, 0.15 / OSB_TILE[0])
        row = (vv * 2.0).astype(int)
        jx = (uu + 0.5 * row) % 1.0
        joint = (np.minimum(jx, 1.0 - jx) < jw) | (np.minimum((vv * 2.0) % 1.0, 1.0 - (vv * 2.0) % 1.0) < jw * 2.0)
        lum = np.where(joint, lum * 0.45, lum)
        height = np.where(joint, 0.0, height)
    if tint is None:
        tint = np.repeat(lum[..., None], 3, axis=2)
    if rough_override is not None:
        rough = rough_override
    elif kind == 'lap':
        courses_t = (vv * max(1, int(round(48.0 / float(arg.partition(':')[0] or 4))))) % 1.0
        rough = 0.48 + 0.28 * (1.0 - courses_t) + 0.08 * fine
        rough = np.where(courses_t < 0.06, np.minimum(rough + 0.18, 1.0), rough)
    elif kind == 'shingle':
        rough = 0.70 + 0.25 * grit + 0.08 * (1.0 - t)
    elif kind == 'grass':
        rough = 0.82 + 0.14 * blades
    elif kind == 'macdrib':
        rough = 0.20 + 0.10 * major + 0.04 * minor
        rough = np.where(head > 0.3, 0.14, rough)
    else:
        rough = np.clip(0.55 + 0.3 * (1.0 - lum) + 0.15 * height, 0.0, 1.0)
    height, tint, rough = _scan_overlay(kind, n, height, tint, rough)
    return (np.asarray(height, np.float32),
            np.clip(np.asarray(tint, np.float32), 0, 1),
            np.clip(np.asarray(rough, np.float32), 0, 1))


# -- CC0 scan detail (owner t809u) --------------------------------------------------------------
# Real scanned surface grain (CC0, see assets/ASSETS.md) is high-passed and laid over the baked
# procedural maps: our layout (courses, joints, colours, product scale) stays, the scan supplies the
# chips, pores, fibres and lichen speckle a generator cannot fake.  Luminance only, so the user's
# colour is never changed; no scan colour leaks in.
_SCAN_DETAIL = {
    # kind: (folder, colour map, height map, tiles per bake, albedo amt, height amt, rough amt)
    'wstone': ('pbr_detail/Bricks099', 'Bricks099_1K-JPG_Color.jpg', 'Bricks099_1K-JPG_Displacement.jpg',
               2, 0.30, 0.060, 0.10),
    'wblock': ('pbr/Concrete034', 'Concrete034_2K-JPG_Color.jpg', 'Concrete034_2K-JPG_Displacement.jpg',
               3, 0.22, 0.030, 0.08),
    'wshake': ('pbr_detail/WoodSiding011', 'WoodSiding011_1K-JPG_Color.jpg',
               'WoodSiding011_1K-JPG_Displacement.jpg', 1, 0.20, 0.050, 0.05),
    'wstucco': ('pbr/WhiteStucco02', 'white_stucco_02_diff_1k.jpg', 'white_stucco_02_disp_1k.jpg',
                2, 0.20, 0.050, 0.06),
    'wmetal': ('pbr/Metal032', 'Metal032_1K-JPG_Color.jpg', 'Metal032_1K-JPG_Displacement.jpg',
               2, 0.07, 0.010, 0.05),
}
_SCAN_CACHE: dict = {}


def _scan_gray(path, n, reps):
    """High-passed luminance of a scan, tiled ``reps`` times over an n x n map; None when absent."""
    key = (path, n, reps)
    if key in _SCAN_CACHE:
        return _SCAN_CACHE[key]
    out = None
    try:
        from PySide6.QtGui import QImage
        img = QImage(path)
        if not img.isNull():
            m = max(8, n // reps)
            img = img.convertToFormat(QImage.Format.Format_Grayscale8).scaled(
                m, m, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
            a = np.frombuffer(img.constBits(), np.uint8).reshape(m, img.bytesPerLine())[:, :m]
            a = a.astype(np.float32) / 255.0
            f = np.fft.rfft2(a)
            ky = np.fft.fftfreq(m)[:, None]
            kx = np.fft.rfftfreq(m)[None, :]
            low = np.exp(-(kx * kx + ky * ky) / (2 * (1.0 / 24.0) ** 2))     # ~24 px lows removed
            hp = np.fft.irfft2(f * (1.0 - low), s=(m, m)).astype(np.float32)
            hp /= max(float(np.percentile(np.abs(hp), 97)), 1e-4)
            hp = np.clip(hp, -1.0, 1.0)
            t = np.tile(hp, (reps + 1, reps + 1))[:n, :n]
            out = t if t.shape == (n, n) else None
    except Exception:
        out = None
    _SCAN_CACHE[key] = out
    return out


def _scan_overlay(kind, n, height, tint, rough):
    spec = _SCAN_DETAIL.get(kind)
    if spec is None or os.environ.get('DENNCAD_NO_SCAN') == '1':
        return height, tint, rough
    root = Path(__file__).resolve().parent / 'assets'
    d = root / spec[0]
    lum = _scan_gray(str(d / spec[1]), n, spec[3])
    hgt = _scan_gray(str(d / spec[2]), n, spec[3])
    if lum is not None:
        tint = np.clip(np.asarray(tint, np.float32) * (1.0 + spec[4] * lum[..., None]), 0.0, 1.0)
    if hgt is not None:
        height = np.asarray(height, np.float32) + spec[5] * hgt
        rough = np.asarray(rough, np.float32) - spec[6] * hgt
    return height, tint, rough


def normal_from_height(height, strength=3.0):
    gy, gx = np.gradient(height.astype(np.float32))
    nx = -gx * strength
    ny = -gy * strength
    nz = np.ones_like(nx)
    ln = np.sqrt(nx * nx + ny * ny + nz * nz)
    return np.stack([nx / ln, ny / ln, nz / ln], -1)


def texture_rgba(name, kind, size=None):
    """RGBA8 bytes, rows top-down for QQuick3DTextureData (v=0 is the bottom row).

    Cached per (name, kind, size) for the whole session: reopening the 3D
    window or rebuilding the scene never regenerates a texture.
    """
    size = int(size or _TEX_SIZE)
    key = (name, kind, size)
    b = _TEX_CACHE.get(key)
    if b is None:
        height, tint, rough = texture_maps(name, n=size)
        rough_rgb = np.repeat(rough[..., None], 3, axis=2)
        for k, arr in (('normal', normal_from_height(height, 8.0 * size / 512.0) * 0.5 + 0.5),
                       ('albedo', tint),
                       ('roughness', rough_rgb)):
            rgba = np.concatenate([arr, np.ones(arr.shape[:2] + (1,), np.float32)], -1)
            rgba = (np.clip(rgba, 0, 1) * 255 + 0.5).astype(np.uint8)
            _TEX_CACHE[(name, k, size)] = np.ascontiguousarray(rgba[::-1]).tobytes()
        b = _TEX_CACHE[key]
    return b


def ground_fade_rgba(n=256):
    """White RGBA8 whose alpha falls off radially: the ground plane's edge
    melts into the sky's horizon haze instead of ending in a hard line."""
    key = ('groundfade', 'alpha', n)
    b = _TEX_CACHE.get(key)
    if b is None:
        v = (np.arange(n) + 0.5) / n - 0.5
        r = np.sqrt(v[:, None] ** 2 + v[None, :] ** 2) / 0.5          # 0 centre, 1 edge
        t = np.clip((r - 0.45) / 0.5, 0.0, 1.0)
        a = 1.0 - t * t * (3 - 2 * t)
        rgba = np.ones((n, n, 4), np.float32)
        rgba[..., 3] = a
        b = _TEX_CACHE[key] = (rgba * 255 + 0.5).astype(np.uint8).tobytes()
    return b


# -- sky: equirectangular gradient (light probe + background) --------------
