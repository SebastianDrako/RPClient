"""Simula el crecimiento de Quillacocha (ciudad ficticia) sobre el relieve real del Páramo de Sumapaz.

La ciudad nace pequeña y crece por pasos de 5 años, de 1600 a 2025:

* Fundación (Leyes de Indias, 1573): plaza mayor en un sitio plano, alto y cerca del agua;
  iglesia y cabildo frente a la plaza; cuadrícula (damero) de cuadras de ~100 m.
* Caminos: el camino real hacia Usme/Bogotá, Nazareth y Pasca sigue la ruta de menor
  pendiente. Desde 1958 es carretera.
* Crecimiento: cada paso hay una demanda de casas según la población. Primero se ocupan los
  solares de las cuadras abiertas, mejor cuanto más cerca de la plaza, más plano y junto
  a un camino. Si faltan solares:
    - se abre una cuadra nueva del damero, solo si el terreno es suave;
    - si no cabe el damero (pendiente, quebradas, laguna), desde 1900 nacen calles
      orgánicas que buscan la pendiente máxima permitida y terminan siguiendo las curvas de
      nivel. Desde 1960 se permiten laderas más empinadas (barrios de invasión).
* Hitos que aparecen con los años: convento, ermita en el cerro, cementerio fuera del
  pueblo (reformas borbónicas), plaza de mercado, hospital, colegio, terminal, coliseo.

* Estratos (1 a 6, al estilo colombiano; antes de los años 80 son el equivalente social):
    - Cada paso llegan hogares de cada estrato según una proporción que cambia con la época.
      Eligen casa de mayor a menor estrato: los de arriba escogen primero y los de abajo
      se quedan con lo que queda y pueden pagar.
    - Lo que valora cada estrato: en la Colonia, estar cerca de la plaza. Desde ~1880 las
      élites prefieren la vista a la laguna (calculada con línea de visión sobre el relieve),
      terreno suave, acceso por vía, lejos de quebradas, cementerio, terminal y mercado, y
      vecinos de su misma clase. Los estratos bajos aceptan ladera y riesgo.
    - Dinámicas: huida de las élites del centro (1900–1980), legalización de barrios de
      invasión (estrato 1 → 2) y recuperación parcial del centro histórico desde 1995.
    - Desde 1985 aparecen conjuntos cerrados en lomas con vista.

Salidas (en la carpeta del script):
  quillacocha_evolucion.png         — seis momentos de la historia, coloreados por estrato
  quillacocha_evolucion.gif         — animación década a década
  quillacocha_2025.png              — mapa final por estrato, con barrios nombrados
  quillacocha_2025_epocas.png       — mapa final por época de construcción
  barrios_2025.json                 — barrios con estrato, época y número de casas

Uso: python simular_ciudad.py [semilla]
Requiere: numpy, scipy, matplotlib, pillow.
"""
import heapq
import io
import json
import math
import os
import sys
import tempfile
import urllib.request

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LightSource, LinearSegmentedColormap, ListedColormap
from matplotlib.patches import FancyArrow, Polygon
from PIL import Image
from scipy import ndimage as nd

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 7
CENTER = (4.1880, -74.2525)
HALF = 0.030            # medio lado del mapa en grados (~3,3 km)
ZOOM = 14               # ~9,5 m por píxel
HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(SEED)

# =============================================================== relieve real
def tile_xy(lat, lon):
    n = 2 ** ZOOM
    x = (lon + 180) / 360 * n
    y = (1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * n
    return x, y


def fetch_dem(lat0, lat1, lon0, lon1):
    cache = os.path.join(tempfile.gettempdir(), f"quillacocha_dem_{lat0:.4f}_{lon0:.4f}_{ZOOM}.npy")
    if os.path.exists(cache):
        return np.load(cache)
    x0, y0 = tile_xy(lat1, lon0)
    x1, y1 = tile_xy(lat0, lon1)
    tx, ty = range(int(x0), int(x1) + 1), range(int(y0), int(y1) + 1)
    rows = []
    for j in ty:
        row = []
        for i in tx:
            url = f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{ZOOM}/{i}/{j}.png"
            raw = urllib.request.urlopen(url, timeout=30).read()
            a = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")).astype(float)
            row.append(a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768)
        rows.append(np.hstack(row))
    dem = np.vstack(rows)
    px = lambda v, base: int(round((v - base) * 256))
    dem = dem[px(y0, ty[0]):px(y1, ty[0]), px(x0, tx[0]):px(x1, tx[0])]
    np.save(cache, dem)
    return dem


lat0, lat1 = CENTER[0] - HALF, CENTER[0] + HALF
lon0, lon1 = CENTER[1] - HALF, CENTER[1] + HALF
dem = nd.gaussian_filter(fetch_dem(lat0, lat1, lon0, lon1), 1.2)
H, W = dem.shape
CELL = (lat1 - lat0) * 111_000 / H
EXT = (-W / 2 * CELL, W / 2 * CELL, -H / 2 * CELL, H / 2 * CELL)
gy, gx = np.gradient(dem, CELL)
slope = np.degrees(np.arctan(np.hypot(gx, gy)))
yy, xx = np.mgrid[0:H, 0:W]


def rc(x, y):
    return int(np.clip(H / 2 - y / CELL, 0, H - 1)), int(np.clip(W / 2 + x / CELL, 0, W - 1))


def xy(r, c):
    return (c - W / 2) * CELL, (H / 2 - r) * CELL


def at(arr, x, y):
    return arr[rc(x, y)]


def inside(x, y, margin=60):
    return EXT[0] + margin < x < EXT[1] - margin and EXT[2] + margin < y < EXT[3] - margin


def to_lonlat(x, y):
    r, c = H / 2 - y / CELL, W / 2 + x / CELL
    return lon0 + (c + .5) / W * (lon1 - lon0), lat1 - (r + .5) / H * (lat1 - lat0)


# ================================================== hidrología: laguna y quebradas
def priority_flood(z):
    out, seen, pq = z.copy(), np.zeros(z.shape, bool), []
    for r in range(H):
        for c in (0, W - 1):
            heapq.heappush(pq, (z[r, c], r, c)); seen[r, c] = True
    for c in range(W):
        for r in (0, H - 1):
            if not seen[r, c]:
                heapq.heappush(pq, (z[r, c], r, c)); seen[r, c] = True
    while pq:
        v, r, c = heapq.heappop(pq)
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < H and 0 <= cc < W and not seen[rr, cc]:
                seen[rr, cc] = True
                out[rr, cc] = max(z[rr, cc], v + 1e-3)
                heapq.heappush(pq, (out[rr, cc], rr, cc))
    return out


filled = priority_flood(dem)
ponds = (filled - dem) > 1.0
merged = nd.binary_closing(ponds, iterations=6) | ponds
lab, n = nd.label(merged)
sizes = nd.sum(np.ones_like(dem), lab, range(1, n + 1))
best, best_area = None, 0
for k in range(n):
    rr_, cc_ = np.nonzero(lab == k + 1)
    if np.min(np.hypot(rr_ - H / 2, cc_ - W / 2)) * CELL < 1800 and sizes[k] > best_area:
        best, best_area = k + 1, sizes[k]
lake = nd.binary_fill_holes(nd.binary_dilation(nd.binary_opening(lab == best, iterations=2), iterations=2))
lab2, n2 = nd.label(ponds & ~lake)
sizes2 = nd.sum(np.ones_like(dem), lab2, range(1, n2 + 1))
small_ponds = np.isin(lab2, np.nonzero(sizes2 >= 12)[0] + 1)
water = lake | small_ponds

NBR = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
order = np.argsort(filled, axis=None)[::-1]
acc = np.ones(H * W)
fz = filled.ravel()
for idx in order:
    r, c = divmod(int(idx), W)
    bk, bd = -1, 0.0
    for dr, dc in NBR:
        rr, cc = r + dr, c + dc
        if 0 <= rr < H and 0 <= cc < W:
            d = (fz[idx] - fz[rr * W + cc]) / math.hypot(dr, dc)
            if d > bd:
                bk, bd = rr * W + cc, d
    if bk >= 0:
        acc[bk] += acc[idx]
acc_km2 = acc.reshape(H, W) * CELL * CELL / 1e6
streams = (acc_km2 > 0.25) & ~lake            # quebradas que se dibujan
rivers = (acc_km2 > 2.0) & ~lake              # cauces grandes: la ciudad no los cruza con cuadras
dist_water = nd.distance_transform_edt(~water) * CELL
dist_lake = nd.distance_transform_edt(~lake) * CELL
dist_stream = nd.distance_transform_edt(~streams) * CELL
dist_river = nd.distance_transform_edt(~rivers) * CELL
dist_bigwater = nd.distance_transform_edt(~(lake | rivers)) * CELL
drained = np.zeros((H, W), bool)              # pozos desecados y quebradas canalizadas bajo la ciudad

# vista a la laguna: fracción de puntos de la laguna visibles (línea de visión sobre el relieve)
def lake_view():
    step = 4
    hc, wc = H // step, W // step
    zc = dem[::step, ::step][:hc, :wc]
    R, C = np.mgrid[0:hc, 0:wc]
    lr_, lc_ = np.nonzero(lake)
    pick = rng.choice(len(lr_), size=min(40, len(lr_)), replace=False)
    seen = np.zeros((hc, wc))
    for k in pick:
        tr, tc = lr_[k] / step, lc_[k] / step
        zt = dem[lr_[k], lc_[k]] + 1.0
        vis = np.ones((hc, wc), bool)
        for t in np.linspace(0.04, 0.96, 28):
            rr_ = np.clip(np.rint(R + (tr - R) * t).astype(int), 0, hc - 1)
            cc_ = np.clip(np.rint(C + (tc - C) * t).astype(int), 0, wc - 1)
            sight = (zc + 6) * (1 - t) + zt * t
            vis &= zc[rr_, cc_] <= sight + 0.5
        dist_ok = np.hypot(R - tr, C - tc) * step * CELL < 2500   # más allá de 2,5 km la vista ya no cuenta
        seen += vis & dist_ok
    v = seen / len(pick)
    return np.clip(nd.zoom(v, (H / hc, W / wc), order=1)[:H, :W], 0, 1)


view = np.clip(lake_view() / 0.45, 0, 1)   # 0 = no ve la laguna · 1 = buena vista
LAKE_LEVEL = float(np.median(dem[lake]))

# ============================================================ fundación (1600)
# Leyes de Indias: sitio llano, algo elevado, sano, con agua cerca y buenas entradas.
# explanada amplia: pendiente media en 300 m y en 700 m, lejos de cauces grandes
mean_slope = nd.uniform_filter(slope, int(300 / CELL))
wide_slope = nd.uniform_filter(slope, int(700 / CELL))
wet = nd.uniform_filter((water | rivers).astype(float), int(500 / CELL))
dist_c = np.hypot(yy - H / 2, xx - W / 2) * CELL
score = (mean_slope + 1.5 * wide_slope + 60 * wet + np.where((dist_lake > 250) & (dist_lake < 900), 0, 50)
         + dist_c / 600 + np.where(water | (dist_river < 120), 99, 0))
pr, pc = np.unravel_index(np.argmin(score), score.shape)
PLAZA = np.array(xy(pr, pc))

# orientación del damero: ejes cardinales girados según el eje del terreno llano
near = (np.hypot(yy - pr, xx - pc) * CELL < 1000) & (slope < 8) & ~water
pts = np.column_stack([xx[near] - pc, -(yy[near] - pr)]).astype(float)
ev, evec = np.linalg.eigh(np.cov(pts.T))
theta = math.atan2(evec[1, -1], evec[0, -1]) % (math.pi / 2)
if theta > math.pi / 4:
    theta -= math.pi / 2
theta = float(np.clip(theta, -math.radians(25), math.radians(25)))
U = np.array([math.cos(theta), math.sin(theta)])
V = np.array([-math.sin(theta), math.cos(theta)])
BLOCK, STREET = 84.0, 14.0
STEP = BLOCK + STREET


def gpt(i, j, du=0.0, dv=0.0):
    return PLAZA + (i * STEP + du) * U + (j * STEP + dv) * V


def block_quad(i, j, half):
    return np.array([gpt(i, j, a * half, b * half) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


# ============================================================ caminos reales
def least_cost(start, goal):
    step = 3
    h2, w2 = H // step, W // step
    s_ = slope[::step, ::step][:h2, :w2]
    cost = 1 + (s_ / 6) ** 2 + np.where(water[::step, ::step][:h2, :w2], 1e4, 0)
    sr, sc = rc(*start)
    sr, sc = sr // step, sc // step
    dist = np.full((h2, w2), np.inf)
    prev = {}
    dist[sr, sc] = 0
    pq = [(0.0, sr, sc)]
    while pq:
        dcur, r, c = heapq.heappop(pq)
        if dcur > dist[r, c]:
            continue
        if goal(r, c, h2, w2):
            path = [(r, c)]
            while (r, c) in prev:
                r, c = prev[(r, c)]
                path.append((r, c))
            return np.array([xy(rr * step, cc * step) for rr, cc in path[::-1]])
        for dr, dc in NBR:
            rr, cc = r + dr, c + dc
            if 0 <= rr < h2 and 0 <= cc < w2:
                nd_ = dcur + cost[rr, cc] * math.hypot(dr, dc)
                if nd_ < dist[rr, cc]:
                    dist[rr, cc] = nd_
                    prev[(rr, cc)] = (r, c)
                    heapq.heappush(pq, (nd_, rr, cc))
    return np.zeros((0, 2))


ROADS = {
    "Usme · Bogotá ↑": least_cost(PLAZA, lambda r, c, h, w: r == 0),
    "Nazareth ↓": least_cost(PLAZA, lambda r, c, h, w: r == h - 1),
    "← Pasca": least_cost(PLAZA, lambda r, c, h, w: c == 0),
}
road_mask = np.zeros((H, W), bool)
for road in ROADS.values():
    for x, y in road:
        road_mask[rc(x, y)] = True
dist_road = nd.distance_transform_edt(~road_mask) * CELL

# ============================================================== estado
occ = np.zeros((H, W), np.int32)     # 0 libre · -1 damero/hitos · >0 id de calle orgánica
reserved = np.zeros((H, W), bool)    # recintos (hospitales, cementerio) que el damero no puede invadir
blocks = {}                          # (i, j) -> año en que se abrió la cuadra
special = {}                         # (i, j) -> nombre del hito que ocupa la cuadra
lots = []                            # solares: dict(pos, poly, built, kind, unit, ...)
streets = []                         # calles orgánicas, conjuntos y senderos
units = {}                           # unidad urbana (cuadra, calle de barrio, conjunto) -> estrato e historia
landmarks = []                       # (nombre, (x, y), año, símbolo)
compounds = []                       # recintos amurallados con pabellones (hospitales psiquiátricos)
events = []                          # (año, texto)
lot_grid = {}                        # índice espacial grueso para no solapar casas
DENS = None                          # mezcla social alrededor de cada punto (se recalcula cada paso)


def mark_occ(poly, value):
    xs, ys = poly[:, 0], poly[:, 1]
    r0, c0 = rc(xs.min(), ys.max())
    r1, c1 = rc(xs.max(), ys.min())
    occ[r0:r1 + 1, c0:c1 + 1] = np.where(occ[r0:r1 + 1, c0:c1 + 1] == 0, value, occ[r0:r1 + 1, c0:c1 + 1])


def lot_free(p, min_d=9.0):
    key = (int(p[0] // 20), int(p[1] // 20))
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for q in lot_grid.get((key[0] + dx, key[1] + dy), ()):
                if (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 < min_d ** 2:
                    return False
    return True


# ------------------------------------------------------------ unidades y estrato
def new_unit(uid, kind, year, est, pos):
    units[uid] = dict(kind=kind, start=year, hist=[(year, est)], pos=np.array(pos, float))
    return uid


def unit_est(uid, year=None):
    hist = units[uid]["hist"]
    if year is None:
        return hist[-1][1]
    e = hist[0][1]
    for y, v in hist:
        if y <= year:
            e = v
    return e


def lot_est(l, year=None):
    return unit_est(l["unit"], year)


def lot_dict(p, poly, kind, unit):
    r_, c_ = rc(*p)
    return dict(pos=p, poly=poly, built=None, kind=kind, unit=unit,
                d=float(np.hypot(*(p - PLAZA))), road=float(dist_road[r_, c_]) < 40)


def add_lot(p, poly, kind, unit):
    key = (int(p[0] // 20), int(p[1] // 20))
    lot_grid.setdefault(key, []).append(p)
    lots.append(lot_dict(p, poly, kind, unit))


# ------------------------------------------------------------ damero
def open_block(i, j, year, est=None):
    blocks[(i, j)] = year
    q = block_quad(i, j, STEP / 2)
    mark_occ(q, -1)
    r0, c0 = rc(q[:, 0].min(), q[:, 1].max()); r1, c1 = rc(q[:, 0].max(), q[:, 1].min())
    drained[r0:r1 + 1, c0:c1 + 1] |= (small_ponds | streams)[r0:r1 + 1, c0:c1 + 1]
    if (i, j) in special:
        return
    uid = new_unit(("b", i, j), "cuadra", year, est, gpt(i, j))
    # solares coloniales grandes; las cuadras nuevas se lotean más fino (y más aún las populares)
    per_side = 4 if year < 1850 else (5 if year < 1950 else 7)
    if year >= 1950 and est >= 5:
        per_side = 5
    hb = BLOCK / 2
    depth = 22 if (year < 1850 or est >= 5) else 17
    w = BLOCK / per_side
    for side in range(4):
        for k in range(per_side):
            t = -1 + (2 * k + 1) / per_side
            a, b = [(t, -1), (1, t), (-t, 1), (-1, -t)][side]
            cu, cv = a * (hb - depth / 2), b * (hb - depth / 2)
            su, sv = (w - 1.5, depth) if side in (0, 2) else (depth, w - 1.5)
            poly = np.array([gpt(i, j, cu + p_ * su / 2, cv + q_ * sv / 2)
                             for p_, q_ in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            p = gpt(i, j, cu, cv)
            lot_grid.setdefault((int(p[0] // 20), int(p[1] // 20)), []).append(p)
            lots.append(lot_dict(p, poly, "damero", uid) | {"blk": (i, j)})


def block_ok(i, j, max_slope, year):
    c = gpt(i, j)
    if not inside(*c, 120):
        return False
    probes = [c] + [gpt(i, j, a * 40, b * 40) for a in (-1, 1) for b in (-1, 1)]
    for p in probes:
        r_, c_ = rc(*p)
        if occ[r_, c_] > 0 or reserved[r_, c_] or dist_bigwater[r_, c_] < 35:   # ni calles ajenas ni recintos
            return False
        if year < 1900 and (dist_water[r_, c_] < 30 or dist_stream[r_, c_] < 12):
            return False
    ms = np.mean([at(slope, *p) for p in probes])
    rise = max(at(dem, *p) for p in probes) - min(at(dem, *p) for p in probes)
    return ms < max_slope and rise < 0.2 * BLOCK


def grid_slope_limit(year):
    return 9 if year < 1850 else (11 if year < 1950 else 12)


def candidate_blocks(year):
    cand = set()
    for (i, j) in blocks:
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            k = (i + di, j + dj)
            if k not in blocks:
                cand.add(k)
    out = []
    for k in cand:
        if block_ok(*k, grid_slope_limit(year), year):
            # compacidad: se prefiere rellenar huecos rodeados de cuadras antes que estirar el damero
            nb = sum((k[0] + a, k[1] + b) in blocks for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b)
            out.append((nb, k))
    return out


# ------------------------------------------------------------ calles orgánicas
def place_houses_along(pts, kind, unit, spacing=11.5, offset=11):
    seg = np.hypot(*np.diff(pts, axis=0).T)
    cum = np.concatenate([[0], np.cumsum(seg)])
    for s in np.arange(6, cum[-1] - 4, spacing):
        k = min(max(np.searchsorted(cum, s) - 1, 0), len(pts) - 2)
        p, q = pts[k], pts[k + 1]
        t = (q - p) / (np.linalg.norm(q - p) + 1e-9)
        nrm = np.array([-t[1], t[0]])
        base = p + t * (s - cum[k])
        for side in (-1, 1):
            ctr = base + nrm * side * offset
            if not inside(*ctr, 30):
                continue
            r_, c_ = rc(*ctr)
            if water[r_, c_] or slope[r_, c_] > 32 or occ[r_, c_] == -1 or dist_stream[r_, c_] < 8:
                continue
            if not lot_free(ctr, min_d=spacing - 2.5):
                continue
            big = 1.35 if kind == "conjunto" else 1.0
            w_, h_ = rng.uniform(7.5, 10) * big, rng.uniform(8, 11) * big
            poly = np.array([ctr + t * a * w_ / 2 + nrm * b * h_ / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            add_lot(ctr, poly, kind, unit)


def new_street(start, heading, year, gmax, kind, unit=None):
    sid = len(streets) + 1
    streets.append(dict(pts=[np.array(start, float)], heading=heading, active=True, year=year,
                        gmax=gmax, kind=kind, id=sid, length=0.0, unit=unit,
                        max_len=rng.uniform(250, 650)))
    return streets[-1]


def grow_street(st, year):
    """Avanza una calle orgánica 20 m eligiendo el rumbo con pendiente tolerable."""
    if not st["active"]:
        return 0
    p = st["pts"][-1]
    best_h, best_s = None, -1e9
    for dh in np.radians([-45, -30, -15, 0, 15, 30, 45]):
        h = st["heading"] + dh
        q = p + 20 * np.array([math.cos(h), math.sin(h)])
        if not inside(*q, 80):
            continue
        r_, c_ = rc(*q)
        grade = abs(dem[r_, c_] - at(dem, *p)) / 20
        if water[r_, c_] or dist_stream[r_, c_] < 12 or grade > st["gmax"] or occ[r_, c_] == -1:
            continue
        o = occ[max(0, r_ - 3):r_ + 4, max(0, c_ - 3):c_ + 4]
        if np.any((o > 0) & (o != st["id"])):
            continue
        out = np.dot(q - PLAZA, q - p) / (np.linalg.norm(q - PLAZA) * 20 + 1e-9)  # tendencia a alejarse
        sc = -abs(dh) * 1.2 - grade * 4 + out * 0.6 + rng.normal(0, .15)
        if sc > best_s:
            best_h, best_s = h, sc
    if best_h is None or st["length"] > st["max_len"]:
        st["active"] = False
        return 0
    q = p + 20 * np.array([math.cos(best_h), math.sin(best_h)])
    st["pts"].append(q)
    st["heading"] = best_h
    st["length"] += 20
    for a in np.linspace(0, 1, 4):
        r_, c_ = rc(*(p + (q - p) * a))
        if occ[r_, c_] == 0:
            occ[r_, c_] = st["id"]
    before = len(lots)
    place_houses_along(np.array([p, q]), st["kind"], st["unit"])
    if rng.random() < 0.10:  # ramal: sigue siendo el mismo barrio
        side = rng.choice([-1, 1])
        new_street(q, best_h + side * math.pi / 2, year, st["gmax"], st["kind"], st["unit"])
    return len(lots) - before


def street_grade_limit(year):
    return 0.10 if year < 1950 else (0.18 if year < 1975 else 0.24)


def frontier_candidates(year):
    """Puntos de arranque para un barrio nuevo: borde del damero, de los caminos o de otras calles."""
    cands = []
    for (i, j) in blocks:
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if (i + di, j + dj) not in blocks:
                p = gpt(i, j, di * STEP * .55, dj * STEP * .55)
                h = math.atan2(*(U * di + V * dj)[::-1])
                cands.append((p, h))
    for road in ROADS.values():
        for k in range(0, len(road) - 1, 3):
            p = road[k]
            if 150 < np.linalg.norm(p - PLAZA) < 900 + max(0, year - 1900) * 6:
                t = road[k + 1] - road[k]
                h = math.atan2(t[1], t[0]) + rng.choice([-1, 1]) * math.pi / 2
                cands.append((p + 25 * np.array([math.cos(h), math.sin(h)]), h))
    for st in streets:
        if len(st["pts"]) > 3 and st["kind"] != "sendero":
            k = rng.integers(1, len(st["pts"]) - 1)
            t = st["pts"][k] - st["pts"][k - 1]
            h = math.atan2(t[1], t[0]) + rng.choice([-1, 1]) * math.pi / 2
            cands.append((st["pts"][k], h))
    return [(p, h) for p, h in cands if inside(*p, 80) and occ[rc(*p)] >= 0]


# ------------------------------------------------------------ conjuntos cerrados
def conjunto_seed(year):
    """Mejor claro libre para un conjunto cerrado: loma suave con vista y acceso."""
    clear = nd.binary_erosion((occ == 0) & ~water & (dist_stream > 15), iterations=int(105 / CELL))
    ok = clear & (slope < 13) & (dist_road < 450) & (view > 0.25)
    ok &= (xx > 40) & (xx < W - 40) & (yy > 40) & (yy < H - 40)
    dp = np.hypot(yy - pr, xx - pc) * CELL
    ok &= (dp > 500) & (dp < 2600)
    if not ok.any():
        return None
    sc = np.where(ok, 3 * view - dist_road / 400 - dp / 3000 + rng.random((H, W)) * 0.4, -np.inf)
    if DENS is not None:
        lo_r = nd.zoom(DENS[1][2], (H / DENS[1][2].shape[0], W / DENS[1][2].shape[1]), order=0)[:H, :W]
        sc = sc - 3 * lo_r                       # lejos de barrios populares
    r_, c_ = np.unravel_index(np.argmax(sc), sc.shape)
    h = math.atan2(-gy[r_, c_], gx[r_, c_]) + math.pi / 2   # a lo largo de la curva de nivel
    return np.array(xy(r_, c_)), h


def make_conjunto(center, heading, year, est):
    """Conjunto cerrado: anillo vial de ~160 x 90 m, casas a ambos lados, una sola portería."""
    t = np.array([math.cos(heading), math.sin(heading)]); n_ = np.array([-t[1], t[0]])
    a, b = rng.uniform(65, 90), rng.uniform(38, 50)
    ring = np.array([center + t * sa * a + n_ * sb * b for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))])
    dense = np.concatenate([np.linspace(ring[k], ring[k + 1], 10) for k in range(4)])
    for q in dense:
        r_, c_ = rc(*q)
        if not inside(*q, 60) or water[r_, c_] or occ[r_, c_] != 0 or slope[r_, c_] > 16 or dist_stream[r_, c_] < 15:
            return False
    uid = new_unit(("c", len(units)), "conjunto", year, est, center)
    st = new_street(ring[0], heading, year, 0.2, "conjunto", uid)
    st["pts"] = list(dense); st["active"] = False
    for q in dense:
        r_, c_ = rc(*q)
        occ[max(0, r_ - 1):r_ + 2, max(0, c_ - 1):c_ + 2] = st["id"]
    place_houses_along(dense, "conjunto", uid, spacing=15, offset=13)
    return True


# ------------------------------------------------------------ hitos
def take_block(year, dmin, dmax, name):
    """Convierte una cuadra abierta (o abre una nueva) en un hito."""
    opts = []
    for k in blocks:
        if k in special:
            continue
        d = math.hypot(*k) * STEP
        if dmin <= d <= dmax:
            built = sum(1 for l in lots if l.get("blk") == k and l["built"] is not None)
            opts.append((built + rng.random(), k))
    if not opts:
        for nb, k in sorted(candidate_blocks(year), reverse=True):
            if dmin <= math.hypot(*k) * STEP <= dmax + 400:
                special[k] = name
                open_block(*k, year)
                return k
        return None
    _, k = min(opts)
    special[k] = name
    lots[:] = [l for l in lots if l.get("blk") != k]
    units.pop(("b",) + k, None)
    return k


def built_reach(pct=95):
    built = [np.linalg.norm(l["pos"] - PLAZA) for l in lots if l["built"] is not None]
    return float(np.percentile(built, pct)) if built else 100.0


def pick_site(dmin, dmax, score, clear_m, max_slope=10):
    """Mejor punto con un claro libre de clear_m metros, entre dmin y dmax de la plaza.
    Si no hay ninguno, relaja poco a poco la pendiente y el rango de distancias."""
    dp = np.hypot(yy - pr, xx - pc) * CELL
    for relax in range(5):
        sl_max = max_slope + 3 * relax
        lo, hi = dmin * (1 - .2 * relax), dmax + 500 * relax
        free = (occ == 0) & ~water & (dist_stream > 25) & (slope < sl_max)
        clear = nd.binary_erosion(free, iterations=max(1, int(clear_m / CELL)))
        ok = clear & (dp > lo) & (dp < hi) & (xx > 40) & (xx < W - 40) & (yy > 40) & (yy < H - 40)
        if ok.any():
            sc = np.where(ok, score + rng.random((H, W)) * 0.3, -np.inf)
            r_, c_ = np.unravel_index(np.argmax(sc), sc.shape)
            return np.array(xy(r_, c_))
    return None


def place_compound(center, name, year, size, n_pav, symbol="+"):
    """Recinto amurallado con pabellones y jardín, alineado con las curvas de nivel."""
    r_, c_ = rc(*center)
    h = math.atan2(-gy[r_, c_], gx[r_, c_]) + math.pi / 2
    t = np.array([math.cos(h), math.sin(h)]); n_ = np.array([-t[1], t[0]])
    a, b = size
    wall = np.array([center + t * sa * a + n_ * sb * b for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    pav = []
    cols = max(1, n_pav // 2)
    for k in range(n_pav):
        row, col = divmod(k, cols)
        cu = -a + (2 * a) * (col + .5) / cols
        cv = (-b * .45) if row == 0 else (b * .45)
        pw, ph = (2 * a) / cols * .62, b * .5
        pav.append(np.array([center + t * (cu + su * pw / 2) + n_ * (cv + sv * ph / 2)
                             for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]))
    halo = np.vstack([wall, wall + 15 * (wall - center) / np.linalg.norm(wall - center, axis=1)[:, None]])
    mark_occ(halo, -1)
    r0, c0 = rc(halo[:, 0].min(), halo[:, 1].max()); r1, c1 = rc(halo[:, 0].max(), halo[:, 1].min())
    reserved[r0:r1 + 1, c0:c1 + 1] = True
    compounds.append(dict(name=name, year=year, wall=wall, pav=pav))
    landmarks.append((name, center, year, symbol))
    return center


def outside_point(year, rmin, rmax, max_slope=9):
    built = [l["pos"] for l in lots if l["built"] is not None]
    reach = max([np.linalg.norm(p - PLAZA) for p in built] + [100])
    lo, hi = reach + rmin, reach + rmax
    dp = np.hypot(yy - pr, xx - pc) * CELL
    ok = (dp > lo) & (dp < hi) & (slope < max_slope) & (dist_water > 120) & (dist_stream > 50) & (occ == 0)
    ok &= (xx > 20) & (xx < W - 20) & (yy > 20) & (yy < H - 20)
    if not ok.any():
        return None
    sc = np.where(ok, dist_road + rng.random((H, W)) * 50, np.inf)
    r_, c_ = np.unravel_index(np.argmin(sc), sc.shape)
    return np.array(xy(r_, c_))


# ------------------------------------------------------------ población
def target_houses(year):
    pts = [(1600, 25), (1650, 60), (1700, 110), (1750, 170), (1800, 260), (1850, 380), (1900, 620),
           (1930, 950), (1950, 1500), (1965, 2400), (1980, 3700), (2000, 5200), (2025, 6600)]
    ys, hs = zip(*pts)
    return float(np.exp(np.interp(year, ys, np.log(hs))))


def persons_per_house(year):
    return np.interp(year, [1600, 1900, 1970, 2025], [7, 6.5, 5.5, 3.4])


# ============================================================ estratos
ESTRATO_SHARES = {  # proporción de hogares nuevos por estrato 1..6
    1600: [.30, .30, .18, .10, .07, .05],
    1900: [.28, .32, .20, .10, .06, .04],
    1960: [.40, .32, .16, .07, .03, .02],
    1990: [.30, .36, .20, .08, .04, .02],
    2025: [.16, .40, .27, .09, .05, .03],
}


def shares(year):
    ys = sorted(ESTRATO_SHARES)
    v = np.array([np.interp(year, ys, [ESTRATO_SHARES[y][k] for y in ys]) for k in range(6)])
    return v / v.sum()


def class_density():
    """Fracción de casas altas (5-6), medias (3-4) y bajas (1-2) alrededor de cada punto (~150 m)."""
    bins = (H // 5 + 1, W // 5 + 1)
    tot = np.zeros(bins); grp = [np.zeros(bins) for _ in range(3)]
    for l in lots:
        if l["built"] is None:
            continue
        r_, c_ = rc(*l["pos"])
        e = lot_est(l)
        g = 0 if e >= 5 else (1 if e >= 3 else 2)
        tot[r_ // 5, c_ // 5] += 1; grp[g][r_ // 5, c_ // 5] += 1
    sig = 150 / (5 * CELL)
    tot_s = nd.gaussian_filter(tot, sig) + 1e-3
    return tot_s, [nd.gaussian_filter(g, sig) / tot_s for g in grp]


def nuisance_at(pos):
    n = 0.0
    for name, p, y, _ in landmarks:
        # el estigma del manicomio pesaba como el del cementerio al escoger dónde vivir
        if any(w in name for w in ("Cementerio", "Terminal", "mercado", "Asilo", "Hospital Mental")):
            n += math.exp(-np.linalg.norm(pos - p) / 200)
    return n


def site_score(e, p, year, probes=None):
    """Qué tan deseable es el punto p para urbanizar un barrio de estrato e."""
    probes = probes if probes is not None else [p]
    r_, c_ = rc(*p)
    d = float(np.linalg.norm(p - PLAZA))
    vw = float(np.mean([at(view, *q) for q in probes]))
    sl = float(np.mean([at(slope, *q) for q in probes]))
    rk = float(dist_stream[r_, c_] < 30 or (dist_lake[r_, c_] < 80 and dem[r_, c_] - LAKE_LEVEL < 4))
    rd = float(dist_road[r_, c_] < 60)
    nu = nuisance_at(p)
    tot, (fhi, fmid, flo) = DENS
    hi, mid, lo = fhi[r_ // 5, c_ // 5], fmid[r_ // 5, c_ // 5], flo[r_ // 5, c_ // 5]
    f = float(np.clip((year - 1880) / 60, 0, 1))          # transición de ciudad colonial a moderna
    if e >= 5:
        colonial = -d / 120
        modern = (4.0 * vw - 3 * rk - 0.25 * max(0.0, sl - 12) + 0.8 * rd - 2.5 * nu
                  - 2.0 * (d < 450) - d / 3000)
        return (1 - f) * colonial + f * modern + 4 * hi - 5 * lo
    if e >= 3:
        colonial = -d / 300
        modern = -d / 900 + 1.2 * vw - 1.5 * rk - 0.1 * sl + 0.6 * rd - nu
        return (1 - f) * colonial + f * modern + 2.5 * mid - 2.0 * lo - 0.5 * hi
    # estratos 1-2: en la Colonia, la orilla del pueblo; después, el suelo barato que queda
    colonial = -abs(d - 350) / 250
    late = 1.0 if year >= 1950 else 0.0
    modern = -d / 1500 - 1.0 * vw - 0.6 * rd * (1 - late) + late * (0.5 * rk + 0.05 * sl) + 0.8 * nu
    return (1 - f) * colonial + f * modern + 2.5 * lo - 3.0 * hi


def softmax_pick(scores, beta):
    s = np.array(scores, float)
    w = np.exp(beta * (s - s.max()))
    return int(rng.choice(len(s), p=w / w.sum()))


def supply(e, year):
    """Urbaniza una unidad nueva pensada para hogares de estrato e. Devuelve True si creó solares."""
    n0 = len(lots)
    # 1) conjuntos cerrados para estratos altos desde los 80
    if e >= 4 and year >= 1985 and rng.random() < (0.6 if e >= 5 else 0.25):
        seed = conjunto_seed(year)
        if seed and make_conjunto(seed[0], seed[1], year, e):
            return True
    # 2) barrios de ladera / arrabales para estratos bajos
    ladera_share = np.interp(year, [1700, 1900, 1950, 1970, 2025], [0.15, 0.2, 0.35, 0.65, 0.6])
    organic_ok = year >= 1700 and e <= 2 and rng.random() < ladera_share
    if organic_ok:
        mine = [s_ for s_ in streets if s_["active"] and s_["unit"] in units and unit_est(s_["unit"]) == e
                and s_["kind"] in ("ladera", "orgánica")]
        if mine and rng.random() < 0.6:
            for st in mine[:4]:
                for _ in range(4):
                    grow_street(st, year)
            if len(lots) > n0:
                return True
        cands = frontier_candidates(year)
        if cands:
            k = softmax_pick([site_score(e, p, year) for p, _ in cands], 2.0)
            p, h = cands[k]
            kind = "ladera" if year >= 1960 else "orgánica"
            uid = new_unit(("s", len(units)), "calle", year, e, p)
            st = new_street(p, h, year, street_grade_limit(year), kind, uid)
            for _ in range(8):
                grow_street(st, year)
            if len(lots) > n0:
                return True
    # 3) una cuadra del damero en el sitio que más le conviene a ese estrato
    cands = candidate_blocks(year)
    if cands:
        sc = []
        for nb, k in cands:
            c = gpt(*k)
            probes = [c] + [gpt(*k, a * 40, b * 40) for a in (-1, 1) for b in (-1, 1)]
            sc.append(site_score(e, c, year, probes) + 0.35 * nb)
        _, k = cands[softmax_pick(sc, 2.5)]
        open_block(*k, year, e)
        # urbanización: se lotean varias cuadras contiguas a la vez para el mismo estrato
        size = int(rng.integers(*({6: (2, 4), 5: (2, 5), 4: (3, 6), 3: (3, 7), 2: (4, 8), 1: (3, 7)}[e])))
        if year < 1850:
            size = 1
        group = [k]
        for _ in range(size - 1):
            nbrs = [(k2[0] + a, k2[1] + b) for k2 in group for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))]
            nbrs = [k2 for k2 in set(nbrs) if k2 not in blocks and block_ok(*k2, grid_slope_limit(year), year)]
            if not nbrs:
                break
            k2 = max(nbrs, key=lambda q: site_score(e, gpt(*q), year) + rng.normal(0, .3))
            open_block(*k2, year, e)
            group.append(k2)
        return True
    # 4) si el damero ya no cabe, cualquier estrato termina en calles que siguen el terreno
    cands = frontier_candidates(year)
    if cands:
        k = softmax_pick([site_score(e, p, year) for p, _ in cands], 2.0)
        p, h = cands[k]
        uid = new_unit(("s", len(units)), "calle", year, e, p)
        st = new_street(p, h, year, street_grade_limit(year), "ladera" if e <= 2 else "orgánica", uid)
        for _ in range(8):
            grow_street(st, year)
    return len(lots) > n0


def build(year, n):
    """Llegan n hogares; cada uno se instala en un solar libre de una unidad de su estrato."""
    counts = rng.multinomial(n, shares(year))
    L = np.interp(year, [1600, 1900, 2025], [250, 600, 1500])
    for e in range(6, 0, -1):
        m = counts[e - 1]
        tries = 0
        while m > 0 and tries < 60:
            tries += 1
            free = [k for k, l in enumerate(lots) if l["built"] is None and unit_est(l["unit"]) == e]
            if len(free) < m:
                if supply(e, year):
                    continue
                # sin suelo para su estrato: se acomodan en el estrato vecino
                free = [k for k, l in enumerate(lots) if l["built"] is None and abs(unit_est(l["unit"]) - e) <= 1]
                if not free:
                    break
            d = np.array([lots[k]["d"] for k in free])
            rd = np.array([lots[k]["road"] for k in free], float)
            w = np.exp(-d / L) * (1 + 0.8 * rd) + 1e-12
            take = rng.choice(len(free), size=min(m, len(free)), replace=False, p=w / w.sum())
            for t_ in take:
                lots[free[t_]]["built"] = year
            m -= len(take)
        if m > 0:   # último recurso: el solar libre que haya, aunque sea de otro estrato
            free = [k for k, l in enumerate(lots) if l["built"] is None]
            if free:
                d = np.array([lots[k]["d"] for k in free])
                w = np.exp(-d / L) + 1e-12
                for t_ in rng.choice(len(free), size=min(m, len(free)), replace=False, p=w / w.sum()):
                    lots[free[t_]]["built"] = year


def social_dynamics(year):
    """Cambios de estrato de unidades completas, como hace la estratificación colombiana por manzana."""
    tot, (fhi, fmid, flo) = DENS
    for uid, u in units.items():
        e = unit_est(uid)
        age = year - u["start"]
        d = float(np.linalg.norm(u["pos"] - PLAZA))
        new = None
        if 1900 <= year <= 1980 and e >= 5 and d < 450 and u["kind"] == "cuadra" and rng.random() < 0.07:
            new = 3      # la élite se va: la casona se subdivide en inquilinato o se vuelve comercio
        elif e == 1 and u["kind"] == "calle" and age >= 25 and rng.random() < 0.08:
            new = 2      # legalización del barrio: servicios públicos y escrituras
        elif e == 1 and age >= 35 and rng.random() < 0.04:
            new = 2      # mejoras progresivas de la vivienda
        elif year >= 1995 and d < 300 and e == 3 and u["kind"] == "cuadra" and rng.random() < 0.05:
            new = 4      # recuperación del centro histórico
        if new is not None:
            u["hist"].append((year, new))


# ================================================================ dibujo
paramo = LinearSegmentedColormap.from_list("paramo", ["#8fa36b", "#a9b47a", "#c2bf8a", "#cbbf99", "#b9ad97", "#d8d2c8"])
BASE = LightSource(azdeg=315, altdeg=40).shade(dem, cmap=paramo, vert_exag=1.6, blend_mode="soft",
                                               vmin=dem.min(), vmax=dem.max())
X = np.linspace(EXT[0], EXT[1], W)
Y = np.linspace(EXT[3], EXT[2], H)
fr = (slope < 25) & ~water & (rng.random((H, W)) < 0.010)
FRAILE = np.column_stack(xy(*np.nonzero(fr)))
ERA_COLORS = [(1820, "#8e3b2a", "Colonial (1600–1820)"), (1930, "#c0643f", "Republicana (1820–1930)"),
              (1975, "#d79c6b", "Siglo XX (1930–1975)"), (2100, "#b8a089", "Reciente (1975–2025)")]
WATER_C = "#7fb2c9"
# rampa ordinal de un solo tono (morado), validada contra el fondo #f4efe4: estrato 1 claro -> 6 oscuro
ESTRATO_COLORS = ["#bf98da", "#a77acd", "#8d5cbd", "#7343a7", "#5a2d8d", "#3f1a6c"]


def era_color(y):
    for lim, col, _ in ERA_COLORS:
        if y < lim:
            return col


def render(ax, year, zoom=None, detail=True, color_by="estrato"):
    ax.imshow(BASE, extent=EXT, origin="upper", zorder=0)
    ax.contour(X, Y, dem, levels=np.arange(3000, 4400, 20), colors="#6b5a44", linewidths=.25, alpha=.4, zorder=1)
    cl = ax.contour(X, Y, dem, levels=np.arange(3000, 4400, 100), colors="#6b5a44", linewidths=.6, alpha=.65, zorder=1)
    if detail:
        ax.clabel(cl, fmt="%d m", fontsize=6, colors="#6b5a44")
    keep = np.array([np.linalg.norm(p - PLAZA) > 300 for p in FRAILE]) if len(FRAILE) else []
    if len(FRAILE):
        ax.scatter(FRAILE[keep, 0], FRAILE[keep, 1], s=2.2, c="#4e6b3a", marker="*", lw=0, alpha=.6, zorder=2)
    wv = water & ~(drained & ~lake) if year >= 1900 else water
    ax.imshow(np.ma.masked_where(~wv, np.ones_like(dem)), extent=EXT, origin="upper",
              cmap=ListedColormap([WATER_C]), zorder=3)
    ax.contour(X, Y, wv.astype(float), levels=[.5], colors="#4a87a3", linewidths=.8, zorder=3)
    sy, sx = np.nonzero(streams & ~drained)
    ax.scatter(*xy(sy, sx), s=.5, c="#4a87a3", lw=0, zorder=3)
    # caminos: de herradura antes de 1958, carretera después
    for name, road in ROADS.items():
        if not len(road):
            continue
        if year < 1958:
            ax.plot(road[:, 0], road[:, 1], color="#7a5a35", lw=1.3, ls=(0, (4, 2)), zorder=5)
        else:
            ax.plot(road[:, 0], road[:, 1], color="#8a6d3b", lw=4, zorder=5)
            ax.plot(road[:, 0], road[:, 1], color="#f2c46d", lw=2.4, zorder=5)
    # cuadras abiertas (calles alrededor)
    ax.add_collection(PolyCollection([block_quad(i, j, STEP / 2) for (i, j), y in blocks.items() if y <= year],
                                     fc="#f6f1e6", ec="none", zorder=4))
    quads, fcs = [], []
    for (i, j), y in blocks.items():
        if y > year:
            continue
        name = special.get((i, j))
        quads.append(block_quad(i, j, BLOCK / 2))
        fcs.append({"Plaza de la Luna": "#a9c98a", "Parque": "#b7d39a"}.get(name, "#e8dcc6" if not name else "#e9c98f"))
    ax.add_collection(PolyCollection(quads, facecolors=fcs, edgecolors="#b9a98d", linewidths=.4, zorder=6))
    segs = [np.array(s["pts"]) for s in streets if s["year"] <= year and len(s["pts"]) > 1]
    ax.add_collection(LineCollection(segs, colors="#9b8f7d", linewidths=2.4, zorder=4, capstyle="round"))
    ax.add_collection(LineCollection(segs, colors="#f6f1e6", linewidths=1.4, zorder=4, capstyle="round"))
    built = [l for l in lots if l["built"] is not None and l["built"] <= year]
    if color_by == "estrato":
        with_houses = {l["blk"] for l in built if "blk" in l}
        bq = [block_quad(*k_, BLOCK / 2) for k_ in with_houses if ("b",) + k_ in units]
        bc = [ESTRATO_COLORS[unit_est(("b",) + k_, year) - 1] for k_ in with_houses if ("b",) + k_ in units]
        ax.add_collection(PolyCollection(bq, facecolors=bc, edgecolors="#2a1640", linewidths=.3, alpha=.8, zorder=6.5))
        fcs_ = [ESTRATO_COLORS[lot_est(l, year) - 1] for l in built]
        ecs_ = "#2a1640"
    else:
        fcs_ = [era_color(l["built"]) for l in built]
        ecs_ = "#4d2a1e"
    ax.add_collection(PolyCollection([l["poly"] for l in built], facecolors=fcs_, edgecolors=ecs_,
                                     linewidths=.2, zorder=7))
    for cp in compounds:
        if cp["year"] <= year:
            ax.add_patch(Polygon(cp["wall"], fc="#cfe3b8", ec="#3b2f22", lw=1.4, zorder=7.5))
            ax.add_collection(PolyCollection(cp["pav"], facecolors="#f3ead6", edgecolors="#3b2f22",
                                             linewidths=.7, zorder=7.6))
    for name, p, y, sym in landmarks:
        if y <= year:
            ax.plot(*p, sym, ms=8 if detail else 5, mfc="#f7e7b4", mec="#3b2f22", mew=.8, zorder=10)
    if zoom:
        ax.set_xlim(PLAZA[0] - zoom, PLAZA[0] + zoom)
        ax.set_ylim(PLAZA[1] - zoom, PLAZA[1] + zoom)
    else:
        ax.set_xlim(EXT[0], EXT[1]); ax.set_ylim(EXT[2], EXT[3])
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#3b2f22"); s.set_linewidth(1.2)


def population(year):
    built = sum(1 for l in lots if l["built"] is not None and l["built"] <= year)
    return int(round(built * persons_per_house(year), -1)), built


# ============================================================ simulación
MILESTONES = {
    1600: "Fundación: plaza mayor, iglesia y cabildo",
    1650: "Convento de San Agustín",
    1690: "Ermita del Cóndor en el cerro",
    1780: "La iglesia se reconstruye como catedral",
    1830: "Cementerio de las Ánimas, fuera del pueblo",
    1885: "Muelle sobre la laguna",
    1890: "Asilo de Santa Dimpna, en una loma lejos del pueblo",
    1910: "Plaza de mercado El Frailejón",
    1935: "Sanatorio Las Brumas, para el reposo de las familias ricas",
    1945: "Hospital San Rafael",
    1950: "Colegio Departamental",
    1960: "Llega la carretera pavimentada",
    1965: "Primeros barrios de ladera",
    1970: "Hospital Mental Departamental",
    1985: "Terminal de transporte",
    1995: "Coliseo cubierto",
    2010: "Clínica de Salud Mental Altos de la Laguna",
}

YEARS = list(range(1600, 2026, 5))
frames = []
os.makedirs(os.path.join(tempfile.gettempdir(), "quilla_frames"), exist_ok=True)

for year in YEARS:
    # --- hitos
    if year == 1600:
        special[(0, 0)] = "Plaza de la Luna"
        open_block(0, 0, year)
        DENS = class_density()
        for k, e0 in (((1, 0), 6), ((-1, 0), 6), ((0, 1), 5), ((0, -1), 5), ((1, 1), 4), ((-1, -1), 4),
                      ((1, -1), 4), ((-1, 1), 3)):
            if block_ok(*k, 14, year):
                open_block(*k, year, e0)
        landmarks.append(("Plaza de la Luna", gpt(0, 0), year, "o"))
        landmarks.append(("Catedral de Ntra. Sra. de la Niebla", gpt(1, 0, -BLOCK / 2 + 14, 0), year, "P"))
        landmarks.append(("Alcaldía (antiguo cabildo)", gpt(0, 1, 0, -BLOCK / 2 + 12), year, "s"))
    if year == 1650:
        k = take_block(year, 150, 300, "Convento de San Agustín")
        if k: landmarks.append(("Convento de San Agustín", gpt(*k), year, "P"))
    if year == 1690:
        ring = (np.hypot(yy - pr, xx - pc) * CELL > 900) & (np.hypot(yy - pr, xx - pc) * CELL < 2400)
        r_, c_ = np.unravel_index(np.argmax(np.where(ring, dem, -1)), dem.shape)
        top = np.array(xy(r_, c_))
        path = least_cost(top, lambda r, c, h, w: np.hypot(*(np.array(xy(r * 3, c * 3)) - PLAZA)) < 250)
        if len(path):
            st = new_street(path[0], 0, year, 1, "sendero")
            st["pts"] = list(path); st["active"] = False
        landmarks.append(("Ermita del Cóndor", top, year, "^"))
    if year == 1830:
        p = outside_point(year, 250, 700)
        if p is not None:
            wall = np.array([p + a * 35 * U + b * 35 * V for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            mark_occ(wall, -1)
            r0, c0 = rc(wall[:, 0].min(), wall[:, 1].max()); r1, c1 = rc(wall[:, 0].max(), wall[:, 1].min())
            reserved[r0:r1 + 1, c0:c1 + 1] = True
            landmarks.append(("Cementerio de las Ánimas", p, year, "s"))
    if year == 1885:
        lr, lc = np.nonzero(lake)
        k = np.argmin(np.hypot(lr - pr, lc - pc))
        landmarks.append(("Muelle viejo", np.array(xy(lr[k], lc[k])), year, "o"))
    if year == 1910:
        k = take_block(year, 200, 450, "Plaza de mercado El Frailejón")
        if k: landmarks.append(("Plaza de mercado El Frailejón", gpt(*k), year, "D"))
    if year == 1945:
        k = take_block(year, 350, 800, "Hospital San Rafael")
        if k: landmarks.append(("Hospital San Rafael", gpt(*k), year, "X"))
    if year == 1950:
        k = take_block(year, 300, 800, "Colegio Departamental")
        if k: landmarks.append(("Colegio Departamental", gpt(*k), year, "h"))
    if year == 1985:
        road = ROADS["Usme · Bogotá ↑"]
        built = [l["pos"] for l in lots if l["built"] is not None]
        reach = np.percentile([np.linalg.norm(p - PLAZA) for p in built], 90)
        k = np.argmin([abs(np.linalg.norm(p - PLAZA) - reach) for p in road])
        landmarks.append(("Terminal de transporte", road[k] + 30 * V, year, "D"))
    if year == 1995:
        k = take_block(year, 500, 1200, "Coliseo cubierto")
        if k: landmarks.append(("Coliseo cubierto", gpt(*k), year, "H"))
    # --- hospitales psiquiátricos, cada uno con la lógica de ubicación de su época
    if year == 1890:     # asilo religioso: aislado, en alto, con camino al pueblo
        reach = built_reach()
        p = pick_site(reach + 350, reach + 1100, (dem - dem.mean()) / 40 - dist_road / 800, 70, 12)
        if p is not None:
            place_compound(p, "Asilo de Santa Dimpna", year, (60, 40), 4)
    if year == 1935:     # sanatorio privado: páramo abierto con vista a la laguna, lejos de todo
        p = pick_site(1300, 2700, 3 * view - dist_road / 900, 80, 10)
        if p is not None:
            place_compound(p, "Sanatorio Las Brumas", year, (55, 35), 3)
    if year == 1970:     # hospital mental público: grande, en el borde de la ciudad, junto a la carretera
        reach = built_reach(90)
        p = pick_site(reach + 50, reach + 700, -dist_road / 120, 95, 9)
        if p is not None:
            place_compound(p, "Hospital Mental Departamental", year, (85, 50), 6)
    if year == 2010:     # clínica privada: cerca del sector de estratos altos
        hi_r = nd.zoom(DENS[1][0], (H / DENS[1][0].shape[0], W / DENS[1][0].shape[1]), order=1)[:H, :W]
        p = pick_site(300, 2600, 3 * hi_r + view - dist_road / 500, 45, 12)
        if p is not None:
            place_compound(p, "Clínica de Salud Mental Altos de la Laguna", year, (40, 25), 2)
    if year % 25 == 0 and year >= 1900:
        take_block(year, 300, 1300, "Parque")
    if year in MILESTONES:
        events.append((year, MILESTONES[year]))

    # --- construcción de casas
    DENS = class_density()
    demand = int(round(target_houses(year))) - sum(1 for l in lots if l["built"] is not None)
    if demand > 0:
        build(year, demand)
    social_dynamics(year)
    pop, houses = population(year)
    print(f"{year}: {houses:5d} casas · ~{pop:6d} hab · {len(blocks)} cuadras · {len(units)} unidades")

    if year % 10 == 0 or year == 2025:
        fig, ax = plt.subplots(figsize=(7, 7.6), dpi=90, facecolor="#f4efe4")
        render(ax, year, zoom=2300, detail=False)
        last = [t for y, t in events if y <= year][-1]
        ax.set_title(f"QUILLACOCHA · {year}", fontsize=17, fontfamily="serif", weight="bold", color="#3b2f22")
        ax.text(.5, -.04, f"~{pop:,} habitantes · {houses:,} casas".replace(",", "."), transform=ax.transAxes,
                ha="center", fontsize=11, color="#3b2f22")
        ax.text(.5, -.085, last, transform=ax.transAxes, ha="center", fontsize=9.5, style="italic", color="#5c4a35")
        for k_, col_ in enumerate(ESTRATO_COLORS):
            ax.text(.03 + k_ * .055, .965, str(k_ + 1), transform=ax.transAxes, fontsize=8, weight="bold",
                    color="white", ha="center", va="center", zorder=15,
                    bbox=dict(boxstyle="square,pad=.35", fc=col_, ec="white", lw=.6))
        ax.text(.03, .915, "estrato", transform=ax.transAxes, fontsize=7.5, color="#3b2f22", zorder=15,
                bbox=dict(fc="#fbf8f1", ec="none", alpha=.8, pad=1))
        fpath = os.path.join(tempfile.gettempdir(), "quilla_frames", f"{year}.png")
        fig.savefig(fpath, facecolor=fig.get_facecolor(), bbox_inches="tight")
        plt.close(fig)
        frames.append(fpath)

# ============================================================== salidas
imgs = [Image.open(f).convert("RGB") for f in frames]
size = imgs[0].size
imgs = [im.resize(size) for im in imgs]
durations = [250] * len(imgs)
durations[0] = 1200; durations[-1] = 3500
imgs[0].save(os.path.join(HERE, "quillacocha_evolucion.gif"), save_all=True, append_images=imgs[1:],
             duration=durations, loop=0, optimize=True)

panel_years = [1600, 1700, 1820, 1910, 1970, 2025]
fig, axes = plt.subplots(2, 3, figsize=(16, 11.5), facecolor="#f4efe4")
for ax, y in zip(axes.ravel(), panel_years):
    render(ax, y, zoom=2100, detail=False)
    pop, houses = population(y)
    ax.set_title(f"{y} · ~{pop:,} hab.".replace(",", "."), fontsize=13, fontfamily="serif", weight="bold", color="#3b2f22")
    last = [t for yy_, t in events if yy_ <= y][-1]
    ax.text(.5, -.05, last, transform=ax.transAxes, ha="center", fontsize=9, style="italic", color="#5c4a35")
fig.suptitle("QUILLACOCHA — cuatro siglos de crecimiento, por estrato (1 claro → 6 oscuro)", fontsize=20,
             fontfamily="serif", weight="bold", color="#3b2f22")
fig.savefig(os.path.join(HERE, "quillacocha_evolucion.png"), dpi=110, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close(fig)

# ----------------------------------------------------------- barrios de 2025
def name_barrios():
    built = [l for l in lots if l["built"] is not None and l["d"] > 380]
    # se agrupa por posición y por estrato (1 punto de estrato ~ 300 m) para que los sectores
    # pequeños de clase alta no queden diluidos entre barrios populares vecinos
    pos = np.array([l["pos"] for l in built])
    feat = np.column_stack([pos, 300 * np.array([lot_est(l) for l in built], float)])
    kk = 10
    cent = feat[rng.choice(len(feat), kk, replace=False)]
    for _ in range(40):
        lab_ = np.argmin(((feat[:, None, :] - cent[None]) ** 2).sum(-1), axis=1)
        cent = np.array([feat[lab_ == i].mean(0) if np.any(lab_ == i) else cent[i] for i in range(kk)])
    cent = cent[:, :2]
    pools = {
        "alto_nuevo": ["Altos de la Laguna", "Conjunto El Refugio", "Mirador de Quillacocha", "Reservas del Páramo"],
        "alto_viejo": ["La Rivera", "Quinta Las Garzas", "El Prado"],
        "medio": ["Villa del Páramo", "San Isidro", "Los Cerezos", "El Frailejonal", "Santa Inés", "Los Alisos"],
        "bajo_viejo": ["La Chorrera", "San Antonio", "El Tejar", "Las Ánimas"],
        "invasion": ["Siete de Agosto", "Nueva Esperanza", "El Paraíso", "Villa Luz", "Bella Vista", "Los Tunjos"],
        "obrero": ["Barrio Obrero", "Primero de Mayo", "La Concordia", "El Carmen", "Policarpa"],
    }
    used = {k: 0 for k in pools}
    barrios = []
    for i in range(kk):
        members = [built[j] for j in np.nonzero(lab_ == i)[0]]
        if len(members) < 25:
            continue
        ests = np.array([lot_est(l) for l in members])
        year_med = int(np.median([l["built"] for l in members]))
        informal = np.mean([l["kind"] == "ladera" for l in members])
        gated = np.mean([l["kind"] == "conjunto" for l in members])
        e_mean = float(ests.mean())
        if e_mean >= 4.3:
            cat = "alto_nuevo" if (gated > .3 or year_med >= 1975) else "alto_viejo"
        elif e_mean >= 2.7:
            cat = "medio"
        elif informal > .3:
            cat = "invasion"
        else:
            cat = "obrero" if year_med >= 1930 else "bajo_viejo"
        name = pools[cat][used[cat] % len(pools[cat])]
        used[cat] += 1
        barrios.append(dict(nombre=name, estrato_predominante=int(np.bincount(ests).argmax()),
                            estrato_promedio=round(e_mean, 1), tipo=cat, casas=len(members),
                            fundado_hacia=int(min(l["built"] for l in members)), mediana_construccion=year_med,
                            vista_laguna=round(float(np.mean([at(view, *l["pos"]) for l in members])), 2),
                            # etiqueta sobre la casa del barrio más cercana al centroide (nunca en el vacío)
                            centro=[float(c) for c in min((l["pos"] for l in members),
                                                          key=lambda q: np.linalg.norm(q - cent[i]))]))
    center = [l for l in lots if l["built"] is not None and l["d"] <= 380]
    ce = np.array([lot_est(l) for l in center])
    barrios.insert(0, dict(nombre="Centro Histórico", estrato_predominante=int(np.bincount(ce).argmax()),
                           estrato_promedio=round(float(ce.mean()), 1), tipo="centro", casas=len(center),
                           fundado_hacia=1600, mediana_construccion=int(np.median([l["built"] for l in center])),
                           vista_laguna=round(float(np.mean([at(view, *l["pos"]) for l in center])), 2),
                           centro=[float(PLAZA[0]), float(PLAZA[1] - 260)]))
    return barrios


BARRIOS = name_barrios()
TIPO_TXT = {"centro": "centro fundacional", "obrero": "barrio obrero planificado", "alto_nuevo": "conjunto/residencial reciente de clase alta",
            "alto_viejo": "barrio tradicional de clase alta", "medio": "barrio de clase media",
            "bajo_viejo": "barrio popular antiguo", "invasion": "barrio popular de origen informal"}
with open(os.path.join(HERE, "barrios_2025.json"), "w", encoding="utf-8") as fh:
    json.dump([{k: v for k, v in b.items() if k != "centro"} | {"descripcion": TIPO_TXT[b["tipo"]]} for b in BARRIOS],
              fh, ensure_ascii=False, indent=2)


def final_map(color_by, out_name):
    fig, ax = plt.subplots(figsize=(13, 13), facecolor="#f4efe4")
    render(ax, 2025, detail=True, color_by=color_by)
    named = [(n_, p) for n_, p, y, s_ in landmarks]
    corner = {cp["name"]: cp["wall"][2] + (cp["wall"][2] - cp["wall"][0]) * .12 for cp in compounds}
    for k, (name, p) in enumerate(named, 1):
        ax.text(*corner.get(name, p), str(k), fontsize=7.5, weight="bold", color="white", ha="center", va="center", zorder=14,
                bbox=dict(boxstyle="circle,pad=.25", fc="#7a2e1f", ec="white", lw=.8))
    lr_, lc_ = np.nonzero(lake)
    road_lbl = [tuple(road[-10]) for road in ROADS.values() if len(road) > 15]
    placed = [xy(lr_.mean(), lc_.mean())] + [tuple(p) for n_, p in named] + road_lbl
    for b in BARRIOS:
        txt = b["nombre"].upper() + (f"\nestrato {b['estrato_predominante']}" if color_by == "estrato" else "")
        x_, y_ = b["centro"]
        for k_ in range(6):   # desplaza la etiqueta (como mucho ~570 m) si choca con otra ya puesta
            if all(abs(x_ - px) > 760 or abs(y_ - py) > 230 for px, py in placed[:1] + placed[len(named) + 1:]) and \
                    all(abs(x_ - px) > 420 or abs(y_ - py) > 150 for px, py in placed[1:len(named) + 1]):
                break
            y_ = b["centro"][1] + (k_ // 2 + 1) * 190 * (1 if k_ % 2 == 0 else -1)
        placed.append((x_, y_))
        ax.text(x_, y_, txt, fontsize=8, color="#2b2118", ha="center", va="center", style="italic",
                weight="bold", fontfamily="serif", zorder=13, linespacing=1.1,
                bbox=dict(fc="#fbf8f1", ec="none", alpha=.78, pad=1.2))
    lr_, lc_ = np.nonzero(lake)
    ax.text(*xy(lr_.mean(), lc_.mean()), "Laguna de\nQuillacocha", fontsize=10, style="italic", color="#2d5f78",
            ha="center", va="center", weight="bold", zorder=13)
    for name, road in ROADS.items():
        if len(road) > 15:
            ax.text(*road[-10], "Vía a " + name if "←" not in name else "← Vía a Pasca", fontsize=7.5, zorder=13,
                    ha="center", bbox=dict(fc="#fbf8f1", ec="none", alpha=.85, pad=1.5))
    if color_by == "estrato":
        legend = [(c, f"Estrato {k + 1}") for k, c in enumerate(ESTRATO_COLORS)]
        title_leg = "ESTRATO"
    else:
        legend = [(c, t) for _, c, t in ERA_COLORS]
        title_leg = "ÉPOCA DE CONSTRUCCIÓN"
    ax.text(EXT[0] + 250, EXT[3] - 170, title_leg, fontsize=9, weight="bold", fontfamily="serif", zorder=13,
            bbox=dict(fc="#fbf8f1", ec="none", alpha=.8, pad=1))
    for k, (col, txt) in enumerate(legend):
        yk = EXT[3] - 360 - k * 165
        ax.add_patch(Polygon([(EXT[0] + 250, yk - 50), (EXT[0] + 370, yk - 50), (EXT[0] + 370, yk + 50),
                              (EXT[0] + 250, yk + 50)], fc=col, ec="#3b2f22", lw=.5, zorder=13))
        ax.text(EXT[0] + 420, yk, txt, va="center", fontsize=8.5, zorder=13, bbox=dict(fc="#fbf8f1", ec="none", alpha=.8, pad=1))
    key_y = EXT[2] + 300 + len(named) * 150
    ax.add_patch(Polygon([(EXT[1] - 1800, EXT[2] + 200), (EXT[1] - 60, EXT[2] + 200), (EXT[1] - 60, key_y + 300),
                          (EXT[1] - 1800, key_y + 300)], fc="#fbf8f1", ec="#3b2f22", lw=.6, alpha=.92, zorder=13))
    ax.text(EXT[1] - 1730, key_y + 140, "LUGARES", fontsize=9, weight="bold", fontfamily="serif", color="#3b2f22", zorder=14)
    for k, (name, p) in enumerate(named, 1):
        ax.text(EXT[1] - 1730, key_y - (k - 1) * 150, f"{k:>2}  {name}", fontsize=7.8, va="center", color="#3b2f22", zorder=14)
    x0b, y0b = EXT[0] + 300, EXT[2] + 300
    ax.plot([x0b, x0b + 1000], [y0b, y0b], color="k", lw=3, zorder=13)
    ax.plot([x0b, x0b + 500], [y0b, y0b], color="w", lw=1.5, zorder=13)
    ax.text(x0b + 500, y0b + 120, "1 km", ha="center", fontsize=9, zorder=13)
    ax.add_patch(FancyArrow(EXT[1] - 350, EXT[3] - 650, 0, 300, width=40, head_width=140, head_length=140,
                            color="#3b2f22", zorder=13))
    ax.text(EXT[1] - 350, EXT[3] - 230, "N", ha="center", fontsize=13, weight="bold", zorder=13)
    pop, houses = population(2025)
    plon, plat = to_lonlat(*PLAZA)
    sub = "por estrato socioeconómico" if color_by == "estrato" else "por época de construcción"
    ax.set_title(f"QUILLACOCHA · 2025", fontsize=28, fontfamily="serif", weight="bold", color="#3b2f22", pad=34)
    ax.text(.5, 1.012, f"{sub.capitalize()} · Páramo de Sumapaz · Plaza de la Luna {plat:.4f}° N, {abs(plon):.4f}° O · "
            f"{int(at(dem, *PLAZA))} m s. n. m. · ~{pop:,} habitantes".replace(",", "."),
            transform=ax.transAxes, ha="center", fontsize=9.5, color="#5c4a35", style="italic")
    ax.text(.5, .005, "Relieve real (SRTM / AWS Terrain Tiles). Ciudad, estratos y nombres: simulación ficticia "
            f"desde su fundación en 1600. Semilla {SEED}", transform=ax.transAxes, ha="center", va="bottom",
            fontsize=7, color="#5c4a35", zorder=13, bbox=dict(fc="#fbf8f1", ec="none", alpha=.85, pad=2))
    fig.savefig(os.path.join(HERE, out_name), dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


final_map("estrato", "quillacocha_2025.png")
final_map("epoca", "quillacocha_2025_epocas.png")
# recintos y vías, para los planos de detalle (plano_asilo.py)
with open(os.path.join(HERE, "recintos_2025.json"), "w", encoding="utf-8") as f:
    json.dump({"semilla": SEED, "plaza": [float(v) for v in PLAZA],
               "recintos": [{"nombre": cp["name"], "fundado": cp["year"],
                             "muro": [[float(a), float(b)] for a, b in cp["wall"]]} for cp in compounds],
               "vias": {k: [[float(a), float(b)] for a, b in v] for k, v in ROADS.items()}},
              f, ensure_ascii=False, indent=1)
counts = np.bincount([lot_est(l) for l in lots if l["built"] is not None], minlength=7)[1:]
print("Casas por estrato 2025:", {f"E{k + 1}": int(c) for k, c in enumerate(counts)})
for b in BARRIOS:
    print(f"  {b['nombre']:<24} E{b['estrato_predominante']} (prom {b['estrato_promedio']}) · {b['casas']} casas · desde {b['fundado_hacia']} · {b['tipo']}")
print("Listo.")
