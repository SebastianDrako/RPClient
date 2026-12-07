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

Salidas (en la carpeta del script):
  quillacocha_evolucion.png  — seis momentos de la historia
  quillacocha_evolucion.gif  — animación década a década
  quillacocha_2025.png       — mapa final con leyenda

Uso: python simular_ciudad.py [semilla]
Requiere: numpy, scipy, matplotlib, pillow.
"""
import heapq
import io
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
blocks = {}                          # (i, j) -> año en que se abrió la cuadra
special = {}                         # (i, j) -> nombre del hito que ocupa la cuadra
lots = []                            # dict(pos, poly, built, kind, d, slope, road)
streets = []                         # dict(pts, active, year, gmax)
landmarks = []                       # (nombre, (x, y), año, símbolo)
events = []                          # (año, texto)
lot_grid = {}                        # índice espacial grueso para no solapar casas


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


def add_lot(p, poly, kind):
    key = (int(p[0] // 20), int(p[1] // 20))
    lot_grid.setdefault(key, []).append(p)
    lots.append(dict(pos=p, poly=poly, built=None, kind=kind,
                     d=float(np.hypot(*(p - PLAZA))), slope=float(at(slope, *p)),
                     road=float(at(dist_road, *p)) < 40))


def open_block(i, j, year):
    blocks[(i, j)] = year
    q = block_quad(i, j, STEP / 2)
    mark_occ(q, -1)
    r0, c0 = rc(q[:, 0].min(), q[:, 1].max()); r1, c1 = rc(q[:, 0].max(), q[:, 1].min())
    sub = (small_ponds | streams)[r0:r1 + 1, c0:c1 + 1]
    drained[r0:r1 + 1, c0:c1 + 1] |= sub
    if (i, j) in special:
        return
    per_side = 4 if year < 1850 else (5 if year < 1950 else 7)  # solares coloniales grandes, luego se parten
    hb = BLOCK / 2
    depth = 22 if year < 1850 else 17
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
            lots.append(dict(pos=p, poly=poly, built=None, kind="damero",
                             d=float(np.hypot(*(p - PLAZA))), slope=float(at(slope, *p)),
                             road=float(at(dist_road, *p)) < 40))


def block_ok(i, j, max_slope, year):
    c = gpt(i, j)
    if not inside(*c, 120):
        return False
    probes = [c] + [gpt(i, j, a * 40, b * 40) for a in (-1, 1) for b in (-1, 1)]
    for p in probes:
        r_, c_ = rc(*p)
        if occ[r_, c_] > 0 or dist_bigwater[r_, c_] < 35:
            return False
        if year < 1900 and (dist_water[r_, c_] < 30 or dist_stream[r_, c_] < 12):
            return False
    ms = np.mean([at(slope, *p) for p in probes])
    rise = max(at(dem, *p) for p in probes) - min(at(dem, *p) for p in probes)
    return ms < max_slope and rise < 0.2 * BLOCK


def place_houses_along(pts, kind):
    seg = np.hypot(*np.diff(pts, axis=0).T)
    cum = np.concatenate([[0], np.cumsum(seg)])
    for s in np.arange(6, cum[-1] - 4, 11.5):
        k = min(max(np.searchsorted(cum, s) - 1, 0), len(pts) - 2)
        p, q = pts[k], pts[k + 1]
        t = (q - p) / (np.linalg.norm(q - p) + 1e-9)
        nrm = np.array([-t[1], t[0]])
        base = p + t * (s - cum[k])
        for side in (-1, 1):
            ctr = base + nrm * side * 11
            if not inside(*ctr, 30):
                continue
            r_, c_ = rc(*ctr)
            if water[r_, c_] or slope[r_, c_] > 32 or occ[r_, c_] == -1 or dist_stream[r_, c_] < 8:
                continue
            if not lot_free(ctr):
                continue
            w_, h_ = rng.uniform(7.5, 10), rng.uniform(8, 11)
            poly = np.array([ctr + t * a * w_ / 2 + nrm * b * h_ / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            add_lot(ctr, poly, kind)


def new_street(start, heading, year, gmax, kind):
    sid = len(streets) + 1
    streets.append(dict(pts=[np.array(start, float)], heading=heading, active=True, year=year,
                        gmax=gmax, kind=kind, id=sid, length=0.0,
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
    place_houses_along(np.array([p, q]), st["kind"])
    if rng.random() < 0.10:  # ramal
        side = rng.choice([-1, 1])
        new_street(q, best_h + side * math.pi / 2, year, st["gmax"], st["kind"])
    return len(lots) - before


def frontier_seed(year):
    """Punto de arranque para una calle nueva: borde del damero o del camino, en tierra libre."""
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
        if len(st["pts"]) > 3:
            k = rng.integers(1, len(st["pts"]) - 1)
            t = st["pts"][k] - st["pts"][k - 1]
            h = math.atan2(t[1], t[0]) + rng.choice([-1, 1]) * math.pi / 2
            cands.append((st["pts"][k], h))
    if not cands:
        return None
    L = 600 + (year - 1900) * 9
    w = np.array([math.exp(-np.linalg.norm(p - PLAZA) / L) for p, _ in cands])
    k = rng.choice(len(cands), p=w / w.sum())
    return cands[k]


def target_houses(year):
    pts = [(1600, 25), (1650, 60), (1700, 110), (1750, 170), (1800, 260), (1850, 380), (1900, 620),
           (1930, 950), (1950, 1500), (1965, 2400), (1980, 3700), (2000, 5200), (2025, 6600)]
    ys, hs = zip(*pts)
    return float(np.exp(np.interp(year, ys, np.log(hs))))


def persons_per_house(year):
    return np.interp(year, [1600, 1900, 1970, 2025], [7, 6.5, 5.5, 3.4])


def grid_slope_limit(year):
    return 9 if year < 1850 else (11 if year < 1950 else 12)


def street_grade_limit(year):
    return 0.10 if year < 1950 else (0.18 if year < 1975 else 0.24)


def lot_weights(year, idx):
    L = np.interp(year, [1600, 1900, 1950, 2025], [250, 600, 900, 1700])
    smax = np.interp(year, [1600, 1950, 1975, 2025], [12, 16, 24, 30])
    d = np.array([lots[k]["d"] for k in idx])
    s = np.array([lots[k]["slope"] for k in idx])
    road = np.array([lots[k]["road"] for k in idx])
    w = np.exp(-d / L) * np.exp(-s / (smax / 2)) * (1 + 1.5 * road)
    w[s > smax] *= 0.02
    return w + 1e-12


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
            p = gpt(*k)
            # compacidad: se prefiere rellenar huecos rodeados de cuadras antes que estirar el damero
            nb = sum((k[0] + a, k[1] + b) in blocks for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b)
            L = np.interp(year, [1600, 1900, 2025], [300, 500, 900])
            v = math.exp(-np.linalg.norm(p - PLAZA) / L) * (1 + 0.8 * nb) * (1.3 if at(dist_road, *p) < 60 else 1)
            out.append((v, k))
    out.sort(reverse=True)
    return out


def take_block(year, dmin, dmax, name):
    """Convierte una cuadra abierta (o abre una nueva) en un hito."""
    opts = []
    for k in blocks:
        if k in special:
            continue
        d = math.hypot(*k) * STEP
        if dmin <= d <= dmax:
            built = sum(1 for l in lots if l["kind"] == "damero" and l["built"] is not None
                        and np.linalg.norm(l["pos"] - gpt(*k)) < BLOCK * .75)
            opts.append((built + rng.random(), k))
    if not opts:
        for v, k in candidate_blocks(year):
            if dmin <= math.hypot(*k) * STEP <= dmax + 400:
                special[k] = name
                open_block(*k, year)
                return k
        return None
    _, k = min(opts)
    special[k] = name
    c = gpt(*k)
    lots[:] = [l for l in lots if not (l["kind"] == "damero" and np.linalg.norm(l["pos"] - c) < BLOCK * .75)]
    return k


def outside_point(year, rmin, rmax, max_slope=9):
    built = [l["pos"] for l in lots if l["built"] is not None]
    reach = max([np.linalg.norm(p - PLAZA) for p in built] + [100])
    lo, hi = reach + rmin, reach + rmax
    dp = np.hypot(*(np.stack([xx, yy]) - np.array([pc, pr])[:, None, None])) * CELL
    ok = (dp > lo) & (dp < hi) & (slope < max_slope) & (dist_water > 120) & (dist_stream > 50) & (occ == 0)
    ok &= (xx > 20) & (xx < W - 20) & (yy > 20) & (yy < H - 20)
    if not ok.any():
        return None
    sc = np.where(ok, dist_road + rng.random((H, W)) * 50, np.inf)
    r_, c_ = np.unravel_index(np.argmin(sc), sc.shape)
    return np.array(xy(r_, c_))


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


def era_color(y):
    for lim, col, _ in ERA_COLORS:
        if y < lim:
            return col


def render(ax, year, zoom=None, detail=True):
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
    ax.add_collection(PolyCollection([l["poly"] for l in built], facecolors=[era_color(l["built"]) for l in built],
                                     edgecolors="#4d2a1e", linewidths=.2, zorder=7))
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
    1910: "Plaza de mercado El Frailejón",
    1945: "Hospital San Rafael",
    1952: "Colegio Departamental",
    1958: "Llega la carretera pavimentada",
    1965: "Primeros barrios de ladera",
    1985: "Terminal de transporte",
    1996: "Coliseo cubierto",
}

YEARS = list(range(1600, 2026, 5))
frames = []
os.makedirs(os.path.join(tempfile.gettempdir(), "quilla_frames"), exist_ok=True)

for year in YEARS:
    # --- hitos
    if year == 1600:
        special[(0, 0)] = "Plaza de la Luna"
        open_block(0, 0, year)
        for k in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
            if block_ok(*k, 14, year):
                open_block(*k, year)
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
    if year % 25 == 0 and year >= 1900:
        take_block(year, 300, 1300, "Parque")
    if year in MILESTONES:
        events.append((year, MILESTONES[year]))

    # --- construcción de casas
    demand = int(round(target_houses(year))) - sum(1 for l in lots if l["built"] is not None)
    tries = 0
    while demand > 0 and tries < 300:
        tries += 1
        free = [k for k, l in enumerate(lots) if l["built"] is None]
        need_supply = len(free) < demand * 1.4 + 8 and tries < 250
        if need_supply:
            cands = candidate_blocks(year)
            grid_value = cands[0][0] if cands else 0
            organic_ok = year >= 1900 or (year >= 1700 and rng.random() < .25)
            ladera_share = np.interp(year, [1900, 1950, 1970, 2025], [0.1, 0.25, 0.55, 0.6])
            if cands and (not organic_ok or rng.random() > ladera_share):
                open_block(*cands[0][1], year)
            elif organic_ok:
                active = [s for s in streets if s["active"] and s["kind"] != "sendero"]
                if not active or rng.random() < 0.35:
                    seed = frontier_seed(year)
                    if seed:
                        kind = "ladera" if year >= 1965 else "orgánica"
                        new_street(seed[0], seed[1], year, street_grade_limit(year), kind)
                        active = [streets[-1]]
                for st in active[:6]:
                    grow_street(st, year)
            continue
        if not free:
            break
        w = lot_weights(year, free)
        pick = rng.choice(free, size=min(demand, len(free)), replace=False, p=w / w.sum())
        for k in pick:
            lots[k]["built"] = year
        demand -= len(pick)
    pop, houses = population(year)
    print(f"{year}: {houses:5d} casas · ~{pop:6d} hab · {len(blocks)} cuadras · {len(streets)} calles orgánicas")

    if year % 10 == 0 or year == 2025:
        fig, ax = plt.subplots(figsize=(7, 7.6), dpi=90, facecolor="#f4efe4")
        render(ax, year, zoom=2300, detail=False)
        last = [t for y, t in events if y <= year][-1]
        ax.set_title(f"QUILLACOCHA · {year}", fontsize=17, fontfamily="serif", weight="bold", color="#3b2f22")
        ax.text(.5, -.04, f"~{pop:,} habitantes · {houses:,} casas".replace(",", "."), transform=ax.transAxes,
                ha="center", fontsize=11, color="#3b2f22")
        ax.text(.5, -.085, last, transform=ax.transAxes, ha="center", fontsize=9.5, style="italic", color="#5c4a35")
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
fig.suptitle("QUILLACOCHA — cuatro siglos de crecimiento en el Páramo de Sumapaz", fontsize=20,
             fontfamily="serif", weight="bold", color="#3b2f22")
fig.savefig(os.path.join(HERE, "quillacocha_evolucion.png"), dpi=110, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close(fig)

# mapa final 2025
fig, ax = plt.subplots(figsize=(13, 13), facecolor="#f4efe4")
render(ax, 2025, detail=True)
named = [(n_, p) for n_, p, y, s in landmarks]
for k, (name, p) in enumerate(named, 1):
    ax.text(*p, str(k), fontsize=7.5, weight="bold", color="white", ha="center", va="center", zorder=14,
            bbox=dict(boxstyle="circle,pad=.25", fc="#7a2e1f", ec="white", lw=.8))
# barrios: agrupar casas fuera del centro y nombrar cada grupo
outer = np.array([l["pos"] for l in lots if l["built"] is not None and l["d"] > 550])
names = ["El Frailejonal", "La Chorrera", "San Isidro", "Alto de la Cruz", "Los Tunjos", "La Esperanza", "Nueva Luna",
         "Villa del Páramo"]
if len(outer) > 50:
    kk = min(len(names), 8)
    cent = outer[rng.choice(len(outer), kk, replace=False)]
    for _ in range(25):
        lab_ = np.argmin(((outer[:, None, :] - cent[None]) ** 2).sum(-1), axis=1)
        cent = np.array([outer[lab_ == i].mean(0) if np.any(lab_ == i) else cent[i] for i in range(kk)])
    for i, c in enumerate(cent):
        ax.text(*c, names[i].upper(), fontsize=8.5, color="#4a3a2a", ha="center", va="center", style="italic",
                weight="bold", fontfamily="serif", zorder=13, bbox=dict(fc="#fbf8f1", ec="none", alpha=.7, pad=1))
ax.text(*(PLAZA + np.array([0, -260])), "CENTRO HISTÓRICO", fontsize=9, color="#4a3a2a", ha="center",
        weight="bold", fontfamily="serif", zorder=13, bbox=dict(fc="#fbf8f1", ec="none", alpha=.7, pad=1))
lr, lc = np.nonzero(lake)
ax.text(*xy(lr.mean(), lc.mean()), "Laguna de\nQuillacocha", fontsize=10, style="italic", color="#2d5f78",
        ha="center", va="center", weight="bold", zorder=13)
for name, road in ROADS.items():
    if len(road) > 15:
        ax.text(*road[-10], "Vía a " + name if "←" not in name else "← Vía a Pasca", fontsize=7.5, zorder=13,
                ha="center", bbox=dict(fc="#fbf8f1", ec="none", alpha=.85, pad=1.5))
# leyenda de épocas
for k, (_, col, txt) in enumerate(ERA_COLORS):
    yk = EXT[3] - 250 - k * 170
    ax.add_patch(Polygon([(EXT[0] + 250, yk - 50), (EXT[0] + 370, yk - 50), (EXT[0] + 370, yk + 50), (EXT[0] + 250, yk + 50)],
                         fc=col, ec="#3b2f22", lw=.5, zorder=13))
    ax.text(EXT[0] + 420, yk, txt, va="center", fontsize=8.5, zorder=13, bbox=dict(fc="#fbf8f1", ec="none", alpha=.8, pad=1))
# lista de lugares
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
ax.add_patch(FancyArrow(EXT[1] - 350, EXT[3] - 650, 0, 300, width=40, head_width=140, head_length=140, color="#3b2f22", zorder=13))
ax.text(EXT[1] - 350, EXT[3] - 230, "N", ha="center", fontsize=13, weight="bold", zorder=13)
pop, houses = population(2025)
plon, plat = to_lonlat(*PLAZA)
ax.set_title("QUILLACOCHA · 2025", fontsize=28, fontfamily="serif", weight="bold", color="#3b2f22", pad=34)
ax.text(.5, 1.012, f"Páramo de Sumapaz · Plaza de la Luna {plat:.4f}° N, {abs(plon):.4f}° O · "
        f"{int(at(dem, *PLAZA))} m s. n. m. · ~{pop:,} habitantes".replace(",", "."),
        transform=ax.transAxes, ha="center", fontsize=10, color="#5c4a35", style="italic")
ax.text(.5, .005, f"Relieve real (SRTM / AWS Terrain Tiles). Ciudad simulada desde su fundación en 1600; nombres ficticios. Semilla {SEED}",
        transform=ax.transAxes, ha="center", va="bottom", fontsize=7, color="#5c4a35", zorder=13,
        bbox=dict(fc="#fbf8f1", ec="none", alpha=.85, pad=2))
fig.savefig(os.path.join(HERE, "quillacocha_2025.png"), dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
print("Listo: quillacocha_evolucion.png, quillacocha_evolucion.gif, quillacocha_2025.png")
