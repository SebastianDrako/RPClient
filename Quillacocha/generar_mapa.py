"""Genera el mapa de Quillacocha, ciudad ficticia en el Páramo de Sumapaz (Colombia).

Usa relieve real (teselas Terrarium de AWS, derivadas de SRTM) y coloca encima una
ciudad procedural: centro en damero, barrios que siguen las curvas de nivel,
quebradas calculadas por acumulación de flujo y la laguna en la hondonada.

Uso: python generar_mapa.py [semilla]
Requiere: numpy, scipy, matplotlib, pillow.
"""
import heapq, io, math, sys, urllib.request
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from matplotlib.patches import Polygon, FancyArrow
from PIL import Image
from scipy import ndimage as nd

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 7
CENTER = (4.1829, -74.2565)   # sitio elegido: plano, 3.669 m, junto a una hondonada
HALF = 0.032                  # medio lado del mapa en grados (~3,5 km)
ZOOM = 14                     # ~9,5 m por píxel
rng = np.random.default_rng(SEED)

# ---------------------------------------------------------------- relieve real
def tile_xy(lat, lon):
    n = 2 ** ZOOM
    x = (lon + 180) / 360 * n
    y = (1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * n
    return x, y

def fetch_dem(lat0, lat1, lon0, lon1):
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
    return dem[px(y0, ty[0]):px(y1, ty[0]), px(x0, tx[0]):px(x1, tx[0])]

lat0, lat1 = CENTER[0] - HALF, CENTER[0] + HALF
lon0, lon1 = CENTER[1] - HALF, CENTER[1] + HALF
dem = fetch_dem(lat0, lat1, lon0, lon1)
H, W = dem.shape
CELL = (lat1 - lat0) * 111_000 / H           # metros por píxel
dem = nd.gaussian_filter(dem, 1.2)

def to_lonlat(r, c):
    return lon0 + (c + .5) / W * (lon1 - lon0), lat1 - (r + .5) / H * (lat1 - lat0)

def to_rc(x_m, y_m):
    """Metros respecto al centro -> fila, columna."""
    return H / 2 - y_m / CELL, W / 2 + x_m / CELL

gy, gx = np.gradient(dem, CELL)
slope = np.degrees(np.arctan(np.hypot(gx, gy)))

# ------------------------------------------------- hidrología: laguna y quebradas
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
depth = filled - dem
ponds = depth > 1.0
cy, cx = H // 2, W // 2
# las pozas vecinas se unen en una sola laguna (en el páramo suelen ser humedales encadenados)
merged = nd.binary_closing(ponds, iterations=6) | ponds
lab, n = nd.label(merged)
sizes = nd.sum(np.ones_like(dem), lab, range(1, n + 1))
best, best_area = None, 0
for k in range(n):
    rr, cc = np.nonzero(lab == k + 1)
    if np.min(np.hypot(rr - cy, cc - cx)) * CELL < 1800 and sizes[k] > best_area:
        best, best_area = k + 1, sizes[k]
lake = nd.binary_opening(lab == best, iterations=2) if best else np.zeros_like(dem, bool)
lake = nd.binary_fill_holes(nd.binary_dilation(lake, iterations=2))
lab2, n2 = nd.label(ponds & ~lake)
sizes2 = nd.sum(np.ones_like(dem), lab2, range(1, n2 + 1))
small_ponds = np.isin(lab2, np.nonzero(sizes2 >= 12)[0] + 1) & (depth > 1.5)

# acumulación de flujo D8 sobre el relieve relleno
order = np.argsort(filled, axis=None)[::-1]
acc = np.ones(H * W)
fz = filled.ravel()
nbr = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
for idx in order:
    r, c = divmod(idx, W)
    best_k, best_drop = -1, 0.0
    for dr, dc in nbr:
        rr, cc = r + dr, c + dc
        if 0 <= rr < H and 0 <= cc < W:
            drop = (fz[idx] - fz[rr * W + cc]) / math.hypot(dr, dc)
            if drop > best_drop: best_k, best_drop = rr * W + cc, drop
    if best_k >= 0: acc[best_k] += acc[idx]
acc = acc.reshape(H, W)
streams = (acc * CELL * CELL > 250_000) & ~lake                   # cuenca > 0,25 km²

# ------------------------------------------------------------------ la ciudad
# Plaza Mayor: punto plano cercano a la laguna, sin agua
dist_lake = nd.distance_transform_edt(~lake) * CELL
dist_stream = nd.distance_transform_edt(~streams) * CELL
mean_slope = nd.uniform_filter(slope, int(300 / CELL))
yy, xx = np.mgrid[0:H, 0:W]
dist_c = np.hypot(yy - cy, xx - cx) * CELL
site_score = mean_slope + np.where((dist_lake > 300) & (dist_lake < 650), 0, 50) + dist_c / 700 + np.where(small_ponds, 99, 0)
pr, pc = np.unravel_index(np.argmin(site_score), site_score.shape)
plaza_xy = ((pc - W / 2) * CELL, (H / 2 - pr) * CELL)

# orientación del damero: perpendicular a la dirección hacia la laguna
lr, lc = np.nonzero(lake)
if len(lr):
    k = np.argmin(np.hypot(lr - pr, lc - pc))
    theta = math.atan2(-(lr[k] - pr), lc[k] - pc)
else:
    theta = 0.0
theta = (theta % (math.pi / 2)) - math.pi / 4 + math.pi / 4      # en [0, 90°)
ux, uy = math.cos(theta), math.sin(theta)
vx, vy = -uy, ux
BLOCK, STREET = 86.0, 14.0
STEP = BLOCK + STREET

def grid_pt(i, j, du=0.0, dv=0.0):
    a, b = i * STEP + du, j * STEP + dv
    return plaza_xy[0] + a * ux + b * vx, plaza_xy[1] + a * uy + b * vy

def sample(arr, x, y):
    r, c = to_rc(x, y)
    r, c = int(np.clip(r, 0, H - 1)), int(np.clip(c, 0, W - 1))
    return arr[r, c]

blocks = {}
for i in range(-18, 19):
    for j in range(-18, 19):
        x, y = grid_pt(i, j)
        d = math.hypot(i, j) * STEP
        if d > 1900: continue
        ok = (sample(mean_slope, x, y) < 11.5 and sample(dist_lake, x, y) > 45
              and sample(dist_stream, x, y) > 25 and abs(sample(dem, x, y) - sample(dem, *plaza_xy)) < 120)
        p_keep = 1.0 if d < 650 else max(0.0, 1.0 - (d - 650) / 1250)
        if ok and rng.random() < p_keep:
            blocks[(i, j)] = d
# quitar manzanas sueltas sin vecinos
blocks = {k: v for k, v in blocks.items()
          if sum((k[0] + a, k[1] + b) in blocks for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))) >= 1 or k == (0, 0)}

# usos especiales de manzanas
plaza_blk = (0, 0)
blocks.setdefault(plaza_blk, 0)
used = {plaza_blk}
def pick(pred, prefer):
    cands = [k for k in blocks if k not in used and pred(k)]
    if not cands: return None
    k = min(cands, key=prefer); used.add(k); return k
mercado = pick(lambda k: 2 <= math.hypot(*k) <= 4, lambda k: abs(math.hypot(*k) - 3) + rng.random())
parque_laguna = None
hospital = pick(lambda k: 4 <= math.hypot(*k) <= 7, lambda k: rng.random())
colegio = pick(lambda k: 3 <= math.hypot(*k) <= 7, lambda k: rng.random())
coliseo = pick(lambda k: 5 <= math.hypot(*k) <= 10, lambda k: rng.random())
parques = [pick(lambda k: 3 <= math.hypot(*k) <= 12, lambda k: rng.random()) for _ in range(4)]

# barrios de ladera: casas a lo largo de curvas de nivel
cs = plt.contour(np.arange(W), np.arange(H), dem,
                 levels=np.arange(math.floor(dem.min() / 20) * 20, dem.max(), 20))
contour_paths = [seg for segs in cs.allsegs for seg in segs]
plt.close("all")
ladera_streets, ladera_houses = [], []
for seg in contour_paths:
    if len(seg) < 8: continue
    pts = []
    for c, r in seg:
        x, y = (c - W / 2) * CELL, (H / 2 - r) * CELL
        d = math.hypot(x - plaza_xy[0], y - plaza_xy[1])
        good = (600 < d < 2100 and sample(slope, x, y) < 18 and sample(dist_lake, x, y) > 40
                and sample(dist_stream, x, y) > 20 and rng.random() < 0.999)
        dens = max(0.0, 1 - (d - 600) / 1500)
        pts.append((x, y) if good and dens > 0.15 else None)
    run = []
    for p in pts + [None]:
        if p is not None:
            run.append(p)
        else:
            if len(run) > 14 and rng.random() < 0.4:
                ladera_streets.append(np.array(run))
            run = []
for line in ladera_streets:
    seglen = np.hypot(*np.diff(line, axis=0).T)
    cum = np.concatenate([[0], np.cumsum(seglen)])
    for s in np.arange(6, cum[-1] - 6, 13):
        k = np.searchsorted(cum, s) - 1
        k = min(max(k, 0), len(line) - 2)
        p, q = line[k], line[k + 1]
        t = (q - p) / (np.hypot(*(q - p)) + 1e-9)
        nrm = np.array([-t[1], t[0]])
        for side in (-1, 1):
            if rng.random() < 0.7:
                ctr = p + t * (s - cum[k]) + nrm * side * rng.uniform(9, 13)
                w, h = rng.uniform(7, 11), rng.uniform(7, 10)
                corners = [ctr + t * a * w / 2 + nrm * b * h / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                ladera_houses.append(np.array(corners))

# carreteras: camino de menor costo desde la plaza hacia el norte (Usme / Bogotá) y el sur
def least_cost(start_rc, goal_fn):
    step = 3
    h2, w2 = H // step, W // step
    cost = 1 + (slope[::step, ::step][:h2, :w2] / 6) ** 2 + np.where(lake[::step, ::step][:h2, :w2], 1e4, 0)
    sr, sc = int(start_rc[0] // step), int(start_rc[1] // step)
    dist = np.full((h2, w2), np.inf); prev = {}
    dist[sr, sc] = 0; pq = [(0.0, sr, sc)]
    while pq:
        dcur, r, c = heapq.heappop(pq)
        if dcur > dist[r, c]: continue
        if goal_fn(r, c, h2, w2):
            path = [(r, c)]
            while (r, c) in prev:
                r, c = prev[(r, c)]; path.append((r, c))
            return [((cc * step - W / 2) * CELL, (H / 2 - rr * step) * CELL) for rr, cc in path[::-1]]
        for dr, dc in nbr:
            rr, cc = r + dr, c + dc
            if 0 <= rr < h2 and 0 <= cc < w2:
                nd_ = dcur + cost[rr, cc] * math.hypot(dr, dc)
                if nd_ < dist[rr, cc]:
                    dist[rr, cc] = nd_; prev[(rr, cc)] = (r, c); heapq.heappush(pq, (nd_, rr, cc))
    return []

road_n = np.array(least_cost((pr, pc), lambda r, c, h, w: r == 0))
road_s = np.array(least_cost((pr, pc), lambda r, c, h, w: r == h - 1))

# lugares sobre el terreno
def best_point(score):
    r, c = np.unravel_index(np.nanargmin(score), score.shape)
    return (c - W / 2) * CELL, (H / 2 - r) * CELL

dist_p = np.hypot(yy - pr, xx - pc) * CELL
ring = lambda lo, hi: (dist_p >= lo) & (dist_p <= hi)
peak_area = np.where(ring(1200, 2600), -dem, np.inf)
mirador = best_point(peak_area)
cement_area = np.where(ring(1900, 2500) & (slope < 9) & (dist_lake > 200) & (dist_stream > 60), slope + rng.random(slope.shape), np.inf)
cementerio = best_point(cement_area)
# terminal: punto de la carretera norte a ~1,4 km de la plaza
def along(road, dist_m):
    if len(road) < 2: return plaza_xy
    seg = np.hypot(*np.diff(road, axis=0).T); cum = np.concatenate([[0], np.cumsum(seg)])
    return tuple(road[min(np.searchsorted(cum, dist_m), len(road) - 1)])
terminal = along(road_n, 1350)
# muelle: punto de la orilla más cercano a la plaza
if len(lr):
    k = np.argmin(np.hypot(lr - pr, lc - pc))
    muelle = ((lc[k] - W / 2) * CELL, (H / 2 - lr[k]) * CELL)
else:
    muelle = None

# ---------------------------------------------------------------- dibujo
EXT = (-W / 2 * CELL, W / 2 * CELL, -H / 2 * CELL, H / 2 * CELL)
fig, ax = plt.subplots(figsize=(13, 13), facecolor="#f4efe4")
ax.set_facecolor("#f4efe4")
paramo = plt.matplotlib.colors.LinearSegmentedColormap.from_list(
    "paramo", ["#8fa36b", "#a9b47a", "#c2bf8a", "#cbbf99", "#b9ad97", "#d8d2c8"])
ls = LightSource(azdeg=315, altdeg=40)
rgb = ls.shade(dem, cmap=paramo, vert_exag=1.6, blend_mode="soft", vmin=dem.min(), vmax=dem.max())
ax.imshow(rgb, extent=EXT, origin="upper", zorder=0)
X = np.linspace(EXT[0], EXT[1], W); Y = np.linspace(EXT[3], EXT[2], H)
ax.contour(X, Y, dem, levels=np.arange(3000, 4400, 20), colors="#6b5a44", linewidths=.25, alpha=.45, zorder=1)
cl = ax.contour(X, Y, dem, levels=np.arange(3000, 4400, 100), colors="#6b5a44", linewidths=.6, alpha=.7, zorder=1)
ax.clabel(cl, fmt="%d m", fontsize=6, colors="#6b5a44")

# frailejonales: puntitos en zonas de páramo abierto, lejos de la ciudad
fr = (slope < 25) & (dist_c > 1800) & ~lake & (rng.random((H, W)) < 0.012)
fy, fx = np.nonzero(fr)
ax.scatter((fx - W / 2) * CELL, (H / 2 - fy) * CELL, s=2.5, c="#4e6b3a", marker="*", lw=0, alpha=.7, zorder=2)

water = "#7fb2c9"
ax.imshow(np.ma.masked_where(~(lake | small_ponds), np.ones_like(dem)), extent=EXT, origin="upper",
          cmap=plt.matplotlib.colors.ListedColormap([water]), zorder=3)
ax.contour(X, Y, (lake | small_ponds).astype(float), levels=[.5], colors="#4a87a3", linewidths=.9, zorder=3)
sy, sx = np.nonzero(streams)
ax.scatter((sx - W / 2) * CELL, (H / 2 - sy) * CELL, s=.6, c="#4a87a3", lw=0, zorder=3)

def quad(i, j, inset=0.0, scale=1.0):
    h = BLOCK / 2 * scale - inset
    return np.array([grid_pt(i, j, a * h, b * h) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])

# calles del damero (fondo gris claro debajo de las manzanas)
for (i, j) in blocks:
    ax.add_patch(Polygon(quad(i, j, scale=STEP / BLOCK), fc="#fbf8f1", ec="none", zorder=4))
for line in ladera_streets:
    ax.plot(line[:, 0], line[:, 1], color="#9b8f7d", lw=2.6, solid_capstyle="round", zorder=4)
    ax.plot(line[:, 0], line[:, 1], color="#fbf8f1", lw=1.6, solid_capstyle="round", zorder=4)
for road in (road_n, road_s):
    if len(road):
        ax.plot(road[:, 0], road[:, 1], color="#8a6d3b", lw=4.2, zorder=5)
        ax.plot(road[:, 0], road[:, 1], color="#f2c46d", lw=2.6, zorder=5)

colors = {"plaza": "#9cbf7a", "parque": "#b7d39a", "mercado": "#e39a5b", "hospital": "#e07a7a",
          "colegio": "#d9b45c", "coliseo": "#c49ad8"}
special = {plaza_blk: "plaza", mercado: "mercado", hospital: "hospital", colegio: "colegio", coliseo: "coliseo"}
special.update({p: "parque" for p in parques if p})
for (i, j), d in blocks.items():
    kind = special.get((i, j))
    if kind:
        ax.add_patch(Polygon(quad(i, j), fc=colors[kind], ec="#6e6252", lw=.5, zorder=6))
        continue
    ax.add_patch(Polygon(quad(i, j), fc="#e8dcc6", ec="#b9a98d", lw=.4, zorder=6))
    # casas alrededor del borde de la manzana, patio en el centro (casa colonial)
    n_side = 5 if d < 500 else 4
    for side in range(4):
        for k in range(n_side):
            if d > 900 and rng.random() < (d - 900) / 1600: continue
            t = -1 + (2 * k + 1) / n_side
            a, b = [(t, -1), (1, t), (-t, 1), (-1, -t)][side]
            hb = BLOCK / 2
            cxm, cym = a * (hb - 11), b * (hb - 11)
            w = BLOCK / n_side - 2
            h = rng.uniform(16, 21)
            sxw, syw = (w, h) if side in (0, 2) else (h, w)
            pts = [grid_pt(i, j, cxm + sa * sxw / 2, cym + sb * syw / 2) for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            ax.add_patch(Polygon(pts, fc="#c9765a" if d < 450 else "#b98c6c", ec="#7d4b38", lw=.25, zorder=7))
for hpts in ladera_houses:
    ax.add_patch(Polygon(hpts, fc="#b98c6c", ec="#7d4b38", lw=.25, zorder=7))

# plaza mayor: catedral y alcaldía en sus costados
ax.add_patch(Polygon(quad(0, 0, inset=12), fc="#cfe0b5", ec="#6e6252", lw=.6, zorder=7))
cat = [grid_pt(0, 1, a, b) for a, b in ((-20, -43), (20, -43), (20, 10), (-20, 10))]
ax.add_patch(Polygon(cat, fc="#ead9b0", ec="#5c4a35", lw=.9, zorder=8))
alc = [grid_pt(1, 0, a, b) for a, b in ((-43, -28), (-20, -28), (-20, 28), (-43, 28))]
ax.add_patch(Polygon(alc, fc="#ead9b0", ec="#5c4a35", lw=.9, zorder=8))
fx_, fy_ = grid_pt(0, 0)
ax.plot(fx_, fy_, "o", ms=5, mfc="#7fb2c9", mec="#4a87a3", zorder=9)   # pila de agua

def label(xy, text, dx=0, dy=0, size=8.5, weight="bold", style="normal", color="#3b2f22"):
    if xy is None: return
    ax.annotate(text, xy, xytext=(xy[0] + dx, xy[1] + dy), fontsize=size, weight=weight, style=style,
                color=color, ha="center", va="center", zorder=12,
                bbox=dict(boxstyle="round,pad=.25", fc="#fbf8f1", ec="none", alpha=.85),
                arrowprops=dict(arrowstyle="-", color="#6e6252", lw=.6) if (dx or dy) else None)

def mark(xy, sym, color):
    if xy is None: return
    ax.plot(*xy, sym, ms=11, mfc=color, mec="#3b2f22", mew=.8, zorder=11)

places = [(grid_pt(0, 0), "Plaza de la Luna"), (grid_pt(0, 1), "Catedral de Ntra. Sra. de la Niebla"),
          (grid_pt(1, 0), "Alcaldía"), (grid_pt(*mercado) if mercado else None, "Plaza de mercado El Frailejón"),
          (grid_pt(*hospital) if hospital else None, "Hospital San Rafael"),
          (grid_pt(*colegio) if colegio else None, "Colegio Departamental"),
          (grid_pt(*coliseo) if coliseo else None, "Coliseo cubierto"),
          (terminal, "Terminal de transporte"), (muelle, "Muelle viejo"),
          (cementerio, "Cementerio de las Ánimas"), (mirador, "Mirador del Cóndor")]
places = [(xy, t) for xy, t in places if xy is not None]
mark(cementerio, "s", "#bdbdbd"); mark(mirador, "^", "#e0c04a")
for k, (xy, txt) in enumerate(places, 1):
    ax.text(*xy, str(k), fontsize=7.5, weight="bold", color="white", ha="center", va="center", zorder=14,
            bbox=dict(boxstyle="circle,pad=.25", fc="#7a2e1f", ec="white", lw=.8))
key_y = EXT[2] + 300 + len(places) * 150
ax.text(EXT[1] - 1650, key_y + 140, "LUGARES", fontsize=9, weight="bold", fontfamily="serif", color="#3b2f22", zorder=14)
for k, (xy, txt) in enumerate(places, 1):
    ax.text(EXT[1] - 1650, key_y - (k - 1) * 150, f"{k:>2}  {txt}", fontsize=8, va="center", color="#3b2f22", zorder=14)
ax.add_patch(Polygon([(EXT[1] - 1720, EXT[2] + 220), (EXT[1] - 60, EXT[2] + 220), (EXT[1] - 60, key_y + 300),
                      (EXT[1] - 1720, key_y + 300)], fc="#fbf8f1", ec="#3b2f22", lw=.6, alpha=.9, zorder=13))
if len(lr):
    lake_c = ((lc.mean() - W / 2) * CELL, (H / 2 - lr.mean()) * CELL)
    label(lake_c, "Laguna de\nQuillacocha", size=10, style="italic", color="#2d5f78")
if len(road_n): label(tuple(road_n[-12]), "Vía a Usme · Bogotá ↑", size=7.5, weight="normal")
if len(road_s): label(tuple(road_s[-12]), "Vía a Nazareth ↓", size=7.5, weight="normal")
barrio_names = ["La Chorrera", "El Frailejonal", "San Isidro", "Alto de la Cruz", "Los Tunjos", "La Esperanza", "Nueva Luna"]
ang0 = rng.uniform(0, 2 * math.pi)
for k, name in enumerate(barrio_names):
    a = ang0 + k * 2 * math.pi / len(barrio_names)
    for rad in (1350, 1150, 1550, 950):
        x, y = plaza_xy[0] + rad * math.cos(a), plaza_xy[1] + rad * math.sin(a)
        if sample(dist_lake, x, y) > 120 and abs(x) < EXT[1] - 300 and abs(y) < EXT[3] - 300:
            ax.text(x, y, name.upper(), fontsize=8, color="#5c4a35", alpha=.85, ha="center", va="center",
                    style="italic", weight="bold", zorder=12, fontfamily="serif",
                    bbox=dict(fc="#fbf8f1", ec="none", alpha=.6, pad=1))
            break


# escala y norte
x0b, y0b = EXT[0] + 300, EXT[2] + 300
ax.plot([x0b, x0b + 1000], [y0b, y0b], color="k", lw=3, zorder=13)
ax.plot([x0b, x0b + 500], [y0b, y0b], color="w", lw=1.5, zorder=13)
ax.text(x0b + 500, y0b + 120, "1 km", ha="center", fontsize=9, zorder=13)
ax.add_patch(FancyArrow(EXT[1] - 350, EXT[3] - 650, 0, 300, width=40, head_width=140, head_length=140, color="#3b2f22", zorder=13))
ax.text(EXT[1] - 350, EXT[3] - 230, "N", ha="center", fontsize=13, weight="bold", zorder=13)

elev_plaza = int(sample(dem, *plaza_xy))
plon, plat = to_lonlat(*to_rc(*plaza_xy))
ax.set_title("QUILLACOCHA", fontsize=30, fontfamily="serif", weight="bold", color="#3b2f22", pad=34)
ax.text(.5, 1.012, f"Páramo de Sumapaz · Cundinamarca, Colombia · Plaza de la Luna: {plat:.4f}° N, {abs(plon):.4f}° O · {elev_plaza} m s. n. m.",
        transform=ax.transAxes, ha="center", fontsize=10, color="#5c4a35", style="italic")
ax.text(.5, .005, "Relieve real (SRTM / AWS Terrain Tiles). Ciudad, nombres y lugares: ficción. Semilla %d" % SEED,
        transform=ax.transAxes, ha="center", va="bottom", fontsize=7, color="#5c4a35", zorder=13,
        bbox=dict(fc="#fbf8f1", ec="none", alpha=.85, pad=2))
legend = [("#c9765a", "Centro colonial"), ("#b98c6c", "Viviendas"), ("#9cbf7a", "Plaza / parques"),
          ("#e39a5b", "Mercado"), ("#f2c46d", "Carretera"), (water, "Agua")]
for k, (col, txt) in enumerate(legend):
    yk = EXT[3] - 250 - k * 170
    ax.add_patch(Polygon([(EXT[0] + 250, yk - 50), (EXT[0] + 370, yk - 50), (EXT[0] + 370, yk + 50), (EXT[0] + 250, yk + 50)],
                         fc=col, ec="#3b2f22", lw=.5, zorder=13))
    ax.text(EXT[0] + 420, yk, txt, va="center", fontsize=8.5, zorder=13,
            bbox=dict(fc="#fbf8f1", ec="none", alpha=.8, pad=1))
ax.set_xlim(EXT[0], EXT[1]); ax.set_ylim(EXT[2], EXT[3])
ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values(): s.set_color("#3b2f22"); s.set_linewidth(1.5)
out = "quillacocha_mapa.png"
plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
print(f"Mapa guardado en {out} | plaza {plat:.4f},{plon:.4f} {elev_plaza} m | manzanas {len(blocks)} | "
      f"casas ladera {len(ladera_houses)} | laguna {'sí' if len(lr) else 'no'} ({lake.sum() * CELL * CELL / 1e4:.1f} ha)")
