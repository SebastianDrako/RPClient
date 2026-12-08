"""Plano arquitectónico del Asilo de Santa Dimpna (Quillacocha, Páramo de Sumapaz).

Toma la ubicación y la orientación del recinto que dejó simular_ciudad.py en recintos_2025.json
y dibuja la planta del conjunto en 2025 sobre las curvas de nivel reales de su loma.
Los edificios se colorean por época de construcción; lo que hoy no se usa va rayado.

    python plano_asilo.py      (antes: python simular_ciudad.py, que genera recintos_2025.json)
"""
import glob
import json
import math
import os
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrow, Polygon, Rectangle, Wedge
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER, INK, SOFT = "#f4efe4", "#2b2118", "#6b5a45"
rng = np.random.default_rng(1890)

# ------------------------------------------------------------ relieve y marco local
with open(os.path.join(HERE, "recintos_2025.json"), encoding="utf-8") as f:
    DATA = json.load(f)
cache = glob.glob(os.path.join(tempfile.gettempdir(), "quillacocha_dem_*_14.npy"))
if not cache:
    raise SystemExit("Falta el relieve en caché: ejecuta primero simular_ciudad.py")
dem = nd.gaussian_filter(np.load(cache[0]), 1.2)
H, W = dem.shape
CELL = 0.060 * 111_000 / H          # mismo marco que simular_ciudad.py (HALF = 0,030°)

asilo = next(r for r in DATA["recintos"] if "Dimpna" in r["nombre"])
WALL = np.array(asilo["muro"])
C0 = WALL.mean(0)
T = (WALL[1] - WALL[0]) / np.linalg.norm(WALL[1] - WALL[0])     # eje largo (u), sigue la curva de nivel
N = np.array([-T[1], T[0]])                                     # eje corto (v)
if (np.array(DATA["plaza"]) - C0) @ N > 0:                      # el pueblo queda siempre abajo en el plano
    N = -N
    T = -T
HALF_U = np.linalg.norm(WALL[1] - WALL[0]) / 2                   # 60 m
HALF_V = np.linalg.norm(WALL[2] - WALL[1]) / 2                   # 40 m


def world(u, v):
    return C0 + np.multiply.outer(u, T) + np.multiply.outer(v, N)


def local(p):
    d = np.asarray(p) - C0
    return np.stack([d @ T, d @ N], -1)


def z(u, v):
    p = world(np.asarray(u, float), np.asarray(v, float))
    r = H / 2 - p[..., 1] / CELL
    c = W / 2 + p[..., 0] / CELL
    out = nd.map_coordinates(dem, [np.atleast_1d(r).ravel(), np.atleast_1d(c).ravel()], order=3, mode="nearest")
    return out.reshape(np.shape(r)) if np.ndim(r) else out[0]


Z0 = float(z(0.0, -HALF_V))          # cota de la puerta: nivel ±0,00 del plano

# ------------------------------------------------------------ camino de acceso (mínimo esfuerzo)
def access_road(start_uv, goal_uv, box, step=4.0):
    u0, u1, v0, v1 = box
    us, vs = np.arange(u0, u1 + step, step), np.arange(v0, v1 + step, step)
    UU, VV = np.meshgrid(us, vs)
    ZZ = z(UU, VV)
    nr, nc = ZZ.shape
    idx = np.arange(nr * nc).reshape(nr, nc)
    rows, cols, wts = [], [], []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        if dc >= 0:
            a, b = idx[0:nr - dr, 0:nc - dc], idx[dr:, dc:]
        else:
            a, b = idx[0:nr - dr, -dc:], idx[dr:, 0:nc + dc]
        L = step * math.hypot(dr, dc)
        g = np.abs(ZZ.ravel()[a.ravel()] - ZZ.ravel()[b.ravel()]) / L
        w = L * (1 + (g / 0.07) ** 4)
        rows += [a.ravel(), b.ravel()]
        cols += [b.ravel(), a.ravel()]
        wts += [w, w]
    G = coo_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))), shape=(nr * nc,) * 2).tocsr()
    near = lambda p: int(np.argmin((UU - p[0]) ** 2 + (VV - p[1]) ** 2))
    s, g = near(start_uv), near(goal_uv)
    _, pred = dijkstra(G, indices=s, return_predecessors=True)
    path = [g]
    while path[-1] != s and pred[path[-1]] >= 0:
        path.append(pred[path[-1]])
    pts = np.array([(UU.ravel()[k], VV.ravel()[k]) for k in path[::-1]])
    k = np.ones(5) / 5        # suaviza el zigzag de la malla
    return np.column_stack([np.convolve(np.pad(pts[:, i], 2, mode="edge"), k, "valid") for i in range(2)])


pasca = local(np.array(DATA["vias"]["← Pasca"]))
k_near = int(np.argmin(np.hypot(*pasca.T)))
ROAD = access_road(pasca[k_near], (0, -96), (-700, 160, -560, 120))
PASCA = pasca

# ------------------------------------------------------------ programa arquitectónico
ERAS = [  # (desde, hasta, color, rótulo): rampa ordinal validada sobre el papel
    (1890, 1910, "#c79f6c", "1890–1910 · fundación (asilo de las Hermanas)"),
    (1930, 1950, "#a8744a", "1930–1950 · ampliación terapéutica"),
    (1965, 1990, "#835034", "1965–1990 · hospital departamental"),
    (1991, 2025, "#522d21", "1991–2025 · reforma de salud mental"),
]


def era_of(y):
    return next(k for k, (a, b, *_ ) in enumerate(ERAS) if a <= y <= b)


def rect(u0, v0, u1, v1):
    return np.array([(u0, v0), (u1, v0), (u1, v1), (u0, v1)], float)


# nº, nombre, año, polígono, en uso en 2025, uso original → uso en 2025
B = []


def bldg(name, year, poly, used=True, was="", now=""):
    B.append(dict(n=len(B) + 1, name=name, year=year, poly=np.asarray(poly, float), used=used, was=was, now=now))
    return B[-1]


apse = [(6 * math.cos(a), 32 + 6 * math.sin(a)) for a in np.linspace(0, math.pi, 13)]
chapel_poly = np.array([(-6, 15), (6, 15), (6, 32)] + apse[1:-1] + [(-6, 32)])

P = {}
P["porteria_o"] = bldg("Portería y torno", 1890, rect(-13, -40, -3, -33), True, "torno de expósitos y visitas", "vigilancia y registro de visitas")
B[-1]["poly2"] = rect(3, -40, 13, -33)
P["admin"] = bldg("Casa de las Hermanas", 1890, rect(-18, -27, 18, -17), True, "clausura de la comunidad", "dirección, historias clínicas y residencia de 3 hermanas")
P["claustro"] = bldg("Claustro de la fuente", 1890, rect(-18, -15, 18, 15), True, "locutorio, sacristía, ropería", "sala de visitas, ropería y capilla del Santísimo")
P["capilla"] = bldg("Capilla de Santa Dimpna", 1893, chapel_poly, True, "misa diaria de internos", "misa dominical, abierta al pueblo")
P["h1"] = bldg("Pabellón San Juan (hombres I)", 1890, rect(-57, -35, -27, -23), True, "dormitorio común, 40 camas", "hospitalización hombres, larga estancia (18 camas)")
P["h2"] = bldg("Pabellón San Benito (hombres II)", 1902, rect(-57, -9, -27, 3), True, "dormitorio común, 40 camas", "hospitalización hombres, estancia media (16 camas)")
P["m1"] = bldg("Pabellón Santa Clara (mujeres I)", 1890, rect(27, -35, 57, -23), True, "dormitorio común, 40 camas", "hospitalización mujeres (18 camas)")
P["m2"] = bldg("Pabellón Santa Inés (mujeres II)", 1905, rect(27, -9, 57, 3), True, "dormitorio común, 40 camas", "residencia de pacientes sin familia (14 camas)")
P["celdas"] = bldg("Celdas de agitados", 1890, rect(-57, 26, -27, 36), False, "10 celdas de aislamiento", "cerradas desde 1994; sin uso")
P["lavanderia"] = bldg("Lavandería y panadería", 1890, rect(29, 27, 57, 36), True, "lavadero, horno de pan", "lavandería del hospital")
P["establo"] = bldg("Establo y gallinero", 1896, rect(47, 8, 57, 18), False, "vacas de leche, gallinas", "bodega de trastos")
P["hidro"] = bldg("Hidroterapia y electroterapia", 1938, rect(-57, 8, -41, 19), False, "baños, tinas, electrochoque", "cerrada desde 1979; sin uso")
P["talleres"] = bldg("Talleres de laborterapia", 1948, rect(26, 8, 44, 17), True, "telares, carpintería, alpargatas", "terapia ocupacional y taller de tejido")
P["agudos"] = bldg("Pabellón Nuevo · unidad de agudos", 1972, np.array(
    [(78, -32), (142, -32), (142, -20), (116, -20), (116, 4), (142, 4), (142, 16), (78, 16), (78, 4), (104, 4),
     (104, -20), (78, -20)]), True, "pabellón departamental, 120 camas", "unidad de agudos (30 camas) y enfermería")
P["tanque"] = bldg("Tanque elevado", 1972, np.array([(60 + 5 * math.cos(a), 70 + 5 * math.sin(a))
                                                    for a in np.linspace(0, 2 * math.pi, 25)[:-1]]), True, "", "agua por gravedad para todo el conjunto")
P["consulta"] = bldg("Consulta externa y hospital de día", 2014, np.array(
    [(22, -80), (56, -80), (56, -58), (46, -58), (46, -68), (32, -68), (32, -58), (22, -58)]), True, "", "psiquiatría ambulatoria, hospital de día y farmacia")
P["cementerio"] = bldg("Cementerio del asilo", 1891, rect(-112, -2, -82, 30), False, "hermanas e internos sin familia", "cerrado desde 1952; se visita el 2 de noviembre")

# los cuatro tramos del claustro, con su nombre original
CLOISTER_RANGES = [("refectorio", rect(-18, -15, -10, 15)), ("botica", rect(10, -15, 18, 15)),
                   ("locutorio", rect(-10, -15, 10, -7)), ("sacristía", rect(-10, 7, 10, 15))]

GALLERIES = [rect(-27, -26, -18, -23.5), rect(18, -26, 27, -23.5),           # 1890: pabellones I ↔ Casa
             rect(-27, -1, -18, 1.5), rect(18, -1, 27, 1.5),                 # 1902–1905: pabellones II ↔ claustro
             rect(-43.5, 3, -41, 8), rect(-1.5, -17, 1.5, -15)]

# ------------------------------------------------------------ dibujo
fig = plt.figure(figsize=(22, 15.5), facecolor=PAPER)
ax = fig.add_axes([0.015, 0.03, 0.66, 0.88])
ax.set_facecolor(PAPER)
U0, U1, V0, V1 = -135, 160, -118, 108
ax.set_xlim(U0, U1); ax.set_ylim(V0, V1); ax.set_aspect("equal"); ax.axis("off")

# curvas de nivel reales (cada metro; maestras cada 5)
gu, gv = np.meshgrid(np.linspace(U0, U1, 300), np.linspace(V0, V1, 230))
gz = z(gu, gv)
lv = np.arange(math.floor(gz.min()), math.ceil(gz.max()) + 1)
ax.contour(gu, gv, gz, levels=[l for l in lv if l % 5], colors="#b9a88d", linewidths=.35, zorder=1)
cs = ax.contour(gu, gv, gz, levels=[l for l in lv if l % 5 == 0], colors="#9a876b", linewidths=.8, zorder=1)
ax.clabel(cs, fmt=lambda l: f"{l:.0f}", fontsize=7, colors="#8a7659", inline_spacing=2)

# páramo: frailejones dispersos fuera de lo construido
taken = [rect(-62, -45, 62, 45), rect(-118, -8, -76, 36), rect(-62, 40, 70, 100), rect(70, -40, 152, 25),
         rect(-48, -92, 62, -52), rect(82, -82, 126, -50), rect(-8, -118, 8, -40)]


def inside_any(p, polys):
    return any(q[:, 0].min() <= p[0] <= q[:, 0].max() and q[:, 1].min() <= p[1] <= q[:, 1].max() for q in polys)


fr = [p for p in rng.uniform([U0, V0], [U1, V1], (900, 2)) if not inside_any(p, taken)
      and np.min(np.hypot(*(ROAD - p).T)) > 7]
fr = np.array(fr)
ax.scatter(fr[:, 0], fr[:, 1], marker=(8, 2, 0), s=14, lw=.5, color="#7d8c64", zorder=2)

# camino de acceso y alameda de cipreses
ax.plot(*ROAD.T, color="#e6d9bf", lw=9, solid_capstyle="round", zorder=3)
ax.plot(*ROAD.T, color="#8d7a5c", lw=.6, zorder=3)
ax.plot([0, 0], [-98, -40], color="#e6d9bf", lw=12, zorder=3, solid_capstyle="butt")
for v in np.arange(-94, -45, 6):
    for s in (-7, 7):
        ax.add_patch(Circle((s, v), 1.9, fc="#4f6146", ec="#33402c", lw=.4, zorder=4))
ax.add_patch(Circle((0, -98), 7, fc="#e6d9bf", ec="#8d7a5c", lw=.6, zorder=3))
ax.add_patch(Circle((0, -98), 2.4, fc="#9fae84", ec="#4f6146", lw=.5, zorder=4))

# muro de tapia de 1890 (con la puerta) y malla de 1972
w = rect(-HALF_U, -HALF_V, HALF_U, HALF_V)
for a, b in [((-3, -40), (-60, -40)), ((-60, -40), (-60, 40)), ((-60, 40), (60, 40)),
             ((60, 40), (60, 4)), ((60, -20), (60, -40)), ((60, -40), (3, -40))]:
    ax.plot(*zip(a, b), color=INK, lw=3.2, solid_capstyle="projecting", zorder=6)
ax.plot([60, 60], [-20, 4], color=INK, lw=3.2, ls=(0, (1.5, 1.2)), zorder=6)   # tramo abierto en 1972
fence = np.array([(60, -40), (60, -44), (150, -44), (150, 22), (60, 22)])
ax.plot(*fence.T, color="#5b4a37", lw=.9, ls=(0, (5, 2.5)), zorder=6)
ax.text(128, -47.5, "malla de 1972", fontsize=7, color=SOFT, style="italic", ha="center", va="top")
ax.text(-61.5, 0, "muro de tapia pisada · 1890", fontsize=7, color=SOFT, style="italic", rotation=90,
        ha="right", va="center")

# huerta en terrazas (fuera del muro, cuesta arriba)
ax.add_patch(Polygon(rect(-52, 44, 40, 96), fc="#dfe0bd", ec="#7d8c64", lw=.7, zorder=3))
for v in np.arange(46, 96, 2.2):
    ax.plot([-50, 38], [v, v], color="#9aa477", lw=.45, zorder=3)
for v in (61, 78):
    ax.plot([-52, 40], [v, v], color="#7d8c64", lw=1.6, zorder=3)
ax.plot([-6, -6], [40, 96], color="#e6d9bf", lw=3, zorder=3)

# cancha múltiple (1985)
ax.add_patch(Polygon(rect(86, -80, 122, -54), fc="#c9b896", ec=INK, lw=.8, zorder=4))
ax.add_patch(Polygon(rect(88, -78, 120, -56), fc="none", ec="#f4efe4", lw=1, zorder=4))
ax.plot([104, 104], [-78, -56], color="#f4efe4", lw=1, zorder=4)
ax.add_patch(Circle((104, -67), 3, fc="none", ec="#f4efe4", lw=1, zorder=4))

# parqueadero (2014)
ax.add_patch(Polygon(rect(-46, -86, -12, -58), fc="#d9d2c3", ec="#5b4a37", lw=.7, zorder=4))
for uu in np.arange(-44, -13, 2.6):
    ax.plot([uu, uu], [-86, -80.5], color="#5b4a37", lw=.4, zorder=4)
    ax.plot([uu, uu], [-63.5, -58], color="#5b4a37", lw=.4, zorder=4)
ax.plot([-12, -7], [-72, -72], color="#d9d2c3", lw=7, zorder=3)

# patios interiores: patio de honor, jardines de recreo, patio de agitados, tendederos
ax.add_patch(Polygon(rect(-13, -32, 13, -28), fc="#cfd3ad", ec="#7d8c64", lw=.5, zorder=4))
for pr in (rect(-55, -20, -29, -12), rect(29, -20, 55, -12)):
    ax.add_patch(Polygon(pr, fc="#cfd3ad", ec="#7d8c64", lw=.5, zorder=4))
    cu, cv = pr.mean(0)
    for s in (-8, 0, 8):
        ax.add_patch(Circle((cu + s, cv), 1.5, fc="#4f6146", ec="#33402c", lw=.4, zorder=5))
ax.add_patch(Polygon(rect(-38, 8, -27, 24), fc="#d8ccb1", ec=INK, lw=.9, hatch="xx", zorder=4))
ax.text(-32.5, 16, "patio de\nagitados", fontsize=6.3, ha="center", va="center", color=INK, zorder=9,
        bbox=dict(fc=PAPER, ec="none", pad=.6, alpha=.85))
for v in np.arange(20, 26, 1.5):
    ax.plot([31, 55], [v, v], color=SOFT, lw=.4, ls=(0, (1, 1)), zorder=4)
ax.text(43, 23, "tendederos", fontsize=6.3, ha="center", va="center", color=SOFT, style="italic", zorder=9)


def fill_of(b):
    return ERAS[era_of(b["year"])][2]


def line_of(b):
    return "#f1e6d2" if era_of(b["year"]) >= 2 else "#3b2f22"


def draw_poly(poly, b, lw=1.6, z_=7):
    ax.add_patch(Polygon(poly, fc=fill_of(b), ec=INK, lw=lw, zorder=z_, joinstyle="miter"))
    if not b["used"]:
        ax.add_patch(Polygon(poly, fc="none", ec="#2b2118", lw=0, hatch="////", zorder=z_ + .1, alpha=.55))
        ax.add_patch(Polygon(poly, fc="none", ec=INK, lw=lw, zorder=z_ + .2))


def beds_row(u0, u1, v_wall, toward, b, n=None, gap=2.2):
    """Camas de 0,9 × 2 m, con la cabecera contra un muro."""
    us = np.arange(u0 + 1.2, u1 - 1.0, gap) if n is None else np.linspace(u0 + 1.2, u1 - 2.1, n)
    for uu in us:
        vv = v_wall if toward > 0 else v_wall - 2.0
        ax.add_patch(Rectangle((uu, vv + .3 * toward), .9, 1.9, fc="none", ec=line_of(b), lw=.45, zorder=8))


def pavilion(b, flip):
    """Pabellón de dormitorios: galería del lado del patio, salas comunes y servicios en las cabeceras."""
    p = b["poly"]
    u0, v0 = p.min(0); u1, v1 = p.max(0)
    draw_poly(p, b)
    lc = line_of(b)
    cv = v0 + 2.4 if not flip else v1 - 2.4              # corredor junto al patio
    ax.plot([u0, u1], [cv, cv], color=lc, lw=.6, zorder=8)
    for uu in (u0 + 5, u1 - 5):                          # cabeceras: baños y cuarto de la hermana
        ax.plot([uu, uu], [v0, v1], color=lc, lw=.6, zorder=8)
    ax.plot([u0 + 5, u0 + 5], [v0, v1], color=lc, lw=.6, zorder=8)
    mid = (u0 + u1) / 2
    ax.plot([mid, mid], [min(cv, v1 - 2.4 if flip else v1), max(cv, v0 + 2.4) if flip else v1], color=lc, lw=.6, zorder=8)
    wall_v, toward = (v1, -1) if not flip else (v0, 1)
    beds_row(u0 + 5, mid, wall_v, toward, b)
    beds_row(mid, u1 - 5, wall_v, toward, b)
    for uu in (u0 + 1, u1 - 4):                         # lavamanos y letrinas
        for k in range(3):
            vv = (v1 - 1.6 - k * 1.8) if not flip else (v0 + .6 + k * 1.8)
            ax.add_patch(Rectangle((uu, vv), 1.0, 1.0, fc="none", ec=lc, lw=.35, zorder=8))


for key, flip in (("h1", False), ("m1", False), ("h2", True), ("m2", True)):
    pavilion(P[key], flip)

# portería (dos garitas a lado y lado de la puerta)
b = P["porteria_o"]
draw_poly(b["poly"], b); draw_poly(b["poly2"], b)
ax.plot([-3, 3], [-40, -40], color=INK, lw=1, ls=(0, (2, 1)), zorder=7)
ax.add_patch(Circle((-6.5, -36.5), 1.0, fc="none", ec=line_of(b), lw=.6, zorder=8))   # el torno

# Casa de las Hermanas
b = P["admin"]
draw_poly(b["poly"], b)
for uu in (-10, -2.5, 2.5, 10):
    ax.plot([uu, uu], [-27, -17], color=line_of(b), lw=.6, zorder=8)
ax.plot([-18, -2.5], [-22, -22], color=line_of(b), lw=.6, zorder=8)
ax.plot([2.5, 18], [-22, -22], color=line_of(b), lw=.6, zorder=8)
for k in range(6):                                                # escalera al segundo piso
    ax.plot([11 + k * 1.1, 11 + k * 1.1], [-21.5, -17.5], color=line_of(b), lw=.35, zorder=8)

# claustro: cuatro tramos, galería con arcadas, patio con fuente
b = P["claustro"]
ax.add_patch(Polygon(b["poly"], fc=fill_of(b), ec=INK, lw=1.6, zorder=7))
ax.add_patch(Polygon(rect(-10, -7, 10, 7), fc="#cfd3ad", ec=INK, lw=1.2, zorder=7.5))
for name, r_ in CLOISTER_RANGES:
    ax.add_patch(Polygon(r_, fc="none", ec=line_of(b), lw=.6, zorder=8))
gal = rect(-12.5, -9.5, 12.5, 9.5)
ax.add_patch(Polygon(gal, fc="#e4cfa9", ec="none", zorder=7.4))
ax.add_patch(Polygon(rect(-10, -7, 10, 7), fc="#cfd3ad", ec=INK, lw=1.0, zorder=7.5))
for s in np.linspace(-10, 10, 8):
    for pt in ((s, -7), (s, 7), (-10, s * .7), (10, s * .7)):
        ax.add_patch(Circle(pt, .45, fc=INK, ec="none", zorder=8))
ax.plot([-10, 10], [0, 0], color="#e6d9bf", lw=2.2, zorder=7.6)
ax.plot([0, 0], [-7, 7], color="#e6d9bf", lw=2.2, zorder=7.6)
ax.add_patch(Polygon([(1.8 * math.cos(a), 1.8 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 9)[:-1]],
                     fc="#9cc0cf", ec=INK, lw=.7, zorder=8))
for nm, r_ in CLOISTER_RANGES:
    cu, cv = r_.mean(0)
    rot = 90 if nm in ("refectorio", "botica") else 0
    ax.text(cu, cv, nm, fontsize=6, rotation=rot, ha="center", va="center", color=line_of(b), style="italic", zorder=9)
for uu in (-15, 15):
    ax.plot([uu - 3, uu + 3], [3, 3], color=line_of(b), lw=.6, zorder=8)

# capilla: nave con bancas, presbiterio, ábside y campanario
b = P["capilla"]
draw_poly(b["poly"], b)
for v in np.arange(17.5, 28, 1.1):
    for s in (-1, 1):
        ax.plot([s * 1.2, s * 5.0], [v, v], color=line_of(b), lw=.5, zorder=8)
ax.plot([-6, 6], [29, 29], color=line_of(b), lw=.6, zorder=8)
ax.add_patch(Rectangle((-1.8, 33), 3.6, 1.4, fc=INK, ec="none", zorder=8))
ax.plot([0], [36], marker=(4, 1, 0), ms=6, color=line_of(b), zorder=8)
tower = rect(6, 15, 10, 19)
draw_poly(tower, b)
ax.plot([6, 10], [15, 19], color=line_of(b), lw=.5, zorder=8); ax.plot([6, 10], [19, 15], color=line_of(b), lw=.5, zorder=8)

# celdas: diez celdas con camastro y ventanuco, corredor de vigilancia
b = P["celdas"]
draw_poly(b["poly"], b)
ax.plot([-57, -27], [29, 29], color=line_of(b), lw=.8, zorder=8.5)
for k, uu in enumerate(np.linspace(-57, -27, 11)[1:-1]):
    ax.plot([uu, uu], [29, 36], color=INK, lw=.9, zorder=8.5)
for uu in np.linspace(-57, -27, 11)[:-1]:
    ax.add_patch(Rectangle((uu + .5, 33.6), 1.9, .8, fc="none", ec=INK, lw=.45, zorder=8.5))
    ax.plot([uu + 1, uu + 2], [29, 29], color=PAPER, lw=1.3, zorder=8.6)

# hidroterapia: tinas en batería
b = P["hidro"]
draw_poly(b["poly"], b)
for k in range(5):
    ax.add_patch(Rectangle((-55.5 + k * 2.9, 15.2), 2.0, 2.8, fc="none", ec=line_of(b), lw=.5, zorder=8.5,
                           joinstyle="round"))
ax.plot([-57, -41], [13.3, 13.3], color=line_of(b), lw=.6, zorder=8.5)
ax.plot([-49, -49], [8, 13.3], color=line_of(b), lw=.6, zorder=8.5)

# lavandería, establo, talleres
b = P["lavanderia"]; draw_poly(b["poly"], b)
ax.plot([43, 43], [27, 36], color=line_of(b), lw=.6, zorder=8)
for k in range(5):
    ax.add_patch(Rectangle((30.5 + k * 2.4, 32.5), 1.8, 2.6, fc="none", ec=line_of(b), lw=.4, zorder=8))
ax.add_patch(Wedge((50, 31.5), 3.0, 0, 360, fc="none", ec=line_of(b), lw=.6, zorder=8))
b = P["establo"]; draw_poly(b["poly"], b)
for v in (11, 14):
    ax.plot([47, 57], [v, v], color=line_of(b), lw=.4, zorder=8.5)
b = P["talleres"]; draw_poly(b["poly"], b)
ax.plot([35, 35], [8, 17], color=line_of(b), lw=.6, zorder=8)
for k in range(3):
    ax.add_patch(Rectangle((27.5 + k * 2.4, 10), 1.6, 3.2, fc="none", ec=line_of(b), lw=.4, zorder=8))

# galerías cubiertas (piso de ladrillo, techo de teja sobre pies derechos)
for g in GALLERIES:
    ax.add_patch(Polygon(g, fc="#e4cfa9", ec=INK, lw=.6, ls=(0, (2, 1)), zorder=6.8))

# Pabellón Nuevo (1972), en H
b = P["agudos"]
draw_poly(b["poly"], b)
lc = line_of(b)
for (v_lo, v_hi) in ((-32, -20), (4, 16)):
    cv = (v_lo + v_hi) / 2
    ax.plot([78, 142], [cv - 1.2, cv - 1.2], color=lc, lw=.5, zorder=8)
    ax.plot([78, 142], [cv + 1.2, cv + 1.2], color=lc, lw=.5, zorder=8)
    for uu in np.arange(82, 142, 4):
        if not 104 <= uu <= 116:
            ax.plot([uu, uu], [v_lo, cv - 1.2], color=lc, lw=.45, zorder=8)
            ax.plot([uu, uu], [cv + 1.2, v_hi], color=lc, lw=.45, zorder=8)
ax.text(110, -8, "estación de\nenfermería", fontsize=6, color=lc, ha="center", va="center", style="italic", zorder=9)

# tanque, consulta externa, cementerio
b = P["tanque"]; draw_poly(b["poly"], b)
ax.add_patch(Circle((60, 70), 2.5, fc="none", ec=line_of(b), lw=.5, zorder=8))
ax.plot([60, 40], [65, 40.5], color="#5f87a0", lw=.8, ls=(0, (3, 2)), zorder=5)
b = P["consulta"]; draw_poly(b["poly"], b)
for uu in (27, 32, 46, 51):
    ax.plot([uu, uu], [-80, -68 if 32 <= uu <= 46 else -58], color=line_of(b), lw=.5, zorder=8)
ax.plot([22, 56], [-74, -74], color=line_of(b), lw=.5, zorder=8)
ax.add_patch(Polygon(rect(32, -68, 46, -58), fc="#cfd3ad", ec=INK, lw=.6, zorder=7))
ax.plot([39, 39, 12], [-80, -84, -84], color="#e6d9bf", lw=3, zorder=3)
b = P["cementerio"]
ax.add_patch(Polygon(b["poly"], fc="#d7d0b4", ec=INK, lw=1.8, zorder=6))
ax.add_patch(Polygon(b["poly"], fc="none", hatch="////", ec="#2b2118", lw=0, alpha=.45, zorder=6.1))
for uu in np.arange(-109, -84, 3.2):
    for v in np.arange(3, 27, 4.2):
        if abs(uu + 97) > 2 or v > 20:
            ax.plot([uu, uu], [v - .9, v + .9], color=INK, lw=.6, zorder=7)
            ax.plot([uu - .55, uu + .55], [v + .35, v + .35], color=INK, lw=.6, zorder=7)
ax.add_patch(Rectangle((-99, 22), 4, 5, fc="#c79f6c", ec=INK, lw=.8, zorder=7))
ax.plot([-97, -97, -60], [-2, -8, -8], color="#e6d9bf", lw=2.2, zorder=3)

# números de recinto
anchor = {"claustro": (-14, 11), "capilla": (0, 24.5), "agudos": (110, 10), "consulta": (27, -63),
          "cementerio": (-97, 14), "celdas": (-42, 32.6), "porteria_o": (-8, -36.3), "tanque": (60, 70),
          "hidro": (-45, 10.5), "admin": (-6, -24.5), "lavanderia": (38, 30), "establo": (52, 16),
          "talleres": (40, 12.5), "h1": (-42, -32), "h2": (-42, 0), "m1": (42, -32), "m2": (42, 0)}
for key, b in P.items():
    ax.text(*anchor[key], str(b["n"]), fontsize=8.2, weight="bold", color="white", ha="center", va="center",
            zorder=12, bbox=dict(boxstyle="circle,pad=.22", fc="#7a2e1f", ec="white", lw=.8))

EXTRA = [("Huerta en terrazas", 1890, "papa, haba, cubios; la trabajaban los internos", "huerta terapéutica", (-30, 70)),
         ("Cancha múltiple", 1985, "", "deporte y fiesta de Santa Dimpna (15 de mayo)", (95, -60)),
         ("Parqueadero", 2014, "", "visitas y ambulancia", (-29, -72))]
for k, (name, year, was, now, pos) in enumerate(EXTRA, len(B) + 1):
    ax.text(*pos, str(k), fontsize=8.2, weight="bold", color="white", ha="center", va="center", zorder=12,
            bbox=dict(boxstyle="circle,pad=.22", fc="#7a2e1f", ec="white", lw=.8))

# rótulos grandes
ax.text(0, -50, "ALAMEDA DE CIPRESES", fontsize=7, ha="center", va="center", color=SOFT, rotation=90,
        style="italic", zorder=9)
ax.text(*ROAD[len(ROAD) // 3], "camino viejo\na la vía de Pasca", fontsize=7.5, ha="center", va="center",
        color=SOFT, style="italic", zorder=9, bbox=dict(fc=PAPER, ec="none", alpha=.85, pad=1))

# cotas de nivel (respecto a la puerta)
for (uu, vv) in [(0, -40), (0, 0), (0, 35), (-42, -29), (42, -29), (-42, 30), (110, -8), (39, -78), (-97, 14), (-6, 90)]:
    dz = float(z(uu, vv)) - Z0
    ax.plot(uu + 3.5, vv - 3.5, marker="+", ms=5, color=INK, mew=.7, zorder=10)
    ax.text(uu + 4.5, vv - 4.3, f"{dz:+.1f}".replace(".", ","), fontsize=6.2, color=INK, zorder=10,
            bbox=dict(fc=PAPER, ec="none", alpha=.8, pad=.3))

# escala gráfica y norte
x0b, y0b = U0 + 8, V0 + 8
for k in range(5):
    ax.add_patch(Rectangle((x0b + k * 10, y0b), 10, 1.8, fc=INK if k % 2 == 0 else PAPER, ec=INK, lw=.6, zorder=12))
for k in (0, 10, 20, 30, 40, 50):
    ax.text(x0b + k, y0b + 3.2, f"{k}", fontsize=7, ha="center", zorder=12)
ax.text(x0b + 56, y0b + .9, "m", fontsize=7, va="center", zorder=12)
north = np.array([T[1], N[1]]) / np.hypot(T[1], N[1])       # el norte geográfico en el marco del plano
nc_ = np.array([U1 - 14, V1 - 22])
ax.add_patch(Circle(nc_, 9, fc=PAPER, ec=INK, lw=.8, zorder=12))
ax.add_patch(FancyArrow(*(nc_ - north * 7), *(north * 12), width=1.4, head_width=4.5, head_length=4.5,
                        length_includes_head=True, color=INK, zorder=13))
ax.text(*(nc_ + north * 13), "N", fontsize=12, weight="bold", ha="center", va="center", zorder=13)
ax.text(nc_[0], nc_[1] - 13, "↓ hacia el pueblo\n(Plaza de la Luna, 2,0 km)", fontsize=6.5, ha="center",
        va="top", color=SOFT, zorder=13)

# ------------------------------------------------------------ cabecera
fig.text(0.015, 0.965, "ASILO DE SANTA DIMPNA", fontsize=30, weight="bold", fontfamily="serif", color="#3b2f22")
fig.text(0.015, 0.935, "Planta general del conjunto en 2025 · Quillacocha, Páramo de Sumapaz · "
         f"cota de la puerta {Z0:,.0f} m s. n. m. · curvas de nivel reales cada metro".replace(",", "."),
         fontsize=11, style="italic", color="#5c4a35")

# ------------------------------------------------------------ emplazamiento (recuadro)
ins = fig.add_axes([0.685, 0.60, 0.30, 0.30])
ins.set_facecolor(PAPER)
IU0, IU1, IV0, IV1 = -620, 260, -470, 300
iu, iv = np.meshgrid(np.linspace(IU0, IU1, 260), np.linspace(IV0, IV1, 230))
iz = z(iu, iv)
il = np.arange(math.floor(iz.min() / 5) * 5, iz.max() + 5, 5)
ins.contour(iu, iv, iz, levels=[l for l in il if l % 25], colors="#c3b398", linewidths=.35)
ics = ins.contour(iu, iv, iz, levels=[l for l in il if l % 25 == 0], colors="#9a876b", linewidths=.8)
ins.clabel(ics, fmt=lambda l: f"{l:.0f}", fontsize=6, colors="#8a7659")
ins.plot(*PASCA.T, color="#b0563a", lw=2.4)
ins.plot(*ROAD.T, color="#5b4a37", lw=1.2)
ins.plot([0, 0], [-96, -40], color="#5b4a37", lw=1.2)
ins.add_patch(Polygon(rect(-60, -40, 60, 40), fc="#a8744a", ec=INK, lw=.8))
ins.add_patch(Polygon(rect(78, -32, 142, 16), fc="#835034", ec=INK, lw=.6))
vis = [k for k, (a, b) in enumerate(PASCA) if IU0 + 60 < a < IU1 - 60 and IV0 + 40 < b < IV1 - 40]
k_lbl = vis[len(vis) // 2] if vis else k_near
ins.text(*PASCA[k_lbl], "vía a Pasca", fontsize=7.5, color="#b0563a", weight="bold", ha="center",
         bbox=dict(fc=PAPER, ec="none", pad=.8, alpha=.9))
ins.annotate("al centro de Quillacocha\n(2,0 km)", xy=(0, IV0 + 10), xytext=(0, IV0 + 110), fontsize=7,
             ha="center", color=INK, arrowprops=dict(arrowstyle="->", color=INK, lw=.8))
ins.set_xlim(IU0, IU1); ins.set_ylim(IV0, IV1); ins.set_aspect("equal")
ins.set_xticks([]); ins.set_yticks([])
for s in ins.spines.values():
    s.set_color(INK); s.set_linewidth(.8)
ins.set_title("EMPLAZAMIENTO · la loma del asilo (curvas cada 5 m)", fontsize=9, fontfamily="serif",
              weight="bold", color="#3b2f22", loc="left")

# ------------------------------------------------------------ leyenda y cuadro de recintos
lg = fig.add_axes([0.685, 0.03, 0.30, 0.555]); lg.axis("off"); lg.set_xlim(0, 1); lg.set_ylim(0, 1)
lg.text(0, .985, "ÉPOCA DE CONSTRUCCIÓN", fontsize=9.5, weight="bold", fontfamily="serif", color="#3b2f22", va="top")
for k, (_, _, col, txt) in enumerate(ERAS):
    y = .94 - k * .033
    lg.add_patch(Rectangle((0, y - .011), .05, .022, fc=col, ec=INK, lw=.6))
    lg.text(.07, y, txt, fontsize=8.3, va="center", color=INK)
y = .94 - 4 * .033
lg.add_patch(Rectangle((0, y - .011), .05, .022, fc="#d8ccb1", ec=INK, lw=.6, hatch="////"))
lg.text(.07, y, "rayado: sin uso en 2025", fontsize=8.3, va="center", color=INK)

lg.text(0, .775, "RECINTOS · uso original → uso en 2025", fontsize=9.5, weight="bold", fontfamily="serif",
        color="#3b2f22", va="top")
rows = [(b["n"], b["name"], b["year"], b["was"], b["now"], b["used"]) for b in B if b["name"]]
rows += [(k, n, y_, was, now, True) for k, (n, y_, was, now, _) in enumerate(EXTRA, len(B) + 1)]
yy = .735
for n_, name, year, was, now, used in rows:
    lg.text(0, yy, f"{n_:>2}", fontsize=8, weight="bold", color="#7a2e1f", va="top", ha="left")
    lg.text(.05, yy, f"{name} ({year})", fontsize=8, weight="bold", color=INK, va="top")
    desc = (f"{was} → {now}" if was else now)
    lg.text(.05, yy - .0185, desc, fontsize=7.2, color=SOFT if used else "#7a2e1f", va="top", style="italic")
    yy -= .0368

fig.text(0.985, 0.008, "Relieve real (SRTM / AWS Terrain Tiles); ubicación tomada de la simulación de la ciudad "
         f"(semilla {DATA['semilla']}). Edificios, fechas y usos: diseño ficticio.", fontsize=7, color="#5c4a35",
         ha="right")

out = os.path.join(HERE, "asilo_santa_dimpna_plano.png")
fig.savefig(out, dpi=150, facecolor=PAPER)
print("Guardado:", out, "· cota de la puerta", round(Z0), "m · desnivel capilla–puerta",
      round(float(z(0, 35)) - Z0, 1), "m")
