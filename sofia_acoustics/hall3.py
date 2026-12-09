"""3-D model of the Grote Zaal of the Concertgebouw, Amsterdam, with every ticketed seat.

Axes: X along the hall from the organ wall (0) to the rear wall (44 m), Y across (0 = audience's left, 28 m),
Z up from the parterre floor (0) to the ceiling (17 m).

SOURCES OF EACH NUMBER
* 44 x 28 x 17 m interior, and 2.2 s reverberation with audience: published figures (Wikipedia, citing
  Concertgebouw NV). These are the only acoustic targets.
* Plan position of all 1,954 seats, the sections, rows and price zones: the orchestra's own public seat map
  for 28 Jan 2027, scaled so the hall outline spans 44 x 28 m (data/tickets).
* ESTIMATES, not from drawings: stage and riser heights, podium-bench rise, balcony floor heights, slab
  thickness, organ case. They are named constants below so they can be replaced by surveyed values.
* ASSUMPTION: American orchestral seating (violins I and II on the conductor's left, cellos front right,
  basses behind them), soloist at the conductor's left. Every instrument group is an omnidirectional source.
"""
import json
import os
from dataclasses import dataclass

import numpy as np

LX, LY, LZ = 44.0, 28.0, 17.0
SVG_X0, SVG_Y0, SVG_W, SVG_L = -42.0, -40.0, 1258.0, 1940.0   # hall outline on the ticket map

# ---- ESTIMATES (vertical structure) ----
STAGE_FRONT = 15.4          # m from the organ wall (ticket map)
STAGE_H = 1.4               # stage height at the front edge
RISER_RATE = 0.25           # risers climb 0.25 m per metre towards the back of the orchestra
RISER_MAX = 2.9
ORCH_Y = (9.8, 18.2)        # orchestra floor between the podium benches, behind X = 12.5
PODIUM_Z0, PODIUM_RATE, PODIUM_ZMAX = 1.9, 0.58, 7.0   # bench floor = Z0 + RATE * (11.6 - X)
BALC_Z, BALC_SLAB = 4.6, 0.4
SIDE_BALC_Y, SIDE_BALC_X = 3.5, (17.0, 36.0)
REAR_BALC_X = 39.2          # rear balcony front edge (ticket map: first row at X 39.6, rows ~0.7 m apart)
REAR_RISE = 0.45            # per row
ORGAN = (0.0, 2.2, 10.0, 18.0, 6.0, 16.0)   # X0, X1, Y0, Y1, Z0, Z1 of the organ case (solid)
EAR = 1.15                  # seated ear height above the seat floor
SEAT_LAYER = 1.0            # occupied-seat absorbing layer thickness

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---- orchestra (X, Y, Z above the local floor) ----
GROUPS = ["Soloist (violin)", "Violins I", "Violins II", "Violas", "Cellos", "Double basses",
          "Woodwinds", "Brass", "Timpani"]
ORCH = {
    0: [(14.6, 12.4, 1.5)],
    1: [(14.0, 10.6, 1.0), (13.2, 8.6, 1.0), (12.6, 11.4, 1.0)],
    2: [(11.6, 8.2, 1.0), (11.0, 11.0, 1.0)],
    3: [(12.2, 15.6, 1.0), (11.2, 17.0, 1.0)],
    4: [(13.6, 17.6, 0.7), (12.8, 19.6, 0.7)],
    5: [(13.4, 21.0, 1.0), (12.2, 18.0, 1.0)],      # v3.1: was (10.2, 20.6), (9.2, 21.4), on the Podium R bench among the seats
    6: [(10.0, 12.6, 1.1), (10.0, 15.4, 1.1), (9.0, 13.2, 1.1), (9.0, 14.8, 1.1)],
    7: [(8.0, 11.6, 1.2), (8.0, 12.8, 1.2), (7.6, 15.6, 1.2), (7.6, 17.0, 1.2)],
    8: [(6.6, 14.0, 1.0)],
}
CONDUCTOR = (14.8, 14.0)


def stage_floor(X, Y):
    """Height of the stage / riser / podium floor at (X, Y); 0 on the parterre."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    z = np.where(X < STAGE_FRONT, np.minimum(STAGE_H + RISER_RATE * np.clip(12.0 - X, 0, None), RISER_MAX), 0.0)
    bench = (X < 12.9) & ((Y < ORCH_Y[0]) | (Y > ORCH_Y[1]))
    zb = np.clip(PODIUM_Z0 + PODIUM_RATE * (11.6 - X), PODIUM_Z0, PODIUM_ZMAX)
    return np.where(bench, np.maximum(z, zb), z)


def svg_to_m(xs, ys):
    return (np.asarray(ys) - SVG_Y0) * LX / SVG_L, (np.asarray(xs) - SVG_X0) * LY / SVG_W


SECTION_NAMES = {"SEID-360613": "Zaal front L", "SEID-360614": "Zaal front R", "SEID-360612": "Zaal rear L",
                 "SEID-360615": "Zaal rear R", "SEID-360616": "Rear balcony L", "SEID-360621": "Rear balcony R",
                 "SEID-360617": "Side balcony L", "SEID-360620": "Side balcony R", "SEID-360618": "Podium L",
                 "SEID-360619": "Podium R"}
SECTION_KIND = {"Zaal": "parterre", "Rear": "rear balcony", "Side": "side balcony", "Podium": "podium"}


def load_seats(event="111543"):
    d = json.load(open(os.path.join(ROOT, "data", "tickets", f"seats_{event}.json")))
    seats = d["seats"]
    X, Y = svg_to_m([s["x"] for s in seats], [s["y"] for s in seats])
    Z = np.zeros(len(seats))
    for q, s in enumerate(seats):
        nm = SECTION_NAMES[s["section"]]
        r = int(s["row"])
        if nm.startswith("Zaal"):
            Z[q] = 0.0
        elif nm.startswith("Side"):
            Z[q] = BALC_Z + 0.3 * (r - 1)
        elif nm.startswith("Rear"):
            Z[q] = BALC_Z + REAR_RISE * (r - 1)
        else:
            Z[q] = float(stage_floor(X[q], Y[q]))
        s["name"] = nm
        s["kind"] = SECTION_KIND[nm.split()[0]]
    return seats, np.stack([X, Y, Z + EAR], 1), Z


@dataclass
class Grid3:
    dx: float
    nx: int
    ny: int
    nz: int
    am: np.ndarray       # air mask (float32, 1 = air)
    sig: np.ndarray      # damping per cell (1/s)
    floor_k: np.ndarray  # (nx, ny) index of the first air cell above the local floor + ear height (for slices)
    beta: np.ndarray = None   # boundary-impedance term per air cell, sum_f Y_f / dx (1/(Pa s)); None = rigid

    def cell(self, pts):
        return np.clip((np.asarray(pts) / self.dx).astype(int), 0, [self.nx - 1, self.ny - 1, self.nz - 1])

    def source_cells(self, group, radius=None):
        """Cells and weights (unit integral per group) for one instrument group: Gaussians round each player
        position, radius ~ 1.5 cells, restricted to air."""
        r = radius or 1.5 * self.dx
        cells, wts = [], []
        for (x, y, h) in ORCH[group]:
            z = float(stage_floor(x, y)) + h
            c = np.array([x, y, z])
            lo = np.floor((c - 3 * r) / self.dx).astype(int)
            hi = np.ceil((c + 3 * r) / self.dx).astype(int)
            for i in range(lo[0], hi[0] + 1):
                for j in range(lo[1], hi[1] + 1):
                    for k in range(lo[2], hi[2] + 1):
                        if 0 <= i < self.nx and 0 <= j < self.ny and 0 <= k < self.nz and self.am[i, j, k] > 0:
                            p = (np.array([i, j, k]) + 0.5) * self.dx
                            w = np.exp(-np.sum((p - c) ** 2) / (2 * r * r))
                            if w > 1e-4:
                                cells.append((i, j, k))
                                wts.append(w)
        w = np.array(wts)
        w = w / (w.sum() * self.dx ** 3)
        return np.array(cells, np.int32), w


RHO_C = 1.2 * 343.0


def impedance_beta(am, ys, sides, dx):
    """beta = sum over the closed faces of each air cell of Y_f / dx (dsl3). A face is closed when the
    neighbour is solid (Y_f = ys of that solid cell) or lies outside the grid (Y_f = sides[x0, x1, y0, y1, z0, z1]).
    Admittances in m/(Pa s). Built axis by axis in float32 to keep memory at one extra grid."""
    air = am > 0
    b = np.zeros(am.shape, np.float32)
    for ax in range(3):
        n = am.shape[ax]
        def sl(a, b_):
            idx = [slice(None)] * 3
            idx[ax] = slice(a, b_)
            return tuple(idx)
        # neighbour at +1: cells 0..n-2 look at 1..n-1
        nb_solid = ~air[sl(1, n)]
        b[sl(0, n - 1)] += np.where(air[sl(0, n - 1)] & nb_solid, ys[sl(1, n)], 0)
        nb_solid = ~air[sl(0, n - 1)]
        b[sl(1, n)] += np.where(air[sl(1, n)] & nb_solid, ys[sl(0, n - 1)], 0)
        b[sl(0, 1)] += np.where(air[sl(0, 1)], sides[2 * ax], 0)
        b[sl(n - 1, n)] += np.where(air[sl(n - 1, n)], sides[2 * ax + 1], 0)
    b /= dx
    return b


def build(dx, sigma_audience=8.0, sigma_orchestra=None, box=False, surface=None):
    """surface (v3.2): None keeps the v3.1 model (rigid walls, volumetric audience drag sigma_audience).
    A dict {"wall": xi, "ceiling": xi, "audience": xi} of normalised admittances xi = rho c / Z switches to
    locally reacting impedance boundaries: every wall, slab, stage and organ face gets xi_wall, the ceiling
    xi_ceiling, and the occupied seats become solid 1 m blocks whose faces get xi_audience. No damping
    touches the air (sigma_audience is ignored; the orchestra layer defaults to 0)."""
    nx, ny, nz = int(round(LX / dx)), int(round(LY / dx)), int(round(LZ / dx))
    xs, ys, zs = ((np.arange(n) + 0.5) * dx for n in (nx, ny, nz))
    X, Y, Z = xs[:, None, None], ys[None, :, None], zs[None, None, :]          # broadcast, not materialised
    X2, Y2 = np.meshgrid(xs, ys, indexing="ij")
    am = np.ones((nx, ny, nz), np.float32)
    sig = np.zeros((nx, ny, nz), np.float32)
    full = lambda m: np.broadcast_to(m, am.shape)
    if not box:
        zf = stage_floor(X2, Y2)[:, :, None]
        am[full(Z < zf)] = 0
        ox0, ox1, oy0, oy1, oz0, oz1 = ORGAN
        am[full((X < ox1) & (Y > oy0) & (Y < oy1) & (Z > oz0) & (Z < oz1))] = 0
        # side balconies: slab under the seat rows, rising 0.3 m per row towards the wall
        for side in (0, 1):
            yy = Y if side == 0 else LY - Y
            fl = BALC_Z + 0.3 * np.clip(np.floor((SIDE_BALC_Y - yy) / 0.95), 0, 2)
            m = (yy < SIDE_BALC_Y) & (X > SIDE_BALC_X[0]) & (X < SIDE_BALC_X[1]) & (Z > BALC_Z - BALC_SLAB) & (Z < fl)
            am[full(m)] = 0
        # rear balcony: stepped, 0.7 m per row, slab starting 1 m in front of the first row
        fl = BALC_Z + REAR_RISE * np.clip(np.floor((X - REAR_BALC_X) / 0.7), 0, 5)
        am[full((X > REAR_BALC_X - 1.0) & (Z > BALC_Z - BALC_SLAB) & (Z < fl))] = 0
        # occupied seats: an absorbing layer above every seated floor
        seats, ears, zfl = load_seats()
        occ = np.zeros((nx, ny), bool)
        lay = np.zeros((nx, ny), np.float32)
        kcap = np.full((nx, ny), nz, np.int32)   # v3.2: highest block cell, at least one free cell under every ear
        ij = np.clip((ears[:, :2] / dx).astype(int), 0, [nx - 1, ny - 1])
        R = max(1, int(round(0.45 / dx)))
        for (i, j), z0 in zip(ij, zfl):
            sl = (slice(max(i - R, 0), i + R + 1), slice(max(j - R, 0), j + R + 1))
            # v3.1: overlapping patches keep the LOWEST seat floor, so on a sloped bench a neighbour's higher
            # floor can no longer lift the layer over this seat's ear (ear 1.15 m, layer 1.0 m)
            lay[sl] = np.where(occ[sl], np.minimum(lay[sl], z0), z0)
            kcap[sl] = np.minimum(kcap[sl], int((z0 + EAR) / dx) - 2)
            occ[sl] = True
        L3 = occ[:, :, None] & (Z >= lay[:, :, None]) & (Z < lay[:, :, None] + SEAT_LAYER)
        if surface is None:
            sig[full(L3) & (am > 0)] = sigma_audience
        else:
            kk = np.arange(nz)[None, None, :]
            aud = full(L3 & (kk <= kcap[:, :, None])) & (am > 0)    # seat blocks: solid, absorbing faces, never touching an ear cell
            am[aud] = 0
        # the orchestra itself (players and chairs) on the stage floor, lighter
        so = (0.5 * sigma_audience if surface is None else 0.0) if sigma_orchestra is None else sigma_orchestra
        # v3.1: not on the podium benches (seated audience there, already covered by the seat layer)
        bench = ((X2 < 12.9) & ((Y2 < ORCH_Y[0]) | (Y2 > ORCH_Y[1])))[:, :, None]
        orch = (X < STAGE_FRONT) & (X > 5.5) & (Y > 4.5) & (Y < 23.5) & (Z >= zf) & (Z < zf + 1.3) & (am > 0) & (sig == 0) & ~bench
        sig[full(orch)] = so
    # ear-height slice index for visualisation: local floor + ear height
    zf2 = stage_floor(X2, Y2) if not box else np.zeros((nx, ny))
    fk = np.clip(((zf2 + EAR) / dx).astype(int), 0, nz - 1).astype(np.int32)
    beta = None
    if surface is not None:
        yw, yc = surface["wall"] / RHO_C, surface.get("ceiling", surface["wall"]) / RHO_C
        ys = np.full(am.shape, yw, np.float32)
        if not box:
            ys[aud] = surface["audience"] / RHO_C
            del aud
        beta = impedance_beta(am, ys, (yw, yw, yw, yw, yw, yc), dx)
        del ys
    return Grid3(dx, nx, ny, nz, am, sig, fk, beta)
