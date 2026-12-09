"""Plan view of the Great Hall (Grote Zaal) of the Royal Concertgebouw, Amsterdam (opened 1888).

Approximate published interior dimensions, about 44 m long and 28 m wide, the classic 'shoebox'. These are
not surveyed drawings. The model keeps what matters for low-frequency sound in plan:
  * the rectangular box;
  * chamfered rear corners behind the stage, where the organ and the choir stairs sit;
  * an absorbing audience floor;
  * a lightly absorbing choir tier on the stage.
Balconies, the ceiling and the third dimension are not represented: this is a 2-D model, stated as such.
"""
from dataclasses import dataclass, field

import numpy as np

LX, LY = 44.0, 28.0
CHAMFER = (5.0, 4.0)                      # rear-corner cut behind the stage (x, y extent, m)
STAGE_X = 13.0                            # stage front edge
AUDIENCE = (15.0, 43.0, 1.0, 27.0)        # x0, x1, y0, y1 of the absorbing audience floor
CHOIR = (0.6, 5.5, 5.0, 23.0)             # choir tier on the stage
SEATS_X = np.arange(17.0, 41.5, 3.0)      # 9 x 9 listener grid
SEATS_Y = np.linspace(3.0, 25.0, 9)

# Panels: candidate low-frequency absorbers along the side and rear walls. Their strengths are what the
# adjoint optimisation designs.
PANEL_DEPTH = 0.75
SIDE_PANELS = np.linspace(14.0, 44.0, 13)  # 12 panels per side wall, 2.5 m each
REAR_PANELS = np.linspace(2.0, 26.0, 7)    # 6 panels on the rear wall

SOURCES = {
    # Matthaus-Passion: Chorus/Orchestra I and II, antiphonal, left and right of the stage axis
    "bach": [(7.0, 8.5), (7.0, 19.5)],
    # four grand pianos in a shallow arc (the Canto Ostinato stage layout)
    "four_pianos": [(10.0, 8.0), (7.5, 12.0), (7.5, 16.0), (10.0, 20.0)],
}


def inside(xc, yc):
    """Air region: the box minus the two rear chamfers."""
    cx, cy = CHAMFER
    ok = (xc > 0) & (xc < LX) & (yc > 0) & (yc < LY)
    ok &= ~((xc / cx + yc / cy) < 1.0)
    ok &= ~((xc / cx + (LY - yc) / cy) < 1.0)
    return ok


def _box(xc, yc, b):
    return (xc > b[0]) & (xc < b[1]) & (yc > b[2]) & (yc < b[3])


def panel_id(xc, yc):
    pid = np.full(xc.shape, -1, np.int32)
    k = 0
    for side in (0, 1):
        band = (yc < PANEL_DEPTH) if side == 0 else (yc > LY - PANEL_DEPTH)
        for a, b in zip(SIDE_PANELS[:-1], SIDE_PANELS[1:]):
            pid[band & (xc >= a) & (xc < b)] = k
            k += 1
    band = xc > LX - PANEL_DEPTH
    for a, b in zip(REAR_PANELS[:-1], REAR_PANELS[1:]):
        pid[band & (yc >= a) & (yc < b) & (pid < 0)] = k
        k += 1
    return pid


N_PANELS = 2 * (len(SIDE_PANELS) - 1) + len(REAR_PANELS) - 1


@dataclass
class Grid:
    dx: float
    nx: int
    ny: int
    am: np.ndarray            # air mask, cells
    mx: np.ndarray            # open x-faces (air on both sides)
    my: np.ndarray
    sig_cell: np.ndarray      # base damping at cells (1/s)
    sx: np.ndarray            # base damping at faces
    sy: np.ndarray
    pid_x: np.ndarray
    pid_y: np.ndarray
    seats: np.ndarray         # (n, 2) int cell indices
    meta: dict = field(default_factory=dict)

    def cell_xy(self):
        i, j = np.meshgrid(np.arange(self.nx), np.arange(self.ny), indexing="ij")
        return (i + 0.5) * self.dx, (j + 0.5) * self.dx

    def source_weights(self, pts, radius=None):
        """Smooth (Gaussian) volume sources, each normalised to unit integral over the air."""
        xc, yc = self.cell_xy()
        r = radius or max(1.5 * self.dx, 0.25)
        w = []
        for (x0, y0) in pts:
            g = np.exp(-((xc - x0) ** 2 + (yc - y0) ** 2) / (2 * r * r)) * self.am
            w.append(g / (g.sum() * self.dx ** 2))
        return np.array(w)


def build(dx, sigma_audience=11.5, sigma_choir=3.0, box=False, panels=True):
    """Rasterise the hall at spacing dx. box=True gives the bare rigid rectangle (for the mode gate)."""
    nx, ny = int(round(LX / dx)), int(round(LY / dx))
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    xc, yc = (i + 0.5) * dx, (j + 0.5) * dx
    am = np.ones((nx, ny)) if box else inside(xc, yc).astype(float)
    sig = np.zeros((nx, ny))
    if not box:
        sig[_box(xc, yc, AUDIENCE)] = sigma_audience
        sig[_box(xc, yc, CHOIR)] = sigma_choir
        sig *= am
    mx = np.zeros((nx + 1, ny))
    mx[1:nx] = am[:-1] * am[1:]
    my = np.zeros((nx, ny + 1))
    my[:, 1:ny] = am[:, :-1] * am[:, 1:]
    sx = np.zeros((nx + 1, ny))
    sx[1:nx] = 0.5 * (sig[:-1] + sig[1:])
    sy = np.zeros((nx, ny + 1))
    sy[:, 1:ny] = 0.5 * (sig[:, :-1] + sig[:, 1:])
    fxi, fxj = np.meshgrid(np.arange(nx + 1), np.arange(ny), indexing="ij")
    fyi, fyj = np.meshgrid(np.arange(nx), np.arange(ny + 1), indexing="ij")
    if panels and not box:
        pid_x = panel_id(fxi * dx, (fxj + 0.5) * dx) * (mx > 0) + (-1) * (mx == 0)
        pid_y = panel_id((fyi + 0.5) * dx, fyj * dx) * (my > 0) + (-1) * (my == 0)
    else:
        pid_x = np.full(mx.shape, -1)
        pid_y = np.full(my.shape, -1)
    sx_, sy_ = np.meshgrid(SEATS_X, SEATS_Y, indexing="ij")
    seats = np.stack([(sx_.ravel() / dx).astype(int), (sy_.ravel() / dx).astype(int)], 1)
    return Grid(dx, nx, ny, am, mx, my, sig, sx, sy, pid_x.astype(np.int32), pid_y.astype(np.int32), seats,
                meta={"Lx": LX, "Ly": LY, "box": box, "sigma_audience": sigma_audience, "sigma_choir": sigma_choir})
