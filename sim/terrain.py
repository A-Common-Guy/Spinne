"""Tiled training terrain: one column per terrain type, one row per difficulty level.

Robots start at a tile centre and walk outwards, so "stairs_up"/"hill_up" tiles are pits
(you climb out) and "stairs_down"/"hill_down" tiles are mounds (you climb down).
"""
import numpy as np

TYPES = ("rough", "hill_down", "hill_up", "stairs_up", "stairs_down", "blocks")
CELL = 0.015          # m per height sample
TILE = 3.0            # m, tile edge
PLATFORM = 0.3        # m, flat start area half-width
STEP_DEPTH = 0.15     # m, stair tread
MAX = {"rough": 0.05, "hill": 35.0, "stairs": 0.09, "blocks": 0.08}


def difficulty(kind: str, frac: float) -> float:
    """Physical difficulty of a tile at curriculum fraction frac in [0, 1]:
    rough -> noise amplitude (m), hill -> slope (deg), stairs/blocks -> step height (m)."""
    if kind == "rough":
        return MAX["rough"] * frac
    if kind.startswith("hill"):
        return MAX["hill"] * frac
    if kind.startswith("stairs"):
        return 0.005 + (MAX["stairs"] - 0.005) * frac
    return MAX["blocks"] * frac


def describe(kind: str, frac: float) -> str:
    v = difficulty(kind, frac)
    return f"{v:.0f} deg" if kind.startswith("hill") else f"{v * 100:.1f} cm"


def _tile(kind, frac, n, rng):
    c = (np.arange(n) - (n - 1) / 2) * CELL
    x, y = np.meshgrid(c, c, indexing="ij")
    d = np.maximum(np.abs(x), np.abs(y))             # square "radius" from the tile centre
    out = np.maximum(d - PLATFORM, 0.0)
    v = difficulty(kind, frac)
    if kind == "rough":
        k = 5                                        # control points every 7.5 cm, bilinear in between
        coarse = rng.uniform(-v, v, (n // k + 2, n // k + 2))
        f = np.arange(n) / k
        i0 = f.astype(int)
        t = f - i0
        rows = coarse[i0] * (1 - t)[:, None] + coarse[i0 + 1] * t[:, None]
        return rows[:, i0] * (1 - t)[None, :] + rows[:, i0 + 1] * t[None, :]
    if kind in ("hill_down", "hill_up"):
        h = np.tan(np.radians(v)) * out
        return h if kind == "hill_up" else -h
    if kind in ("stairs_up", "stairs_down"):
        h = v * np.ceil(out / STEP_DEPTH - 1e-9)
        return h if kind == "stairs_up" else -h
    k = 10                                           # blocks: 15 cm squares at random heights
    coarse = rng.choice([-1.0, -0.5, 0.0, 0.5, 1.0], (n // k + 1, n // k + 1)) * v
    return np.where(out > 0, np.kron(coarse, np.ones((k, k)))[:n, :n], 0.0)


class Terrain:
    def __init__(self, levels=8, types=TYPES, seed=0):
        rng = np.random.default_rng(seed)
        self.levels, self.types = levels, tuple(types)
        self.n = int(round(TILE / CELL))
        self.h = np.zeros((levels * self.n, len(types) * self.n), dtype=np.float32)   # [ix, iy]
        for i in range(levels):
            for j, kind in enumerate(types):
                self.h[i * self.n:(i + 1) * self.n, j * self.n:(j + 1) * self.n] = _tile(
                    kind, i / max(levels - 1, 1), self.n, rng)
        self.zmin, self.zmax = float(self.h.min()), float(self.h.max())

    def frac(self, level):
        return level / max(self.levels - 1, 1)

    def spec(self):
        nx, ny = self.h.shape
        return dict(nrow=ny, ncol=nx, size_x=(nx - 1) * CELL, size_y=(ny - 1) * CELL,
                    zrange=max(self.zmax - self.zmin, 1e-3), zmin=self.zmin)

    def fill(self, model):
        """Write the heights into a model built with mjcf(design, self.spec())."""
        norm = (self.h - self.zmin) / max(self.zmax - self.zmin, 1e-3)
        model.hfield_data[:] = norm.T.ravel()        # MuJoCo stores rows along y

    def centre(self, level, kind_idx):
        return (np.asarray(level) + 0.5) * self.n * CELL, (np.asarray(kind_idx) + 0.5) * self.n * CELL

    def height(self, x, y):
        """Terrain height at world (x, y), nearest sample."""
        i = np.clip(np.rint(np.asarray(x) / CELL).astype(int), 0, self.h.shape[0] - 1)
        j = np.clip(np.rint(np.asarray(y) / CELL).astype(int), 0, self.h.shape[1] - 1)
        return self.h[i, j]

    def height_max(self, x, y, r=0.15):
        """Highest terrain within a square of half-width r: where to drop a robot safely."""
        k = int(round(r / CELL))
        offs = np.arange(-k, k + 1, 2) * CELL
        return np.max([self.height(x + dx, y + dy) for dx in offs for dy in offs], axis=0)
