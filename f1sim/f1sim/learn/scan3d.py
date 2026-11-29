"""3D LiDAR as a policy input: the range image (2026-11-29, a naive first version; the project lead: "3D 라이다 입력받을 수 있는
아키텍처도 나이브하게나 만들어봐"). Structure only: no labels, no side tasks, no hand-made perception, no localisation; the
output (the plan + speed profile) and everything after the scan encoder (memory, trunk, heads) are unchanged.

What the policy reads (`plan_rl` recipe net.scan_input "range_image"): the last N_SCANS frames, 0.1 s apart, each a grid of
H elevation rows x W azimuth columns with 2 channels --
  channel 0 = the nearest range among the beams that fell in the cell / r_max, clipped to 1 (a beam with no return counts 1,
              as the 2D scan's no-return reads range_max);
  channel 1 = 1 where at least one beam fell in the cell this frame, else 0 ("sampled").
  A cell no beam fell in reads (0, 0). Row 0 = the lowest elevation, column 0 = the smallest azimuth. Angles as `lidar.angles`:
  azimuth 0 straight ahead, + to the left; elevation 0 level in the scanner's frame, + up. Stored (frames, 2, H, W) per car,
  half precision (5 mm at 10 m): (B, N_SCANS, 2, H, W).

Parts
  * `RangeGrid`, `PRESETS`, `grid_for_sensor`: the training grid -- a preset ("8x270", "16x360", "16x1024", "32x1024") or a
    rule from a sensor's data sheet (docs/pm/sensors-2026-11-29/lidars3d.yaml), see `grid_for_sensor`.
  * `project`, `RangeProjector`: a beam table (azimuth, elevation per beam) and ranges (B, N) -> the image (B, H, W, 2).
    A rotating multi-channel table that IS the grid (one beam per cell) is a gather; anything else (Livox's non-repetitive
    pattern: one frame's points onto the fixed grid) a scatter-min per cell. Batched, on the GPU.
  * `RangeImageEncoder`: (B, N_SCANS, 2, H, W) -> 256 features (what `ScanEncoder` / `ResScanEncoder` give the trunk).
  * the environment side: `sensor_beam_table` (THE place the coming 3D sensor model connects) and, until it exists, a
    STAND-IN (`StandIn`): a fake range image made from the 2D scan and the car's height. NOT a sensor model -- a smoke-test
    input that only exercises the pipeline; a policy trained on it means nothing for a real 3D sensor. The checkpoint says
    which source it was trained on (`scan_input.source`, `requires_lidar`).

Interface for the sensor model (docs/pm/sim-m6-2026-11-29/DESIGN_sensors.md §2, being built by another worker; nothing in
lidar.py / sim.py is touched here):
    input  -- the beam table: azimuth, elevation [rad] of each beam, (N,) for a fixed table or (B, N) for a per-frame one,
              and the frame's ranges r (B, N) [m] (inf / nan / <= 0 = no return);
    output -- `project(az, el, r, grid)` -> (B, H, W, 2) float32 as above.
  `sensor_beam_table(env)` is the one function that fetches the table from the environment; today it finds none and the
  recipe must say `range_source: "standin"`."""
import math
import re
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

N_FRAMES = 3                 # = plan_policy.N_SCANS (not imported: plan_policy imports this module)
RANGE_CH = 2                 # (range / r_max, sampled)
OUT = 256                    # the features the trunk reads (= plan_policy.ENC_OUT)
#: the training crop of the elevations [deg] (an assumption to revisit once the walls have a height -- today they are
#: infinitely tall in the sim): the scanner sits 0.095-0.125 m up; at -15 deg a beam meets the floor 0.35-0.47 m out (below
#: it: the floor next to the car and the car itself); at +15 deg it is 0.5 m above the floor 1.4-1.5 m out, over every box,
#: hose (0.2-0.33 m) and car (~0.2 m) further away -- only the walls remain up there
TRAIN_EL_DEG = (-15.0, 15.0)
TRAIN_R_MAX = 10.0           # [m] the 2D input's scale (UST-10LX); a longer-ranged sensor reads 'far' beyond it


@dataclass(frozen=True)
class RangeGrid:
    """the image's grid: `rows` x `cols` cells over elevations [el_lo, el_hi] and azimuths [az_lo, az_hi] (deg, cell edges);
    a 360 deg azimuth span wraps (column W-1 is next to column 0); ranges / `r_max` [m]"""
    rows: int
    cols: int
    el_lo: float
    el_hi: float
    az_lo: float
    az_hi: float
    r_max: float = TRAIN_R_MAX

    def __post_init__(self):
        if self.rows < 1 or self.cols < 2 or not self.el_hi > self.el_lo or not self.az_hi > self.az_lo or not self.r_max > 0:
            raise ValueError(f"RangeGrid: rows >= 1, cols >= 2, el_hi > el_lo, az_hi > az_lo, r_max > 0; got {self}")
        if self.az_hi - self.az_lo > 360.0 + 1e-6 or self.el_lo < -90.0 or self.el_hi > 90.0:
            raise ValueError(f"RangeGrid: azimuth span <= 360 deg, elevations within +-90; got {self}")

    @property
    def wrap(self) -> bool:
        return abs((self.az_hi - self.az_lo) - 360.0) < 1e-6

    @property
    def cells(self) -> int:
        return self.rows * self.cols

    def row_el(self) -> torch.Tensor:
        """(H,) the rows' centre elevations [rad]"""
        e = self.el_lo + (torch.arange(self.rows, dtype=torch.float64) + 0.5) * (self.el_hi - self.el_lo) / self.rows
        return torch.deg2rad(e).float()

    def col_az(self) -> torch.Tensor:
        """(W,) the columns' centre azimuths [rad]"""
        a = self.az_lo + (torch.arange(self.cols, dtype=torch.float64) + 0.5) * (self.az_hi - self.az_lo) / self.cols
        return torch.deg2rad(a).float()

    def vector(self) -> List[float]:
        return [float(self.rows), float(self.cols), self.el_lo, self.el_hi, self.az_lo, self.az_hi, self.r_max]

    @staticmethod
    def from_vector(v) -> "RangeGrid":
        v = [float(x) for x in v]
        return RangeGrid(int(round(v[0])), int(round(v[1])), v[2], v[3], v[4], v[5], v[6])

    def to_dict(self) -> Dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict) -> "RangeGrid":
        return RangeGrid(int(d["rows"]), int(d["cols"]), float(d["el_lo"]), float(d["el_hi"]), float(d["az_lo"]),
                         float(d["az_hi"]), float(d.get("r_max", TRAIN_R_MAX)))


#: the training reductions (rays traced per car per frame = cells: the ray count is the simulation's cost). Elevations are the
#: training crop; "8x270" keeps the 2D scanner's 270 deg, the others see all around
PRESETS = {
    "8x270": RangeGrid(8, 270, *TRAIN_EL_DEG, -135.0, 135.0),
    "16x360": RangeGrid(16, 360, *TRAIN_EL_DEG, -180.0, 180.0),
    "16x1024": RangeGrid(16, 1024, *TRAIN_EL_DEG, -180.0, 180.0),
    "32x1024": RangeGrid(32, 1024, *TRAIN_EL_DEG, -180.0, 180.0),
}
DEFAULT_PRESET = "16x360"


def resolve_grid(spec) -> RangeGrid:
    """a preset name, a dict (`RangeGrid.to_dict`) or a RangeGrid -> RangeGrid"""
    if isinstance(spec, RangeGrid):
        return spec
    if isinstance(spec, str):
        if spec not in PRESETS:
            raise ValueError(f"range grid: one of {sorted(PRESETS)} or a dict of RangeGrid's fields, got {spec!r}")
        return PRESETS[spec]
    if isinstance(spec, dict):
        return RangeGrid.from_dict(spec)
    raise ValueError(f"range grid: a preset name or a dict, got {type(spec).__name__}")


def _num(x) -> Optional[float]:
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, dict):                                   # e.g. {"options": [10, 20]}, {"first_or_strongest": 240000}
        vals = [v for v in x.values() if isinstance(v, (int, float))]
        if not vals:
            vals = [v for v in sum((list(v) for v in x.values() if isinstance(v, list)), []) if isinstance(v, (int, float))]
        return float(min(vals)) if vals else None
    return None


def grid_for_sensor(spec: Dict, cap: str = "16x360", el_band: Tuple[float, float] = TRAIN_EL_DEG,
                    r_max: float = TRAIN_R_MAX) -> Tuple[RangeGrid, List[str]]:
    """the training grid for one sensor of lidars3d.yaml (a dict as loaded), no finer than preset `cap`. The rule:
      azimuth   -- the sensor's horizontal field (360 deg wraps; else centred on straight ahead);
      elevation -- its vertical field (`fov_v_range_deg`; without it +-fov_v/2, noted as assumed) cut to `el_band`;
      rows      -- a rotating multi-channel sensor with a known vertical resolution: its channels in the band; else (a
                   non-repetitive / unknown pattern) as many as one frame's points in the band fill twice over (H x W <=
                   points / 2, points spread evenly over the field -- an assumption: Livox's pattern is denser in the middle);
                   never more than the cap's rows;
      columns   -- the cap's angular step over the sensor's span, no finer than its horizontal resolution when given;
      r_max     -- the smaller of the sensor's range and `r_max` (the 2D input's 10 m).
    Returns (grid, notes) -- the notes say which values were assumed."""
    notes: List[str] = []
    c = PRESETS[cap]
    fov_h = _num(spec.get("fov_h_deg"))
    if fov_h is None:
        raise ValueError(f"{spec.get('model')}: no horizontal field of view")
    wrap = fov_h >= 359.9
    az = (-180.0, 180.0) if wrap else (-fov_h / 2.0, fov_h / 2.0)
    rng = spec.get("fov_v_range_deg")
    if rng:
        el = (float(rng[0]), float(rng[1]))
    else:
        fv = _num(spec.get("fov_v_deg"))
        if fv is None:
            raise ValueError(f"{spec.get('model')}: no vertical field of view")
        el = (-fv / 2.0, fv / 2.0)
        notes.append(f"vertical field {fv:g} deg assumed symmetric about level (no fov_v_range_deg)")
    lo, hi = max(el[0], el_band[0]), min(el[1], el_band[1])
    if not hi > lo:
        raise ValueError(f"{spec.get('model')}: its vertical field {el} misses the training band {el_band}")
    span_v, span_h = hi - lo, az[1] - az[0]
    W_cap = max(2, int(round(c.cols * span_h / (c.az_hi - c.az_lo))))
    res_h = _num(spec.get("angular_resolution_h_deg"))
    W = min(W_cap, int(round(span_h / res_h))) if res_h else W_cap
    res_v = _num(spec.get("angular_resolution_v_deg"))
    kind = str(spec.get("scan_type", ""))
    m = re.search(r"(\d+)[ -]channel", str(spec.get("channels_note", "")))
    if kind == "rotating multichannel" and not res_v and m and int(m.group(1)) > 1:
        res_v = (el[1] - el[0]) / (int(m.group(1)) - 1)              # channels evenly spread over the vertical field
        notes.append(f"vertical step {res_v:.2f} deg from {m.group(1)} channels evenly over {el[1] - el[0]:g} deg")
    if kind == "rotating multichannel" and res_v:
        H = max(1, int(round(span_v / res_v)))
        why = f"{H} channels at {res_v:g} deg in the band"
    else:
        pps, hz = _num(spec.get("channels_or_points_per_s")), _num(spec.get("frame_rate_hz"))
        fv_all = el[1] - el[0]
        if pps and hz:
            pts = pps / hz * span_v / fv_all
            H = max(1, int(pts // (2 * W)))
            why = f"{pts:.0f} points a frame in the band (even spread assumed), 2 a cell"
            notes.append("points assumed evenly spread over the field (the real pattern is not)")
        else:
            H = c.rows
            why = "no channel count / point rate: the cap's rows"
            notes.append("rows from the cap (no vertical resolution or point rate in the data sheet)")
    H = min(H, c.rows)
    rm = _num(spec.get("range_max_m"))
    notes.insert(0, f"rows: {why}; cap {cap}")
    return RangeGrid(H, W, lo, hi, az[0], az[1], min(rm, r_max) if rm else r_max), notes


# ------------------------------------------------------------------------------------------------ projection
EDGE_TOL_DEG = 1e-4


def beam_cells(az: torch.Tensor, el: torch.Tensor, grid: RangeGrid) -> torch.Tensor:
    """the cell (row * W + col) of each beam, -1 outside the grid; az, el [rad] any shape (the same). A beam on the grid's
    edge (within EDGE_TOL_DEG: float32 radians of -135 deg read -135.0000004) belongs to the edge cell"""
    a = torch.rad2deg(az.double())
    e = torch.rad2deg(el.double())
    if grid.wrap:
        a = torch.remainder(a - grid.az_lo, 360.0) + grid.az_lo                  # into [az_lo, az_lo + 360)
    t = EDGE_TOL_DEG
    inside = (a >= grid.az_lo - t) & (a <= grid.az_hi + t) & (e >= grid.el_lo - t) & (e <= grid.el_hi + t)
    col = torch.floor((a - grid.az_lo) / (grid.az_hi - grid.az_lo) * grid.cols).long().clamp(0, grid.cols - 1)
    row = torch.floor((e - grid.el_lo) / (grid.el_hi - grid.el_lo) * grid.rows).long().clamp(0, grid.rows - 1)
    return torch.where(inside, row * grid.cols + col, torch.full_like(col, -1))


def range_value(r: torch.Tensor, r_max: float) -> torch.Tensor:
    """ranges [m] -> channel 0's value: r / r_max clipped to [0, 1], no return (non-finite or <= 0) = 1"""
    r = r.float()
    return torch.where(torch.isfinite(r) & (r > 0), (r / float(r_max)).clamp(0.0, 1.0), torch.ones_like(r))


def scatter_image(cell: torch.Tensor, val: torch.Tensor, grid: RangeGrid) -> torch.Tensor:
    """per cell the smallest of the beams' values and whether any beam fell there: cell (N,) or (B, N) long (-1 = none),
    val (B, N) -> (B, H, W, 2) float32"""
    B, N = val.shape
    HW = grid.cells
    if cell.dim() == 1:
        cell = cell[None].expand(B, N)
    base = torch.arange(B, device=val.device)[:, None] * HW
    flat = torch.where(cell >= 0, cell + base, torch.full_like(cell, B * HW)).reshape(-1)      # one dump slot at the end
    rng = torch.full((B * HW + 1,), 2.0, device=val.device, dtype=torch.float32)
    rng.scatter_reduce_(0, flat, val.reshape(-1).float(), reduce="amin", include_self=True)
    hit = torch.zeros(B * HW + 1, device=val.device, dtype=torch.float32)
    hit.scatter_reduce_(0, flat, torch.ones(B * N, device=val.device, dtype=torch.float32), reduce="amax", include_self=True)
    rng, hit = rng[:-1].view(B, HW), hit[:-1].view(B, HW)
    rng = torch.where(hit > 0, rng, torch.zeros_like(rng))
    return torch.stack([rng, hit], 1).view(B, RANGE_CH, grid.rows, grid.cols).permute(0, 2, 3, 1)


def project(az: torch.Tensor, el: torch.Tensor, r: torch.Tensor, grid: RangeGrid) -> torch.Tensor:
    """THE interface: a beam table and one frame's ranges -> the range image. az, el [rad] (N,) (a fixed table) or (B, N)
    (a table per row, e.g. this frame of a non-repetitive pattern); r (B, N) [m], inf / nan / <= 0 = no return. Returns
    (B, H, W, 2) float32 (see the module's doc). Beams outside the grid are dropped."""
    if r.dim() != 2 or az.shape != el.shape or az.shape[-1] != r.shape[1]:
        raise ValueError(f"project: r (B, N), az / el (N,) or (B, N); got r {tuple(r.shape)}, az {tuple(az.shape)}")
    return scatter_image(beam_cells(az.to(r.device), el.to(r.device), grid), range_value(r, grid.r_max), grid)


class RangeProjector:
    """`project` for a fixed beam table: the cells computed once. A table that maps one beam to each cell (a rotating
    multi-channel sensor laid out as the grid) is a gather -- the same numbers as the scatter, without it"""

    def __init__(self, az: torch.Tensor, el: torch.Tensor, grid: RangeGrid):
        if az.dim() != 1 or az.shape != el.shape:
            raise ValueError("RangeProjector: a fixed table, az / el (N,)")
        self.grid = grid
        self.cell = beam_cells(az, el, grid)
        self.src = None
        if self.cell.numel() == grid.cells and bool((self.cell >= 0).all()) and \
                int(torch.unique(self.cell).numel()) == grid.cells:
            self.src = torch.argsort(self.cell)                     # src[c] = the beam in cell c

    def to(self, device) -> "RangeProjector":
        self.cell = self.cell.to(device)
        self.src = None if self.src is None else self.src.to(device)
        return self

    def __call__(self, r: torch.Tensor) -> torch.Tensor:
        val = range_value(r, self.grid.r_max)
        if self.src is None:
            return scatter_image(self.cell.to(r.device), val, self.grid)
        v = val[:, self.src.to(r.device)].view(-1, self.grid.rows, self.grid.cols)
        return torch.stack([v, torch.ones_like(v)], -1)


# ------------------------------------------------------------------------------------------------ the encoder
def _az_pad(x: torch.Tensor, p: int, circ: bool) -> torch.Tensor:
    """pad the last (azimuth) dimension by p each side: around the circle on a 360 deg grid, zeros otherwise"""
    if p <= 0:
        return x
    if circ:
        return torch.cat([x[..., -p:], x, x[..., :p]], -1)
    return F.pad(x, (p, p))


class AzConv2d(nn.Module):
    """Conv2d over (elevation, azimuth): azimuth padded around the circle on a 360 deg grid (zeros otherwise), elevation
    with zeros; the same size at stride 1"""

    def __init__(self, cin: int, cout: int, k=(3, 5), stride=(1, 1), circ: bool = False):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, stride=stride)
        self.ph, self.pw, self.circ = k[0] // 2, k[1] // 2, bool(circ)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _az_pad(x, self.pw, self.circ)
        return self.conv(F.pad(x, (0, 0, self.ph, self.ph)) if self.ph else x)


class AzConv1d(nn.Module):
    """Conv1d along the azimuth, padded `pad` each side around the circle on a 360 deg grid (zeros otherwise)"""

    def __init__(self, cin: int, cout: int, k: int, stride: int = 1, pad: Optional[int] = None, circ: bool = False):
        super().__init__()
        self.conv = nn.Conv1d(cin, cout, k, stride=stride)
        self.pad, self.circ = (k // 2 if pad is None else int(pad)), bool(circ)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(_az_pad(x, self.pad, self.circ))


class ResBlock2D(nn.Module):
    """x + conv(silu(GN(conv(silu(GN(x)))))) over (elevation, azimuth), (3, 5) kernels (`plan_policy.ResBlock1D` in 2D)"""

    def __init__(self, c: int, circ: bool, k=(3, 5)):
        super().__init__()
        self.a = AzConv2d(c, c, k, circ=circ); self.b = AzConv2d(c, c, k, circ=circ)
        self.na = nn.GroupNorm(8, c); self.nb = nn.GroupNorm(8, c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.b(F.silu(self.nb(self.a(F.silu(self.na(x))))))


class ResBlockAz(nn.Module):
    """`plan_policy.ResBlock1D` with the azimuth padded around the circle on a 360 deg grid"""

    def __init__(self, c: int, circ: bool, k: int = 5):
        super().__init__()
        self.a = AzConv1d(c, c, k, circ=circ); self.b = AzConv1d(c, c, k, circ=circ)
        self.na = nn.GroupNorm(8, c); self.nb = nn.GroupNorm(8, c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.b(F.silu(self.nb(self.a(F.silu(self.na(x))))))


class RangeImageEncoder(nn.Module):
    """(B, N_FRAMES, 2, H, W) range images -> (B, 256). One definition for H in {8, 16, 32}, W in 180..1024 (any H >= 1,
    W >= 16 works), the lessons of the architecture review (docs/pm/arch-review-2026-11-29/REPORT.md: an early stride throws
    away the lateral position of boxes and cars) kept:
      1. stem: a (3, 5) conv of the frames' 2 channels (6 in) to 16, elevation stride 2 above 16 rows, azimuth stride 2 above
         512 columns -- otherwise full resolution;
      2. one 2D residual block at that resolution (two (3, 5) convs, GroupNorm(8), SiLU);
      3. the elevation folded early: GroupNorm, SiLU, a conv spanning all the rows (kernel (H', 1)) to 32 channels -- the
         height a return came from stays in the channels, the azimuth resolution is kept;
      4. the review's light residual 1-D CNN along the azimuth from there (`plan_policy.ResScanEncoder`'s stages: widths
         32-64-64-128-128, a residual block each, stride-2 convs between -> W'/16 positions), a 1x1 conv to 32 and FC -> 256,
         SiLU.
    On a 360 deg grid every azimuth padding wraps around (column 0 sits next to column W-1); elsewhere zeros.
    `grid_spec` (a buffer, saved): the grid and the frames it reads -- a checkpoint says what input it takes
    (`scan_input_of`). `chunk` as `ResScanEncoder.chunk` (the trainer's activation checkpointing)."""

    CHUNKABLE = True
    STEM = 16
    WIDTHS = (32, 64, 64, 128, 128)

    def __init__(self, grid: RangeGrid, n_frames: int = N_FRAMES, out: int = OUT, blocks: int = 1):
        super().__init__()
        self.grid, self.n_frames = grid, int(n_frames)
        H, W, circ = grid.rows, grid.cols, grid.wrap
        if W < 16:
            raise ValueError("RangeImageEncoder: at least 16 azimuth columns (four stride-2 stages)")
        self.register_buffer("grid_spec", torch.tensor(grid.vector() + [float(n_frames)], dtype=torch.float32))
        hs, ws = (2 if H > 16 else 1), (2 if W > 512 else 1)
        self.stem = AzConv2d(RANGE_CH * self.n_frames, self.STEM, (3, 5), stride=(hs, ws), circ=circ)
        self.block2d = nn.Sequential(*[ResBlock2D(self.STEM, circ) for _ in range(blocks)])
        with torch.no_grad():
            h2 = self.stem(torch.zeros(1, RANGE_CH * self.n_frames, H, W)).shape[2]
        self.fold = nn.Sequential(nn.GroupNorm(8, self.STEM), nn.SiLU(), nn.Conv2d(self.STEM, self.WIDTHS[0], (h2, 1)))
        L = []
        for i, w in enumerate(self.WIDTHS):
            L += [ResBlockAz(w, circ) for _ in range(blocks)]
            if i + 1 < len(self.WIDTHS):
                L += [nn.GroupNorm(8, w), nn.SiLU(), AzConv1d(w, self.WIDTHS[i + 1], 4, stride=2, pad=1, circ=circ)]
        L += [nn.GroupNorm(8, self.WIDTHS[-1]), nn.SiLU(), nn.Conv1d(self.WIDTHS[-1], 32, 1)]
        self.conv = nn.Sequential(*L)
        with torch.no_grad():
            n = self.features_map(torch.zeros(1, self.n_frames, RANGE_CH, H, W)).numel()
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(n, out), nn.SiLU())
        self.out_dim = out
        self.chunk = 0

    def features_map(self, x: torch.Tensor) -> torch.Tensor:
        """(B, F, 2, H, W) -> the last conv features (B, 32, W'), before the FC"""
        x = x.flatten(1, 2).to(self.stem.conv.weight.dtype)          # the frames' channels side by side: (B, 2F, H, W)
        y = self.fold(self.block2d(self.stem(x)))[:, :, 0]            # (B, 32, W')
        return self.conv(y)

    def run(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.features_map(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 5 or tuple(x.shape[1:]) != (self.n_frames, RANGE_CH, self.grid.rows, self.grid.cols):
            raise ValueError(f"RangeImageEncoder: input (B, {self.n_frames}, {RANGE_CH}, {self.grid.rows}, {self.grid.cols}), "
                             f"got {tuple(x.shape)}")
        n = int(self.chunk)
        if n <= 0 or x.shape[0] <= n and not torch.is_grad_enabled():
            return self.run(x)
        if torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            return torch.cat([checkpoint(self.run, c, use_reentrant=False, preserve_rng_state=False) for c in x.split(n)], 0)
        return torch.cat([self.run(c) for c in x.split(n)], 0)


# ------------------------------------------------------------------------------------------------ what a checkpoint records
SCAN_INPUT_KIND = "range_image"
SOURCES = ("standin", "sensor")


def scan_input_spec(grid: RangeGrid, source: str, n_frames: int = N_FRAMES) -> Dict:
    """the input a range-image policy reads, as the checkpoint keeps it (`ck["scan_input"]`) and the actor takes it
    (`Actor2(scan_in=...)`)"""
    if source not in SOURCES:
        raise ValueError(f"range image source: one of {SOURCES}, got {source!r}")
    return {"kind": SCAN_INPUT_KIND, "grid": grid.to_dict(), "frames": int(n_frames), "frame_dt_s": 0.1, "source": source}


def scan_input_of(sd: Dict, prefix: str = "enc.") -> Optional[Dict]:
    """the range-image input a saved state dict's encoder reads ({"kind", "grid", "frames"}; no source -- that is the
    checkpoint's `scan_input`), None for a 2D-scan encoder"""
    v = sd.get(f"{prefix}grid_spec")
    if v is None:
        return None
    v = [float(x) for x in v.detach().cpu().tolist()]
    return {"kind": SCAN_INPUT_KIND, "grid": RangeGrid.from_vector(v[:7]).to_dict(), "frames": int(round(v[7]))}


def same_input(a: Optional[Dict], b: Optional[Dict]) -> bool:
    """two scan inputs (None = the 2D scan) take the same numbers: kind, grid, frames"""
    if a is None or b is None:
        return a is None and b is None
    # (the grid compared as the encoder's float32 buffer keeps it: a value read back from a checkpoint matches its source)
    va, vb = (torch.tensor(RangeGrid.from_dict(x["grid"]).vector(), dtype=torch.float32) for x in (a, b))
    return (a.get("kind") == b.get("kind") and int(a.get("frames", N_FRAMES)) == int(b.get("frames", N_FRAMES))
            and torch.equal(va, vb))


def requires_lidar(ck: Dict) -> Dict:
    """the LiDAR a checkpoint's driver needs, for the driver file's `requires.lidar` (the server's compatibility check is
    the sensor worker's; this is what the checkpoint says): a 2D policy {"kind": "2d", "beams": ...}; a range-image one
    {"kind": "3d", "input": "range_image", "grid": ..., "frames", "frame_dt_s", "range_max_m", "source"} -- "source":
    "standin" = trained on the stand-in, not on a sensor (no real 3D sensor fits it)"""
    si = ck.get("scan_input")
    if not si:
        return {"kind": "2d", "beams": int(ck.get("beams", 1081))}
    g = RangeGrid.from_dict(si["grid"])
    return {"kind": "3d", "input": SCAN_INPUT_KIND, "grid": g.to_dict(), "frames": int(si.get("frames", N_FRAMES)),
            "frame_dt_s": float(si.get("frame_dt_s", 0.1)), "range_max_m": g.r_max, "source": si.get("source", "standin"),
            "cells": g.cells}


# ------------------------------------------------------------------------------------------------ the environment side
def sensor_beam_table(env):
    """THE connection point for the 3D sensor model (being built by the sensor worker, DESIGN_sensors.md §2): (az, el) [rad,
    the scanner's frame] of the beams whose ranges `env.last_result.scan` holds -- (N,) each for a fixed table (rotating
    multi-channel), or (B, N) for a table that changes per frame (Livox: this frame's table per env row) -- or None when the
    environment has a 2D scanner only. Expected shape of the coming model: `env.sim.lidar.elevations` beside
    `env.sim.lidar.angles` (a fixed table) or `env.sim.lidar.frame_table()` -> (az, el) (B, N) (a per-frame one); when the
    table lands under other names only this function changes. Today it finds none."""
    lid = getattr(getattr(env, "sim", None), "lidar", None)
    ft = getattr(lid, "frame_table", None)
    if callable(ft):
        return ft()
    el = getattr(lid, "elevations", None)
    if el is None:
        return None
    return lid.angles, el


class StandIn:
    """THE STAND-IN (not a sensor model; until the 3D sensor model exists): a fake range image from the 2D scan and the car's
    height. Every 2D beam (azimuth a, range d at the scan plane, the mount height h above a flat floor) is repeated at each
    grid row's centre elevation e:
      e < 0 -- the floor at h / sin(-e) if it comes before the obstacle (h / tan(-e) < d), else the obstacle's face at
               d / cos(e) (every obstacle assumed to reach down to the floor);
      e >= 0 -- the face at d / cos(e) while the beam is below the obstacle's top there (h + d tan e < top), else no return.
    top: a wall / box ('tall' in the scan's hit types) infinitely high, the hose STANDIN_TOP_M[duct], another car
    STANDIN_TOP_M[car], a floor hit 0 (assumed heights; a 2D scan has none). What lies behind something the beam passes
    over, the car's roll and pitch (beyond what the 2D scan already shows), the sensor's own beam pattern, clock and noise
    are not modelled. The fake beams are then put on the grid by the same `project` a sensor's table goes through."""

    HIT_DUCT, HIT_TALL, HIT_GROUND, HIT_CAR = 1, 2, 3, 4      # = lidar.HIT_* (the scan's hit types; not imported: core code)
    STANDIN_TOP_M = {HIT_DUCT: 0.25, HIT_CAR: 0.20, HIT_GROUND: 0.0}

    def __init__(self, az2d: torch.Tensor, grid: RangeGrid, mount_z: float, device=None):
        dev = az2d.device if device is None else device
        az2d = az2d.detach().float().to(dev)
        self.grid, self.h, self.n2d = grid, float(mount_z), int(az2d.numel())
        e = grid.row_el().to(dev)                                    # (H,)
        self.e = e
        self.proj = RangeProjector(az2d.repeat(grid.rows), e.repeat_interleave(self.n2d), grid).to(dev)

    def top_of(self, scan_type: Optional[torch.Tensor], like: torch.Tensor) -> torch.Tensor:
        top = torch.full_like(like, math.inf)
        if scan_type is not None:
            for k, z in self.STANDIN_TOP_M.items():
                top = torch.where(scan_type == k, torch.full_like(top, z), top)
        return top

    def beams(self, r2d: torch.Tensor, top: torch.Tensor) -> torch.Tensor:
        """(B, N) 2D ranges [m] (inf = none), (B, N) tops [m] -> (B, H * N) the fake slant ranges, row-major (row k = every
        2D beam at elevation k)"""
        d = r2d.float()[:, None, :]                                  # (B, 1, N)
        top = top.float()[:, None, :]
        e = self.e[None, :, None]                                    # (1, H, 1)
        h = self.h
        down = e < 0
        se, te, ce = torch.sin(e), torch.tan(e), torch.cos(e)
        face = d / ce
        floor_d = torch.where(down, h / torch.where(down, -te, torch.ones_like(te)), torch.full_like(te, math.inf))
        floor_r = torch.where(down, h / torch.where(down, -se, torch.ones_like(se)), torch.full_like(se, math.inf))
        r_down = torch.where(floor_d < d, floor_r.expand_as(face), face)
        over = (h + d * te) >= top                                   # the beam passes over the obstacle's top
        r_up = torch.where(over, torch.full_like(face, math.inf), face)
        return torch.where(down, r_down, r_up).reshape(r2d.shape[0], -1)

    def __call__(self, r2d: torch.Tensor, scan_type: Optional[torch.Tensor] = None) -> torch.Tensor:
        """(B, N) the 2D scan [m], (B, N) its hit types -> (B, H, W, 2) the stand-in range image"""
        if r2d.shape[1] != self.n2d:
            raise ValueError(f"StandIn: {self.n2d} 2D beams, got {r2d.shape[1]}")
        return self.proj(self.beams(r2d, self.top_of(scan_type, r2d.float())))


class RangeImageInput:
    """what `plan_policy.PlanObs` reads per frame for a range-image policy (`PlanObs.use_scan_input`): (B_l, 2, H, W) in
    `dtype`, from the sensor (`sensor_beam_table` + `project`) or the STAND-IN (`StandIn`)"""

    def __init__(self, env, grid: RangeGrid, source: str = "standin", dtype=torch.float16):
        if source not in SOURCES:
            raise ValueError(f"range image source: one of {SOURCES}, got {source!r}")
        self.grid, self.source, self.dtype = grid, source, dtype
        self.frame_shape = (RANGE_CH, grid.rows, grid.cols)
        self.standin = None
        if source == "sensor":
            if sensor_beam_table(env) is None:
                raise RuntimeError("range_source 'sensor': this environment has no 3D beam table yet (the 3D sensor model is being "
                                   "built; DESIGN_sensors.md §2) -- use 'standin' for smoke tests")
        else:
            self.standin = StandIn(env.sim.lidar.angles, grid, float(env.sim.cfg.lidar.mount_z), device=env.device)

    def frame(self, env, rows: torch.Tensor) -> torch.Tensor:
        r = env.last_result
        if self.standin is not None:
            img = self.standin(r.scan[rows].float(), r.scan_type[rows] if r.scan_type is not None else None)
        else:
            az, el = sensor_beam_table(env)
            if az.dim() == 2:
                az, el = az[rows], el[rows]
            img = project(az, el, r.scan[rows].float(), self.grid)
        return img.permute(0, 3, 1, 2).to(self.dtype)                # (B_l, 2, H, W): the memory scatter_image made
