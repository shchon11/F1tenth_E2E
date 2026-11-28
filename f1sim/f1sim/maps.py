"""Map catalog: procedural styles, f1tenth_gym SLAM/drawn maps, f1tenth_racetracks (1:10 real circuits).

Names:  gen:competition:7   gen:hallway:2   gen:circuit:0
        rt:Spielberg        (any directory of f1tenth_racetracks)
        gym:levine          (levine, berlin, skirk, vegas, stata_basement)
        scene:my_hall       (a scene saved by the environment editor, see f1sim.scene; scene:/abs/dir too)
        real:<id>           also every map registered from a recording (f1sim.map_registry, no code
                            edit per map); user:<id> is the same map
        /abs/path/map.yaml  (any ROS map; centerline csv next to it is picked up)
    Obstacle suffixes: `+obs<seed>` = boxes hugging the lane edge (the racing line stays clear),
                       `+rlobs<seed>` = boxes standing on the racing line (the car must plan around),
                       `+bare` = the props the map's author placed are dropped (walls only). No
                       seed; composes with the others and is applied first, so
                       `scene:hall+bare+hard3` is "the author's boxes removed, then the hard
                       patterns added". On a map with no placed props it changes nothing.

`load` also accepts the short scenario grammar of `f1sim.tracks` (`real/bb22-1@rev#line:44`), which
is what every user-facing list shows; it is resolved to the names above and nothing else changes.
"""
from __future__ import annotations

import glob
import os
import numpy as np
from typing import List, Optional

from . import tracks
from .track import Track

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # src/f1sim
#: the checkout's external/ (team maps, racetracks); F1SIM_EXTERNAL names another one -- an installed package or the
#: console AppImage has no checkout around it (11-16)
EXTERNAL = os.path.normpath(os.environ.get("F1SIM_EXTERNAL") or os.path.join(_HERE, "..", "external"))
RACETRACKS = os.path.join(EXTERNAL, "f1tenth_racetracks")
GYM_MAPS = os.path.join(EXTERNAL, "f1tenth_gym", "gym", "f110_gym", "envs", "maps")
GYM_BOUNDARY = {"levine": "wall", "stata_basement": "wall", "berlin": "duct", "skirk": "duct", "vegas": "duct"}

# SLAM maps of real competition venues. Values: (yaml, boundary, min clearance for the automatic
# centerline, note[, seed_xy of the lane, despeckle area m^2, extra from_ros_map kwargs]). Practice tracks (plechaty, korea_kim) were
# dropped from the catalog: not competition layouts.
TUW = os.path.join(EXTERNAL, "f1tenth_maps", "maps")
ASSET_MAPS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "maps")
KOR = os.path.join(EXTERNAL, "korea_teams")
REAL = {
    "icra2022": (os.path.join(EXTERNAL, "f1tenth-racing-stack-ICRA22", "maps", "icra_2.yaml"), "duct", 0.45, "ICRA 2022 F1TENTH Grand Prix track (Philadelphia), team SLAM map"),
    "blackbox2021_1": (os.path.join(TUW, "blackbox2021_1.yaml"), "duct", 0.35, "TU Wien BlackBox race 2021"),
    "blackbox2021_2": (os.path.join(TUW, "blackbox2021_2.yaml"), "duct", 0.30, "TU Wien BlackBox race 2021", None, 0.15),
    "blackbox2021_3": (os.path.join(TUW, "blackbox2021_3.yaml"), "duct", 0.30, "TU Wien BlackBox race 2021"),
    "blackbox2022_1": (os.path.join(TUW, "blackbox2022_1.yaml"), "duct", 0.40, "TU Wien BlackBox race 2022"),
    "blackbox2022_2": (os.path.join(TUW, "blackbox2022_2.yaml"), "duct", 0.35, "TU Wien BlackBox race 2022", None, 0.15),
    "blackbox2022_3": (os.path.join(TUW, "blackbox2022_3.yaml"), "duct", 0.30, "TU Wien BlackBox race 2022"),
    # The venue this car actually raced on, taken from the /map the stack was localising against in
    # real_data/01_competition (scripts/extract_bag_map.py). 8.4 x 22.6 m, duct hose boundary.
    "korea_2026_competition": (os.path.join(ASSET_MAPS, "korea_2026_competition.yaml"), "duct", 0.35,
                               "2026 competition venue, from the team's own recordings"),
    # Two floors the car drove on before the competition, from the same recordings
    # (scripts/extract_bag_map.py). Duct boundary: see docs/benchmark.md and the held-out suite
    # report -- the grids carry no thickness information, the free space is a closed band around a
    # free-standing island, and the venue, rig and extraction are the same as korea_2026_competition.
    "map16x07": (os.path.join(ASSET_MAPS, "map16x07.yaml"), "duct", 0.35,
                 "pre-competition floor, 15.5 x 7.0 m hairpin loop, from the team's own recordings"),
    "map12x16": (os.path.join(ASSET_MAPS, "map12x16.yaml"), "duct", 0.35,
                 "pre-competition floor, 12.3 x 16.4 m loop, from the team's own recordings"),
    # The 2026 venue 20 % bigger (11-01, the user: "Korea 2026 ... 스케일링 조금"): the same grid read at 0.06 m a cell,
    # so the lanes, the walls and the lap all grow by 1.2 while the car does not. Clearance scaled with it.
    "korea_2026_x1p2": (os.path.join(ASSET_MAPS, "korea_2026_x1p2.yaml"), "duct", 0.42,
                        "2026 competition venue scaled x1.2 (lanes and lap 20 % bigger)"),
    "korea_2025_iccas": (os.path.join(KOR, "KORA_K3", "src", "kora_k3", "maps", "real.yaml"), "duct", 0.35, "4th F1TENTH Korea Championship 2025 (ICCAS) race track, team SLAM map", (3.0, 0.0), 0.05,
                         dict(keep_region=True, unknown_floor_depth=5.0)),   # raw SLAM: spray, specks. The outline is a hose too
                                                                              # (track built from ducts in a bigger hall): floor beyond
}
# Competition tracks gathered from public repositories (2026-11-29, docs/pm/maps-register-2026-11-29/REPORT.md). Each is
# kept in the repository's `library/course_maps/<event>/`: the original files untouched under `original/`, next to a
# cleaned 0.05 m map (lane 254, a 0.10 m hose band 0, the rest unknown 205; SLAM spray and specks removed, outline maps
# filled) and its centre line `<id>_centerline.csv` (the loop the race runs, in the race direction), which the loader
# picks up instead of tracing one. Load as `real:<id>` like the entries above; `+smooth` (the course's walls) applies.
COURSE_MAPS = os.path.join(os.environ.get("TENTH_LIBRARY") or os.path.normpath(os.path.join(_HERE, "..", "library")),
                           "course_maps")
COMPETITION_MAPS = {
    # id: (folder, note) -- the note is the one-line description `tracks._REAL` repeats
    "iccas2024": ("iccas2024", "3rd F1TENTH Korea Championship (ICCAS 2024, Jeju) track, team BREATH SLAM map, cleaned"),
    "iv2024": ("iv2024", "F1TENTH Grand Prix at IEEE IV 2024 (Jeju) track, 3rd-place team SLAM map, cleaned"),
    "pnu2025": ("pnu2025", "2025 F1TENTH PNU-HYUNSONG Championship track, winning team Jeoktoma SLAM map, cleaned"),
    "icra2023_long": ("icra2023", "ICRA 2023 F1TENTH race (London) long layout, team INI SLAM map, cleaned"),
    "icra2023_short": ("icra2023", "ICRA 2023 F1TENTH race (London) short layout, team VAUL SLAM map, cleaned"),
    "icra2025": ("icra2025", "ICRA 2025 RoboRacer race (Atlanta) track, competition map imported by team AuRoRus, cleaned"),
    "icra2026_classic": ("icra2026", "ICRA 2026 RoboRacer race (Vienna) Classic track, organizer map, dashed borders closed"),
    "icra2026_quali": ("icra2026", "ICRA 2026 RoboRacer race (Vienna) qualifying track, competition map imported by AuRoRus"),
    "icra2026_final": ("icra2026", "ICRA 2026 RoboRacer race (Vienna) final track ground level, map imported by AuRoRus"),
    "iros2026": ("iros2026", "IROS 2026 RoboRacer race (Pittsburgh) track, organizer outline map, lane filled"),
    "cdc2024": ("cdc2024", "CDC 2024 F1TENTH race (Milan) track, team INI SLAM map, cleaned"),
    "iv2026": ("iv2026", "IEEE IV 2026 RoboRacer race (Detroit) track, organizer simulation map, lane filled"),
    "german_open2022": ("german_open2022", "F1TENTH German Open 2022 track, team INI SLAM map, cleaned"),
    "cps2018": ("cps2018", "CPS Week 2018 F1TENTH race (Porto) track, F1TENTH simulator SLAM map, cleaned"),
    "esweek2018": ("esweek2018", "ESWeek 2018 F1TENTH race (Torino) track, F1TENTH simulator SLAM map, cleaned"),
    "cpsiot2019": ("cpsiot2019", "CPS-IoT Week 2019 F1TENTH race (Montreal) track, F1TENTH simulator SLAM map, cleaned"),
    "china2026": ("china2026", "RoboRacer China 2026 track, team TianRacer map, dashed borders closed"),
    "cpsiot2023": ("cpsiot2023", "CPS-IoT Week 2023 F1TENTH race track (file cps_2023), team TUM SLAM map, cleaned"),
}
for _id, (_folder, _note) in COMPETITION_MAPS.items():
    REAL[_id] = (os.path.join(COURSE_MAPS, _folder, _id + ".yaml"), "duct", 0.35, _note)
#: The hand-written entries above. Everything else in `REAL` comes from the map registry
#: (`map_registry`: one folder per map made from a recording, no code edit per map) and is re-read
#: by `refresh_registered`.
REAL_BUILTIN = frozenset(REAL)
#: Registered maps the car drove clockwise (`map.json` "direction"): their traced centre line runs
#: that way, so `real:<id>` is the race direction and `~rev` the other one, as on every other map.
REAL_DIRECTION = {}


def refresh_registered() -> List[str]:
    """(Re)read the map registry into `REAL`. A registered id the hand-written catalogue already
    uses is skipped: an existing name never changes meaning under a run that trained on it."""
    from . import map_registry
    for k in [k for k in REAL if k not in REAL_BUILTIN]:
        del REAL[k]
    REAL_DIRECTION.clear()
    added = []
    for e in map_registry.entries():
        if e["id"] in REAL_BUILTIN:
            continue
        kw = dict(e["from_ros_map"])
        kw.setdefault("keep_region", True)
        REAL[e["id"]] = (e["yaml"], e["boundary"], e["min_clearance"], e["note"], e["seed_xy"], e["despeckle_m2"], kw)
        if e["direction"] == "cw":
            REAL_DIRECTION[e["id"]] = "cw"
        added.append(e["id"])
    return added


refresh_registered()

CENTERLINE_CACHE = os.path.join(os.path.expanduser("~"), ".cache", "f1sim", "centerlines")

#: Clearance the traced centerline keeps off anything solid when a map arrives with no centerline
#: csv. The catalogue entries carry their own (0.30-0.45 by venue); this is what a map loaded by
#: path gets, and it is the value `slam_map` reports against.
DEFAULT_LANE_CLEARANCE = 0.35


def racetrack_names() -> List[str]:
    return sorted(os.path.basename(os.path.dirname(y)) for y in glob.glob(os.path.join(RACETRACKS, "*", "*_map.yaml")))


def gym_map_names() -> List[str]:
    return sorted(os.path.splitext(os.path.basename(y))[0] for y in glob.glob(os.path.join(GYM_MAPS, "*.yaml")))


def scene_names() -> List[str]:
    """Scenes saved by the environment editor (`scene:<name>`), newest first. Torch-free."""
    from .scene import list_scenes
    return [s["name"] for s in list_scenes()]


def catalog() -> List[str]:
    names = [f"gen:{s}:<seed>" for s in ("competition", "hallway", "circuit")]
    names += [f"rt:{n}" for n in racetrack_names()] + [f"gym:{n}" for n in gym_map_names()] + [f"real:{n}" for n in REAL]
    names += [f"scene:{n}" for n in scene_names()]
    return names


def _scene_stamp(name: str):
    """mtimes of a scene's files, so `load`'s per-process cache notices an edited scene."""
    from .scene import scene_dir
    d = scene_dir(name)
    out = []
    for f in ("scene.json", "layers.npz"):
        try:
            out.append(os.path.getmtime(os.path.join(d, f)))
        except OSError:
            out.append(None)
    return tuple(out)


def _with_auto_centerline(track: Track, min_clearance: float, seed_xy=None, direction: str = "ccw") -> Track:
    """Extract (and cache) the main loop of a map that has no centerline. `direction` "cw" for a
    venue raced clockwise (a registered map's `direction`); the key only changes for "cw", so every
    cached ccw trace stays valid."""
    import hashlib
    import numpy as np
    if track.centerline is not None:
        return track
    os.makedirs(CENTERLINE_CACHE, exist_ok=True)
    tag = f"{min_clearance}{seed_xy}v8" + ("cw" if direction == "cw" else "")
    key = hashlib.md5(np.packbits(track.occupancy).tobytes() + tag.encode()).hexdigest()[:12]
    path = os.path.join(CENTERLINE_CACHE, f"{track.name}_{key}.csv")
    if os.path.exists(path):
        track.centerline = np.loadtxt(path, delimiter=",")
    else:
        track.centerline_from_free_space(min_clearance=min_clearance, seed_xy=seed_xy, direction=direction)
        np.savetxt(path, track.centerline, delimiter=",")
    return track


MODIFIERS = ("~rev", "~mir")
_BASE_CACHE = {}
_ASSET_CACHE = {}


def load(name: str, **kw) -> Track:
    """Catalog loader. Trailing modifiers: `~rev` = same map driven the other way round,
    `~mir` = mirrored map (e.g. real:icra2022~rev, rt:Monza~mir~rev).

    The short scenario grammar is accepted too and resolved to the name below before anything else
    happens: `real/icra22@rev`, `rt/monza@mir+rev`, `real/bb22-1@rev#line:44`. See `f1sim.tracks`.
    One line rather than a second loader, so there is exactly one place that knows how a map is
    built and exactly one place that knows how a scenario is spelled.
    """
    if "!assets=" in name:
        from dataclasses import replace
        from .asset_obstacles import with_asset_obstacles
        sc = tracks.parse(name)
        if sc.obstacle and sc.seed is None:
            raise ValueError("asset obstacle seed must be resolved before loading")
        base = replace(sc, obstacle="", seed=None, asset="", scale=1.0, reverse=False, mirror=False)
        base_track = load(base.legacy(), **kw)
        key = (id(base_track), sc.obstacle, sc.seed, sc.asset, sc.scale)
        if key not in _ASSET_CACHE:
            _ASSET_CACHE[key] = (base_track, with_asset_obstacles(base_track, sc.obstacle, sc.seed or 0,
                                                               asset=sc.asset, scale=sc.scale))
        t = _ASSET_CACHE[key][1]
        if sc.mirror:
            t = t.mirrored()
        return t.reversed() if sc.reverse else t
    if tracks.is_spec(name):
        name = tracks.resolve(name)
    mods = []
    while name.endswith(MODIFIERS):
        for m in MODIFIERS:
            if name.endswith(m):
                mods.append(m); name = name[:-len(m)]
    ck = (name, repr(sorted(kw.items())))
    if name.startswith("scene:"):                          # edited on disk between loads: key on the files
        ck = ck + (_scene_stamp(_split_bare(_split_obstacle_suffix(name[6:].replace(SMOOTH, ""))[0])[0]),)
    if ck not in _BASE_CACHE:                              # one copy per process: both directions share grids
        _BASE_CACHE[ck] = _load_base(name, **kw)
    t = _BASE_CACHE[ck]
    for m in reversed(mods):
        t = t.reversed() if m == "~rev" else t.mirrored()
    return t


def _raceline_obstacles(track: Track, seed: int, n: Optional[int] = None, **kw) -> Track:
    """Boxes standing on the *raceline*, so the fast line is blocked and the car has to plan around
    them. `+obs` hugs the wall and leaves the line clear; `+rlobs` does not."""
    from .raceline import Raceline, RacelineCacheMiss
    # The line only says where the fast line runs, so the boxes can block it; nobody drives it. A
    # cached minimum-time line is used as before, and on a miss the minimum-curvature line (1.3 s)
    # instead of the lap-time solver (20-70 min a track): the train split's cache stopped matching
    # after the 09-20 merge, and loading it rebuilt ~120 of these one hour at a time.
    try:
        rl = Raceline.build_cached(track, cache_only=True)
    except RacelineCacheMiss:
        rl = Raceline.build_cached(track, objective="min_curvature")
    line = rl.xy
    kw.setdefault("speeds", rl.v)                    # the profile decides the reaction time a box creates
    if n is None:
        length = float(np.linalg.norm(np.roll(line, -1, 0) - line, axis=1).sum())
        n = int(np.clip(round(length / 25.0), 2, 10))          # roughly one box every 25 m of line
    return track.with_line_obstacles(line, seed=seed, n=n, **kw)


def _static_props(track: Track, seed: int, n: Optional[int] = None) -> Track:
    """`+props<seed>`: modelled obstacles -- boxes, crates, a drum -- placed the way `+obs` places its
    rectangles, but held as finite convex sections instead of stamped into the grid.

    A separate suffix rather than a replacement for `+obs`. That one rasterises rotated rectangles,
    and every checkpoint in the catalogue was trained against exactly those; redefining the name
    would move the ground under those runs without saying so. A caller picks which it wants."""
    if n is None:
        L = float(np.linalg.norm(np.roll(track.centerline, -1, 0) - track.centerline, axis=1).sum())
        n = int(np.clip(round(L / 35.0), 3, 8))
    return track.with_static_props(seed=seed, n=n)


#: `x+smooth`: the map's walls redrawn as smooth curves on a 4x finer grid (`Track.with_smooth_walls`). Peeled from
#: anywhere in the name and applied after everything else (warps, scale, obstacle families) built the grid.
SMOOTH = "+smooth"


def smooth_name(legacy: str) -> str:
    """`legacy` with `+smooth`, before the direction modifiers the loader strips first (`x~rev` -> `x+smooth~rev`)."""
    if SMOOTH in legacy:
        return legacy
    mods = ""
    while legacy.endswith(MODIFIERS):
        for m in MODIFIERS:
            if legacy.endswith(m):
                mods = m + mods; legacy = legacy[:-len(m)]
    return legacy + SMOOTH + mods


def _split_bare(name: str):
    """`x+bare+hard3` -> (`x+hard3`, True). The suffix carries no digits, so it can be peeled from
    anywhere in the name without being confused for a placement family."""
    if "+bare" not in name:
        return name, False
    head, _, tail = name.partition("+bare")
    return head + tail, True


def _split_obstacle_suffix(name: str):
    """`x+rlobs7` -> (x, 'rlobs', 7); `x+obs7` -> (x, 'obs', 7); `x+pinch7` -> (x, 'pinch', 7);
    `x+props7` -> (x, 'props', 7); otherwise (name, None, None).
    `+rlobs` must be tested first: splitting on '+obs' would cut 'x+rlobs7' into 'x+rl' and '7'."""
    for tag in ("+rlobs", "+obs", "+pinch", "+props", "+hard"):
        if tag in name:
            base, _, spec = name.partition(tag)
            return base, tag[1:], spec
    return name, None, None


def _load_base(name: str, bare: bool = False, **kw) -> Track:
    """`bare`: drop the props the map's author placed, before any obstacle family is added.

    Peeled off the name here and applied to each *base* track below rather than to the result,
    because the families ADD: `scene:x+bare+props3` is "the author's boxes removed, then three
    modelled props placed", and applying it the other way round would remove the props that were
    just placed and quietly be `scene:x+bare`.
    """
    name, b = _split_bare(name)
    bare = bare or b
    if SMOOTH in name:                                    # x+smooth: walls as smooth curves, not grid stairs (applied last;
        return _load_base(name.replace(SMOOTH, ""), bare=bare, **kw).with_smooth_walls()   # same name: same venue)
    if "+scale" in name:                                   # x+scale<per cent>: the venue built that much bigger / smaller
        base, _, spec = name.rpartition("+scale")
        if not spec.isdigit():
            raise ValueError(f"+scale takes a whole per cent (x+scale072 = 0.72 times the size): {name!r}")
        t = _load_base(base, bare=bare, **kw).with_scale(int(spec) / 100.0)
        t.name = name
        return t
    if "+hose" in name:                                    # x+hose<seed>: the venue's duct hoses laid another way (11-23)
        base, _, spec = name.rpartition("+hose")
        if not spec.isdigit():
            raise ValueError(f"+hose takes a seed: {name!r}")
        t = _load_base(base, bare=bare, **kw).with_hoses(int(spec))
        t.name = name
        return t
    if name.endswith("+duct"):                             # x+duct: the hoses drawn again where they are (stray pockets gone)
        t = _load_base(name[:-len("+duct")], bare=bare, **kw).with_hoses(None)
        t.name = name
        return t
    if "+warp" in name:                                    # x+warp<seed>: the venue as rebuilt another day
        base, _, spec = name.rpartition("+warp")
        if not spec.isdigit():
            raise ValueError(f"+warp takes a seed: {name!r}")
        t = _load_base(base, bare=bare, **kw).with_warp(int(spec))
        t.name = name
        return t
    _b = (lambda t: t.bare()) if bare else (lambda t: t)
    if "+hard" in name:                                    # any family: hand-built-style patterns on top
        base, _, spec = name.rpartition("+hard")
        from .hard_obstacles import with_hard_obstacles
        return with_hard_obstacles(_load_base(base, bare=bare, **kw), int(spec))
    if name.startswith("gen:recipe:"):
        # gen:recipe:<seed>: the environment editor's random track generator with its default
        # recipe (straights, chicanes, fast slaloms; corners, sweepers, hairpins), 20 m, 1.6 m lane
        from .trackgen import TrackRecipe, generate
        seed, kind, spec = _split_obstacle_suffix(name[len("gen:recipe:"):])
        t = generate(TrackRecipe(), int(seed)).to_scene(f"recipe_{seed}").to_track()
        t.name = f"gen:recipe:{seed}"
        t = _b(t)
        if kind == "props":
            return _static_props(t, int(spec))
        if kind:
            raise ValueError(f"gen:recipe takes +props<seed> only, not +{kind}")
        return t
    if name.startswith("gen:"):
        _, style, seed = (name.split(":") + ["0"])[:3]
        seed, kind, spec = _split_obstacle_suffix(seed)          # gen:competition:3+obs7 / +rlobs7
        if kind == "rlobs":
            return _raceline_obstacles(_b(Track.generate_random(int(seed), style=style, **kw)), int(spec))
        if kind == "obs":
            obstacle_seed = int(spec)
            t = _b(Track.generate_random(int(seed), style=style, **kw))
            n_obs = int(np.random.default_rng(obstacle_seed + 7).integers(1, 5))
            return t.with_lane_obstacles(seed=obstacle_seed, n=n_obs)
        if kind == "pinch":                                      # gen:x:3+pinch7: the lane closes down
            t = _b(Track.generate_random(int(seed), style=style, **kw))
            return t.with_pinches(seed=int(spec), n=int(np.random.default_rng(int(spec) + 5).integers(2, 5)))
        if kind == "props":                                      # gen:x:3+props7: modelled props
            return _static_props(_b(Track.generate_random(int(seed), style=style, **kw)), int(spec))
        return _b(Track.generate_random(int(seed), style=style, **kw))
    if name.startswith("rt:"):
        n, kind, spec = _split_obstacle_suffix(name[3:])        # rt:Monza+props3
        d = os.path.join(RACETRACKS, n)
        ys = glob.glob(os.path.join(d, "*_map.yaml"))
        if not ys:
            raise FileNotFoundError(f"racetrack {n} not found under {RACETRACKS}")
        cl = glob.glob(os.path.join(d, "*_centerline.csv"))
        t = _b(Track.from_ros_map(ys[0], centerline_csv=cl[0] if cl else None, name=n, **kw))
        if kind == "props":                                     # rt:x+props<seed>: modelled props
            return _static_props(t, int(spec))
        if kind is not None:
            raise ValueError(f"racetrack names support '+props<seed>', not '+{kind}': {name!r}")
        return t
    if name.startswith("scene:"):                           # scene:<name> or scene:/abs/dir, +props<seed>
        from .scene import SceneDoc
        n, kind, spec = _split_obstacle_suffix(name[6:])
        # The only loader that can produce a track with placed props, and therefore the only one
        # where `+bare` removes anything.
        t = _b(SceneDoc.load(n).to_track())
        if kind == "props":
            return _static_props(t, int(spec))
        if kind is not None:
            raise ValueError(f"scene names support '+props<seed>', not '+{kind}': {name!r}")
        return t
    if name.startswith("gym:"):
        n = name[4:]
        kw.setdefault("boundary", GYM_BOUNDARY.get(n, "duct"))
        clearance = kw.pop("min_clearance", 0.45)
        return _b(_with_auto_centerline(Track.from_ros_map(os.path.join(GYM_MAPS, n + ".yaml"), name=n, **kw), clearance))
    if name.startswith("user:"):                           # what `slam_map --install` used to print: the same map
        name = "real:" + name[5:]
    if name.startswith("real:"):
        n, kind, spec = _split_obstacle_suffix(name[5:])        # real:icra2022+obs3 / +rlobs3
        if n not in REAL:                                       # registered since this process imported maps
            refresh_registered()
        if n not in REAL:
            from . import map_registry
            raise KeyError(f"real:{n} is neither in maps.REAL nor in the map registry ({map_registry.maps_dir()})")
        entry = REAL[n]; yaml_path, boundary, clearance = entry[:3]; seed_xy = entry[4] if len(entry) > 4 else None
        kw.setdefault("boundary", boundary)
        if len(entry) > 5 and entry[5] is not None:
            kw.setdefault("despeckle_m2", entry[5])
        if len(entry) > 6:
            for k_, v_ in entry[6].items():
                kw.setdefault(k_, v_)
            if kw.get("keep_region"):
                kw.setdefault("seed_xy", seed_xy)
        clearance = kw.pop("min_clearance", clearance)
        t = _b(_with_auto_centerline(Track.from_ros_map(yaml_path, name=n, **kw), clearance, seed_xy,
                                     REAL_DIRECTION.get(n, "ccw")))
        if kind == "pinch":                                     # real:x+pinch<seed>: the lane closes down
            return t.with_pinches(seed=int(spec), n=int(np.random.default_rng(int(spec) + 5).integers(2, 5)))
        if kind == "rlobs":                                     # real:x+rlobs<seed>: boxes ON the raceline
            return _raceline_obstacles(t, int(spec))
        if kind == "obs":                                       # real:x+obs<seed>: boxes every ~35 m of lane
            L = float(np.linalg.norm(np.roll(t.centerline, -1, 0) - t.centerline, axis=1).sum())
            t = t.with_lane_obstacles(seed=int(spec), n=int(np.clip(round(L / 35.0), 3, 8)))
        if kind == "props":                                     # real:x+props<seed>: modelled props
            t = _static_props(t, int(spec))
        return t
    # A bare path: a ROS map_server pair (yaml + pgm/png), which is what SLAM toolbox writes. It used
    # to come back as an occupancy grid with no centerline -- so it loaded, and then failed at the
    # first thing anyone wanted it for (a raceline needs a centerline, and a teacher needs a
    # raceline). The trace is cached, so the cost is paid once per map.
    clearance = kw.pop("min_clearance", DEFAULT_LANE_CLEARANCE)
    t = _b(Track.from_ros_map(name, **kw))
    return _with_auto_centerline(t, clearance, kw.get("seed_xy"))


def load_many(names, **kw) -> List[Track]:
    return [load(n, **kw) for n in names]


def random_set(n: int, seed: int = 0, styles=("competition", "competition", "hallway", "circuit")) -> List[Track]:
    """n procedural tracks, cycling through styles, seeds derived from `seed`."""
    return [Track.generate_random(seed * 1000 + i, style=styles[i % len(styles)]) for i in range(n)]
