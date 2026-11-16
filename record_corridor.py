"""Corridor flight plan: record every reference layer and the test flight, one command.

The plan (DroneLocalization project memo of 2026-11-15): climb to the cruise
altitude, fly most of the route there over a corridor that is mapped at the
cruise altitude only, descend at the far end. Lower layers exist only in a zone
at each end, as long as the climb / descent needs them:

    <prefix>_to_500m      takeoff end (west), 500 m: the first km       id to500
    <prefix>_to_1000m     then 1000 m, overlapping the 500 m zone       id to1000
    <prefix>_2000m        cruise layer, from the 1000 m zone to the
                          1000 m zone of the other end                  id main
    <prefix>_ld_1000m     landing end (east), 1000 m                    id ld1000
    <prefix>_ld_500m      the last km, 500 m                            id ld500
    <prefix>_flight       the test flight: hold at the lowest layer, climb,
                          cruise weaving across the corridor axis,
                          descent, hold                                 (query)

    python record_corridor.py                       # 26 x 4.9 km, east of Bochkivtsi
    python record_corridor.py --dry-run             # geometry and commands only
    python record_corridor.py --prefix steppe --lat 48.2 --lon-west 32.84 --length-km 40

Then, in the DroneLocalization folder: python scripts/build_corridor_project.py

Layers are recorded with the recipe of the best maps so far
(run_parallel_bochkivtsi.py, preset max): survey legs north-south, heading-hold
0, a ground-truth anchor every 500 m, 25 / 100 / 150 m/s and zoom 18 / 18 / 17
for 500 / 1000 / 2000 m. The corridor therefore runs west-east, so the legs
cross it like they cross the Bochkivtsi map.

Altitudes are heights above the ground: every recording flies in the 'msl'
reference at (median DEM height of its own area) + (nominal height), so a
"500 m" layer and the flight's hold at "500 m" see the ground from the same
distance although their maps have different lowest points. The medians come
from one DEM download of the corridor (cached in .tile_cache, reused by the
cruise-layer recording). --ground-msl skips the DEM and assumes flat ground.

Layout 'steps' (default): every layer covers only the part of the corridor the
flight passes at its altitude, like stairs: a layer starts where a descent
would first use it and ends where a climb leaves it for the next coarser layer
(the localizer's switch ratio 1.25 around the boundary between two layers),
plus --zone-reserve-m on both sides, so neighbouring layers overlap partly and
no ground is mapped at an altitude it is not flown at. Layout 'nested' (the
first version, 2026-11-15): the coarser layers also cover the finer layers'
zones, i.e. the cruise layer spans the whole corridor.
The flight is rendered on its own narrow strip of the corridor at zoom 18 (a
zoom-17 map is blurred below ~1000 m); the strip keeps the map at the size
that was recorded before (--max-megapixels).

Recordings run --jobs at a time (default 3), longest first. A folder whose
manifest.json says 'complete' is skipped, so the command can be repeated after
an interruption. output/<prefix>_plan.json lists everything for the build
script.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from make_edge_scenarios import FPS, Frame, inv_merc, merc

ROOT = Path(__file__).resolve().parent
# simulator/config.py camera: 8.8 mm sensor width, 13.2 mm focal length, 16:9
SENSOR_OVER_FOCAL = 8.8 / 13.2
# run_parallel_bochkivtsi.py, preset max
RECIPE_SPEED = {500: 25.0, 1000: 100.0, 2000: 150.0}
ANCHOR_SPACING_M = 500.0
SWITCH_RATIO = 1.25  # DroneLocalization localization.layer_scale_switch_ratio
SURVEY_BUFFER_M = 60.0  # simulator/planning/survey_planner.py safety_buffer
TESTED_MEGAPIXELS = 358.0  # Bochkivtsi map at zoom 18, the largest recorded so far


def footprint(height_m: float) -> tuple[float, float]:
    width = height_m * SENSOR_OVER_FOCAL
    return width, width * 9.0 / 16.0


def layer_speed(altitude: float) -> float:
    return RECIPE_SPEED.get(int(altitude), min(150.0, max(25.0, altitude * 0.075)))


def layer_zoom(altitude: float) -> int:
    return 18 if altitude < 1500 else 17


def megapixels(length_m: float, width_m: float, zoom: int, lat: float) -> float:
    metres_per_px = 2 * math.pi * 6378137.0 * math.cos(math.radians(lat)) / (256 * 2**zoom)
    return length_m * width_m / metres_per_px**2 / 1e6


def corridor_bbox(lat_c: float, lon_west: float, length_m: float, width_m: float):
    """(lat_min, lon_min, lat_max, lon_max) of a west-east corridor."""
    gs = math.cos(math.radians(lat_c))
    x_w, cy = merc(lat_c, lon_west)
    lat_s, _ = inv_merc(x_w, cy - width_m / 2 / gs)
    lat_n, lon_e = inv_merc(x_w + length_m / gs, cy + width_m / 2 / gs)
    return (lat_s, lon_west, lat_n, lon_e)


def rect_bbox(frame: Frame, x0: float, x1: float, half_y: float):
    """Bbox of the local rectangle x0..x1 (east), -half_y..half_y (north)."""
    lat_s, lon_w = frame.to_ll(x0, -half_y)
    lat_n, lon_e = frame.to_ll(x1, half_y)
    return (lat_s, lon_w, lat_n, lon_e)


def ground_medians(dem_bbox, rects: dict[str, tuple], cache_dir: Path) -> dict[str, float]:
    """Median DEM height (m above sea level) inside each rect (lat/lon bboxes)."""
    from simulator.terrain.tile_loader import download_elevation

    path = download_elevation(*dem_bbox, zoom=15, cache_dir=str(cache_dir))
    return dem_medians(path, rects)


def dem_medians(path: str, rects: dict[str, tuple]) -> dict[str, float]:
    import numpy as np
    import rasterio
    from rasterio.windows import Window, from_bounds

    out = {}
    with rasterio.open(path) as src:
        full = Window(0, 0, src.width, src.height)
        for name, (lat_s, lon_w, lat_n, lon_e) in rects.items():
            left, bottom = merc(lat_s, lon_w)
            right, top = merc(lat_n, lon_e)
            window = from_bounds(left, bottom, right, top, src.transform)
            window = window.intersection(full).round_offsets().round_lengths()
            if window.width < 1 or window.height < 1:
                raise SystemExit(f"DEM {path} does not cover '{name}'")
            if src.count >= 3:  # Terrarium RGB
                r, g, b = (band.astype(np.float64) for band in src.read([1, 2, 3], window=window))
                heights = r * 256.0 + g + b / 256.0 - 32768.0
            else:
                heights = src.read(1, window=window).astype(np.float64)
            heights = heights[np.isfinite(heights)]
            out[name] = float(np.median(heights))
    return out


def zone_spans(chain: list[float], args, route_start: float, half_x: float) -> dict[float, tuple]:
    """Along-track span (m from a corridor end) each layer covers at that end.

    The test flight holds at the lowest layer, then climbs at --rate while flying
    at --speed (the landing end is the mirror image). Climbing, the localizer
    leaves a layer for the next coarser one when that one is nearer in scale by
    the switch ratio; descending, it enters the finer layer at the same boundary
    divided by the ratio. Layout 'steps': a layer starts where a descent would
    first use it and ends where a climb leaves it, so neighbours overlap by the
    hysteresis band plus the reserve on both sides. Layout 'nested': every layer
    starts at the corridor end (the coarser ones lie over the finer ones).
    The cruise layer ends at the corridor centre here; the caller mirrors it.
    """
    low = chain[-1]
    root = math.sqrt(SWITCH_RATIO)
    pad = SURVEY_BUFFER_M + args.zone_reserve_m

    def along(altitude: float) -> float:
        seconds = args.hold_s + max(0.0, altitude - low) / args.rate
        return route_start + args.speed * seconds

    spans = {}
    for i, layer in enumerate(chain):
        start, end = 0.0, half_x
        if i > 0:  # has a coarser neighbour: ends where a climb leaves it
            leave = along(math.sqrt(layer * chain[i - 1]) * root)
            end = min(half_x, math.ceil((leave + pad) / 500.0) * 500.0)
        if args.layout == "steps" and i < len(chain) - 1:  # has a finer neighbour
            enter = along(math.sqrt(layer * chain[i + 1]) / root)
            start = max(0.0, math.floor((enter - pad) / 500.0) * 500.0)
        if end - start < 1000.0:
            raise SystemExit(f"layer {layer:.0f} m: zone {start:.0f}..{end:.0f} m is too short")
        spans[layer] = (start, end)
    return spans


def build_plan(args, ground: dict[str, float] | None = None) -> dict:
    """Geometry of all recordings; ``ground`` = DEM medians per area (None: not known yet)."""
    length, width = args.length_km * 1000.0, args.width_km * 1000.0
    lows = sorted((float(v) for v in args.low_layers.split(",") if v.strip()), reverse=True)
    cruise, low = float(args.cruise), min(lows)
    if not lows or max(lows) >= cruise:
        raise SystemExit("--low-layers must be below --cruise")
    bbox = corridor_bbox(args.lat, args.lon_west, length, width)
    frame = Frame(bbox)
    half_x = length / 2
    margin = math.hypot(*footprint(cruise)) / 2  # scenario route check, nadir
    route_start = max(args.route_inset_m, margin + 100.0)
    strip_half = max(args.strip_km * 1000.0 / 2, margin + args.weave_m + 100.0)

    chain = [cruise] + lows
    spans = zone_spans(chain, args, route_start, half_x)
    c0 = spans[cruise][0]
    areas = {"main": rect_bbox(frame, -half_x + c0, half_x - c0, width / 2)}
    layers = [
        {
            "id": "main",
            "altitude_m": cruise,
            "name": f"{args.prefix}_{cruise:.0f}m",
            "area": "main",
            "span_km": [c0 / 1000.0, (length - c0) / 1000.0],
        }
    ]
    for layer in lows:
        z0, z1 = spans[layer]
        zhalf = min(width, 2000.0 + 1.5 * footprint(layer)[0]) / 2
        for side, x0, x1 in (
            ("to", -half_x + z0, -half_x + z1),
            ("ld", half_x - z1, half_x - z0),
        ):
            key = f"{side}{layer:.0f}"
            areas[key] = rect_bbox(frame, x0, x1, zhalf)
            layers.append(
                {
                    "id": key,
                    "altitude_m": layer,
                    "name": f"{args.prefix}_{side}_{layer:.0f}m",
                    "area": key,
                    "span_km": [(x0 + half_x) / 1000.0, (x1 + half_x) / 1000.0],
                }
            )
    areas["flight"] = rect_bbox(frame, -half_x, half_x, strip_half)

    for layer in layers:
        b = areas[layer["area"]]
        f = Frame(b)
        layer["bbox"] = list(b)
        layer["speed_m_s"] = layer_speed(layer["altitude_m"])
        layer["zoom"] = layer_zoom(layer["altitude_m"])
        layer["megapixels"] = megapixels(2 * f.half[0], 2 * f.half[1], layer["zoom"], args.lat)
        layer["km2"] = 4 * f.half[0] * f.half[1] / 1e6
        layer["folder"] = str(ROOT / "output" / layer["name"])
        if ground is not None:
            layer["ground_msl_m"] = round(ground[layer["area"]], 1)
            layer["altitude_msl_m"] = round(ground[layer["area"]] + layer["altitude_m"])

    # Test flight: straight over the end zones (hold, climb / descent, hold), weaving
    # north-south over the cruise layer in between.
    x0, x1 = -half_x + route_start, half_x - route_start
    low_id = f"{low:.0f}"
    g_to = ground[f"to{low_id}"] if ground else 0.0
    g_ld = ground[f"ld{low_id}"] if ground else 0.0
    g_main = ground["main"] if ground else 0.0
    start, top, end = g_to + low, g_main + cruise, g_ld + low
    climb = max(1, math.ceil((top - start) / args.rate))
    descent = max(1, math.ceil((top - end) / args.rate))
    xa = x0 + args.speed * (args.hold_s + climb)
    xb = x1 - args.speed * (args.hold_s + descent) * 1.01
    half_wave = args.weave_period_km * 1000.0 / 2
    turns = int((xb - xa) // half_wave) if args.weave_m > 0 else 0
    route = [(x0, 0.0), (xa, 0.0)]
    for i in range(turns):
        sign = 1.0 if i % 2 == 0 else -1.0
        route.append((xa + (i + 0.5) * (xb - xa) / turns, sign * args.weave_m))
    route += [(xb, 0.0), (x1, 0.0)]
    route_len = sum(math.dist(a, b) for a, b in zip(route, route[1:]))
    duration = int(route_len / args.speed / 1.01)
    t_climb, t_cruise = args.hold_s, args.hold_s + climb
    t_descent, t_low = duration - args.hold_s - descent, duration - args.hold_s
    if t_descent - t_cruise < 30:
        raise SystemExit(
            f"corridor too short: {t_descent - t_cruise:.0f} s of cruise between climb and descent"
        )
    keys = [
        (0.0, start),
        (t_climb, start),
        (t_cruise, top),
        (t_descent, top),
        (t_low, end),
        (duration, end),
    ]
    flight = {
        "name": f"{args.prefix}_flight",
        "bbox": list(areas["flight"]),
        "zoom": args.flight_zoom,
        "megapixels": megapixels(length, 2 * strip_half, args.flight_zoom, args.lat),
        "duration_s": duration,
        "cruise_s": t_descent - t_cruise,
        "route_km": route_len / 1000.0,
        "scenario": str(ROOT / "scenarios" / f"{args.prefix}_flight.json"),
        "recordings": [
            {
                "date": d,
                "folder": str(
                    ROOT / "output" / (f"{args.prefix}_flight" + (f"_wayback_{d}" if d else ""))
                ),
            }
            for d in [""] + list(args.wayback)
        ],
    }
    scenario = {
        "version": 1,
        "name": flight["name"],
        "description": (
            f"Corridor flight plan, generated by record_corridor.py: hold {args.hold_s:g} s at the "
            f"{low:.0f} m layer, climb to {cruise:.0f} m, cruise {flight['cruise_s']:.0f} s over ground "
            f"mapped at {cruise:.0f} m only, descent, hold. Lower layers {[int(a) for a in lows]} m "
            f"exist only in the end zones. Altitudes above sea level (--altitude-reference msl): "
            f"ground {g_to:.0f} / {g_main:.0f} / {g_ld:.0f} m at takeoff / corridor / landing. Map "
            f"bbox (lat_min, lon_min, lat_max, lon_max) = {[round(v, 9) for v in areas['flight']]}; "
            f"route in local metres of that map, {route_len / 1000:.1f} km at {args.speed:g} m/s; "
            f"nadir, yaw 0; vertical rate <= {args.rate:g} m/s."
        ),
        "duration_s": float(duration),
        "layers_m": sorted(chain),
        "phases": [
            {
                "from_s": 0.0,
                "to_s": t_climb,
                "label": f"hold_{low:.0f}",
                "expected_layer_altitude_m": low,
            },
            {"from_s": t_climb, "to_s": t_cruise, "label": "climb"},
            {
                "from_s": t_cruise,
                "to_s": t_descent,
                "label": "cruise",
                "expected_layer_altitude_m": cruise,
            },
            {"from_s": t_descent, "to_s": t_low, "label": "descent"},
            {
                "from_s": t_low,
                "to_s": float(duration),
                "label": f"hold_{low:.0f}_landing",
                "expected_layer_altitude_m": low,
            },
        ],
        "route": [{"x_m": round(x, 1), "y_m": round(y, 1)} for x, y in route],
        "profiles": {
            "altitude_m": [{"time_s": float(t), "value": round(a, 1)} for t, a in keys],
            "pitch_deg": [{"time_s": 0.0, "value": 0.0}],
            "roll_deg": [{"time_s": 0.0, "value": 0.0}],
            "yaw_deg": [{"time_s": 0.0, "value": 0.0}],
        },
    }
    return {
        "prefix": args.prefix,
        "created": datetime.now().isoformat(timespec="seconds"),
        "corridor": {"bbox": list(bbox), "length_km": args.length_km, "width_km": args.width_km},
        "altitude_reference": "msl",
        "ground_msl_m": {k: round(v, 1) for k, v in (ground or {}).items()},
        "layers": layers,
        "flight": flight,
        "scenario": scenario,
        "areas": {k: list(v) for k, v in areas.items()},
    }


def bbox_args(b) -> list[str]:
    return [
        "--lat_min",
        repr(b[0]),
        "--lon_min",
        repr(b[1]),
        "--lat_max",
        repr(b[2]),
        "--lon_max",
        repr(b[3]),
    ]


def output_args(folder: Path) -> list[str]:
    return [
        "--video-file", (folder / "video.mp4").as_posix(),
        "--calib-file", (folder / "calibration.json").as_posix(),
        "--gt-file", (folder / "ground_truth.json").as_posix(),
        "--telemetry-file", (folder / "telemetry.csv").as_posix(),
        "--manifest-file", (folder / "manifest.json").as_posix(),
    ]  # fmt: skip


def jobs_of(plan: dict, args, python: str) -> list[dict]:
    common = [
        "--renderer",
        args.renderer,
        "--fast",
        "--no-display",
        "--yes",
        "--altitude-reference",
        "msl",
    ]
    base = [python, "-u", "-m", "simulator.main", "--mode", "record"]
    jobs = []
    for layer in plan["layers"]:
        slots = max(1, round(ANCHOR_SPACING_M / layer["speed_m_s"]))
        folder = Path(layer["folder"])
        cmd = base + [
            "--altitude", str(layer.get("altitude_msl_m", layer["altitude_m"])),
            "--speed", f"{layer['speed_m_s']:g}",
            "--zoom", str(layer["zoom"]),
            "--heading-hold-deg", "0",
            "--anchor-max-spacing-slots", str(slots),
            "--anchor-spacing-slots", str(max(1, slots // 2)),
        ]  # fmt: skip
        cmd += bbox_args(layer["bbox"]) + output_args(folder) + common
        # rough flight time: area / (line spacing x speed); the slow low layers dominate
        weight = layer["km2"] * 1e6 / (0.7 * footprint(layer["altitude_m"])[0] * layer["speed_m_s"])
        jobs.append({"name": layer["name"], "folder": folder, "cmd": cmd, "weight": weight})
    flight = plan["flight"]
    for rec in flight["recordings"]:
        folder = Path(rec["folder"])
        cmd = base + [
            "--scenario", flight["scenario"],
            "--speed", f"{args.speed:g}",
            "--zoom", str(args.wayback_zoom if rec["date"] else flight["zoom"]),
            "--max-frames", str(flight["duration_s"] * FPS),
            "--frame-gt-file", (folder / "video.frames.jsonl").as_posix(),
        ]  # fmt: skip
        if rec["date"]:
            cmd += ["--map-date", rec["date"]]
        cmd += bbox_args(flight["bbox"]) + output_args(folder) + common
        jobs.append(
            {"name": folder.name, "folder": folder, "cmd": cmd, "weight": flight["duration_s"]}
        )
    return sorted(jobs, key=lambda j: -j["weight"])


def manifest_status(folder: Path) -> str | None:
    try:
        return json.loads((folder / "manifest.json").read_text(encoding="utf-8")).get("status")
    except (OSError, ValueError):
        return None


def same_map(job: dict) -> bool:
    """Was the complete recording in the job's folder made with this job's bbox?"""
    try:
        cfg = json.loads((job["folder"] / "manifest.json").read_text(encoding="utf-8"))["config"]
    except (OSError, ValueError, KeyError):
        return False
    cmd = job["cmd"]
    return all(
        abs(float(cfg.get(key, "nan")) - float(cmd[cmd.index(f"--{key}") + 1])) < 1e-7
        for key in ("lat_min", "lon_min", "lat_max", "lon_max")
    )


def last_log_line(path: Path) -> str:
    try:
        with open(path, "rb") as stream:
            stream.seek(0, os.SEEK_END)
            stream.seek(max(0, stream.tell() - 4096))
            text = stream.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    lines = [s.strip() for s in text.replace("\r", "\n").split("\n") if s.strip()]
    return lines[-1][:110] if lines else ""


def minutes(seconds: float) -> str:
    return f"{seconds / 60:.1f} min"


def run_jobs(jobs: list[dict], parallel: int, status_every: float) -> bool:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    waiting, running, results = list(jobs), [], {}
    last_status = time.time()
    while waiting or running:
        while waiting and len(running) < parallel:
            job = waiting.pop(0)
            job["folder"].mkdir(parents=True, exist_ok=True)
            job["log"] = open(job["folder"] / "generation.log", "w", encoding="utf-8", buffering=1)
            job["proc"] = subprocess.Popen(
                job["cmd"], cwd=str(ROOT), env=env, stdout=job["log"], stderr=subprocess.STDOUT
            )
            job["started"] = time.time()
            running.append(job)
            print(f"[{datetime.now():%H:%M:%S}] started  {job['name']}", flush=True)
        time.sleep(2.0)
        for job in list(running):
            code = job["proc"].poll()
            if code is None:
                continue
            running.remove(job)
            job["log"].close()
            status = manifest_status(job["folder"])
            results[job["name"]] = code == 0 and status == "complete"
            print(
                f"[{datetime.now():%H:%M:%S}] finished {job['name']}: exit={code}, manifest={status}, "
                f"{minutes(time.time() - job['started'])}"
                + ("" if results[job["name"]] else f"  <-- see {job['folder'] / 'generation.log'}"),
                flush=True,
            )
        if running and time.time() - last_status >= status_every:
            last_status = time.time()
            for job in running:
                print(
                    f"   {job['name']:28s} {minutes(time.time() - job['started']):>9s}  "
                    f"{last_log_line(job['folder'] / 'generation.log')}",
                    flush=True,
                )
            if waiting:
                print(f"   waiting: {', '.join(j['name'] for j in waiting)}", flush=True)
    return all(results.values())


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--prefix", default="corridor", help="recording / scenario name prefix")
    ap.add_argument("--lat", type=float, default=48.4215, help="latitude of the corridor axis")
    ap.add_argument(
        "--lon-west", type=float, default=26.18, help="longitude of the west (takeoff) end"
    )
    ap.add_argument("--length-km", type=float, default=26.0)
    ap.add_argument(
        "--width-km", type=float, default=4.9, help="north-south size of the cruise layer"
    )
    ap.add_argument("--cruise", type=float, default=2000.0, help="cruise layer, m above the ground")
    ap.add_argument(
        "--low-layers", default="1000,500", help="layers of the end zones, m above the ground"
    )
    ap.add_argument("--speed", type=float, default=50.0, help="test flight, m/s")
    ap.add_argument("--rate", type=float, default=20.0, help="test flight climb / descent, m/s")
    ap.add_argument(
        "--hold-s", type=float, default=20.0, help="hold at the lowest layer at each end"
    )
    ap.add_argument(
        "--strip-km", type=float, default=2.4, help="north-south size of the flight's map"
    )
    ap.add_argument("--flight-zoom", type=int, default=18)
    ap.add_argument(
        "--wayback-zoom",
        type=int,
        default=17,
        help="zoom of the --wayback flights: older Esri Wayback releases lack zoom-18 tiles "
        "in places (404), as the existing wayback recordings (zoom 17) did",
    )
    ap.add_argument(
        "--route-inset-m", type=float, default=1200.0, help="route ends, from the corridor ends"
    )
    ap.add_argument(
        "--weave-m",
        type=float,
        default=335.0,
        help="the cruise part weaves this far north and south of the axis (0 = straight); "
        "the flight's map is widened to fit, see --max-megapixels",
    )
    ap.add_argument("--weave-period-km", type=float, default=4.0, help="one full weave")
    ap.add_argument(
        "--layout",
        choices=["steps", "nested"],
        default="steps",
        help="steps: each layer covers only the part of the corridor flown at its altitude, "
        "neighbours overlap; nested: the coarser layers also cover the finer layers' zones",
    )
    ap.add_argument(
        "--zone-reserve-m",
        type=float,
        default=1000.0,
        help="added to each side of a zone beyond the altitude where the layer is switched",
    )
    ap.add_argument(
        "--wayback", action="append", default=[], help="also fly on this Esri Wayback date"
    )
    ap.add_argument(
        "--ground-msl", type=float, help="assume flat ground at this height, no DEM download"
    )
    ap.add_argument(
        "--max-megapixels", type=float, default=400.0, help="largest map of one recording"
    )
    ap.add_argument("--jobs", type=int, default=3, help="recordings at a time")
    ap.add_argument("--renderer", default="auto", choices=["auto", "gpu", "cpu"])
    ap.add_argument("--status-every", type=float, default=60.0)
    ap.add_argument("--only", default="", help="comma-separated recording names (default: all)")
    ap.add_argument("--force", action="store_true", help="record again over complete recordings")
    ap.add_argument(
        "--dry-run", action="store_true", help="print the plan and the commands, record nothing"
    )
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    python = ROOT / ".venv" / "Scripts" / "python.exe"
    python = str(python) if python.exists() else sys.executable

    plan = build_plan(args)  # geometry first: the DEM areas come from it
    if args.ground_msl is not None:
        ground = {key: float(args.ground_msl) for key in plan["areas"]}
    elif args.dry_run:
        ground = None
    else:
        ground = ground_medians(
            tuple(plan["corridor"]["bbox"]),
            {k: tuple(v) for k, v in plan["areas"].items()},
            ROOT / ".tile_cache",
        )
    plan = build_plan(args, ground)

    b = plan["corridor"]["bbox"]
    print(
        f"Corridor {args.length_km:g} x {args.width_km:g} km, bbox {b[0]:.6f},{b[1]:.6f},{b[2]:.6f},{b[3]:.6f}"
    )
    if ground is None:
        print(
            "Ground heights not read (dry run): altitudes below are above the ground, not above sea level"
        )
    print(
        f"{'recording':28s} {'layer':>7s} {'from-to km':>11s} {'ground':>7s} {'area km2':>9s} {'zoom':>4s} {'map MP':>7s} {'m/s':>5s}"
    )
    rows = [
        (
            layer["name"],
            f"{layer['altitude_m']:.0f} m",
            "{:.1f}-{:.1f}".format(*layer["span_km"]),
            layer.get("ground_msl_m"),
            layer["km2"],
            layer["zoom"],
            layer["megapixels"],
            layer["speed_m_s"],
        )
        for layer in plan["layers"]
    ]
    f = plan["flight"]
    rows.append(
        (
            f["name"],
            "flight",
            f"0.0-{args.length_km:.1f}",
            None,
            args.length_km * args.strip_km,
            f["zoom"],
            f["megapixels"],
            args.speed,
        )
    )
    for name, what, span, g, km2, zoom, mp, speed in rows:
        print(
            f"{name:28s} {what:>7s} {span:>11s} {'' if g is None else f'{g:.0f} m':>7s} {km2:9.1f} {zoom:4d} {mp:7.0f} {speed:5g}"
        )
    print(
        f"Flight: {f['duration_s']} s, route {f['route_km']:.1f} km, cruise {f['cruise_s']:.0f} s "
        f"({100 * f['cruise_s'] / f['duration_s']:.0f} % of the flight)"
    )
    too_big = [r[0] for r in rows if r[6] > args.max_megapixels]
    if too_big:
        print(
            f"ERROR: map above --max-megapixels {args.max_megapixels:g} for {too_big}. The renderer keeps the "
            f"map on the GPU as float32 (12 bytes per pixel) and the hillshade needs several such copies in "
            f"RAM; the largest map recorded so far has {TESTED_MEGAPIXELS:.0f} MP. Shorten the corridor, "
            f"narrow --strip-km, or raise the limit knowingly."
        )
        return 1

    jobs = jobs_of(plan, args, python)
    if args.only:
        wanted = {s.strip() for s in args.only.split(",") if s.strip()}
        unknown = wanted - {j["name"] for j in jobs}
        if unknown:
            print(
                f"ERROR: unknown recording(s) {sorted(unknown)}; known: {[j['name'] for j in jobs]}"
            )
            return 1
        jobs = [j for j in jobs if j["name"] in wanted]
    if args.dry_run:
        for job in jobs:
            print("\n" + " ".join(f'"{c}"' if " " in c else c for c in job["cmd"]))
        return 0

    scenario_path = Path(f["scenario"])
    scenario_path.parent.mkdir(exist_ok=True)
    scenario_path.write_text(json.dumps(plan.pop("scenario"), indent=1), encoding="utf-8")
    plan_path = ROOT / "output" / f"{args.prefix}_plan.json"
    plan_path.parent.mkdir(exist_ok=True)
    plan_path.write_text(json.dumps(plan, indent=1), encoding="utf-8")
    print(f"Scenario: {scenario_path}\nPlan:     {plan_path}")

    todo = []
    for job in jobs:
        if manifest_status(job["folder"]) == "complete" and not args.force:
            if not same_map(job):
                print(
                    f"ERROR: {job['folder']} holds a complete recording of another area or "
                    f"scenario. Use another --prefix, or --force to record over it."
                )
                return 1
            print(f"skip {job['name']} (complete)")
        else:
            todo.append(job)
    started = time.time()
    ok = run_jobs(todo, max(1, args.jobs), args.status_every) if todo else True
    print(f"\n{'recording':28s} status")
    for job in jobs:
        print(f"{job['name']:28s} {manifest_status(job['folder']) or 'MISSING'}")
    print(f"Total {minutes(time.time() - started)}")
    if ok:
        print(
            "\nNext, in the DroneLocalization folder:\n"
            f'  .\\.venv\\Scripts\\python.exe scripts\\build_corridor_project.py --plan "{plan_path}"'
        )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
