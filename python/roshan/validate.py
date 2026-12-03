"""The fire model against observed fires (PT-FireSprd v2, Benali et al. 2023, Zenodo 16279793).

    uv run --group validate python -m roshan.validate calibrate    # spread rates per land-cover class
    uv run --group validate python -m roshan.validate test         # fronts of the held-out fires
    uv run --group validate python -m roshan.validate test --set 2=TU5 5=SH5 --label try

Unpack the archive into `data/firesprd/`. Fires are split once (`splits/firesprd_test.txt`):
`calibrate` reads the others, `test` reads only those. Maps and weather are fetched once and
kept under `data/`. Results go to `runs/validate/`.
"""

import argparse
import csv
import math
from datetime import datetime, timedelta
from pathlib import Path
from statistics import median

import numpy as np
from rasterio.enums import MergeAlg
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import transform
from scipy import ndimage

from roshan import _core, geo, weather
from roshan.scenario import Scenario

DATA = Path("data/firesprd")
L2 = DATA / "L2_FireBehavior" / "PT-FireProg_v2.0_L2"
SPLIT = Path("splits/firesprd_test.txt")
OUT = Path("runs/validate")
MARGIN_M = 1500  # map around a fire's final extent
PURE = 0.7  # share of one land-cover class for a spread rate to count for that class
HORIZONS_H = (1, 3, 6, 12)
CLASSES = {2: "needle-leaved", 3: "broadleaved deciduous", 4: "broadleaved evergreen", 5: "shrub",
           6: "permanent herbaceous", 7: "periodically herbaceous"}  # fmt: skip


_down = False  # a download failed in this run


def layer(year):
    """The land-cover layer mapped before a fire of that year, or None."""
    # ponytail: fires up to 2018 are already burnt in the 2018 layer (images from mid-2017 on)
    # and are left out. Upgrade: an older land-cover product for 2015-2018.
    return 2021 if year >= 2022 else 2018 if year >= 2019 else None


def _time(text):
    """A time of the data, or None where it holds 'na' or 'uncertain'."""
    try:
        return datetime.strptime(text.strip(), "%Y-%m-%d %H:%M")
    except ValueError:
        return None


def progressions():
    """Every polygon of the behaviour layer as a dict: its attributes, `start` and `end` as
    datetimes (local time) or None, `rings` as its outlines in EPSG:3035. Type `z` is an ignition or a zone
    seen burning at `start`; type `p` is the area that burned between `start` and `end`."""
    import shapefile  # pyshp, in the dependency group `validate`

    parts = {k: open(f"{L2}.{k}", "rb") for k in ("shp", "dbf", "shx")}
    rows = []
    for item in shapefile.Reader(**parts).iterShapeRecords():
        d = item.record.as_dict()
        d["type"] = d["type"].lower()
        d["start"], d["end"] = _time(d["sdate"]), _time(d["edate"])
        # The raw rings, not the library's GeoJSON: that conversion fails on the file's
        # degenerate rings. Holes are handled when the rings are painted (see `inside`).
        xs, ys = transform("EPSG:32629", "EPSG:3035", *zip(*(q[:2] for q in item.shape.points)))
        ends = [*item.shape.parts[1:], len(xs)]
        d["rings"] = [list(zip(xs[a:b], ys[a:b])) for a, b in zip(item.shape.parts, ends) if b - a >= 4]
        rows.append(d)
    return rows


def fires(rows):
    """Polygons by fire, for the fires with a land-cover layer; and the names of the test fires."""
    by_fire = {}
    for d in rows:
        if layer(d["year"]):
            by_fire.setdefault(d["fname"], []).append(d)
    if not SPLIT.exists():  # written once, then frozen like the seed files beside it
        SPLIT.write_text("".join(f"{name}\n" for name in sorted(by_fire)[::4]))
    return by_fire, set(SPLIT.read_text().split())


def extent(polygons):
    """Width and height in metres of the map around a fire, and its centre in EPSG:3035."""
    xs, ys = zip(*(q for d in polygons for ring in d["rings"] for q in ring))
    size = [max(v) - min(v) + 2 * MARGIN_M for v in (xs, ys)]
    return size, ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)


def terrain(name, polygons):
    """The map around a fire (fetched once) and its weather rows. None, with the reason
    printed, for a fire that is too large for one land-cover request or whose download failed:
    such a fire is named, not silently dropped, and the next run tries it again. After one
    failed download the run asks for no further map: a server that is down can take two
    minutes to say so."""
    global _down
    size, (cx, cy) = extent(polygons)
    path = DATA / "maps" / f"{name}.npz"
    (lon,), (lat,) = transform("EPSG:3035", "EPSG:4326", [cx], [cy])
    times = [t for d in polygons for t in (d["start"], d["end"]) if t]
    days = [(t + shift).strftime("%Y-%m-%d") for t, shift in ((min(times), timedelta(0)), (max(times), timedelta(1)))]
    try:
        if path.exists():
            scenario = Scenario.load(path)
        else:
            nx, ny = (math.ceil(v / 10) for v in size)
            if nx > geo.MAX_CELLS[0] or ny > geo.MAX_CELLS[1]:
                print(f"{name}: skipped, {nx} x {ny} cells is more than one land-cover request")
                return None
            if _down:
                print(f"{name}: skipped, no map and the download failed before")
                return None
            scenario = geo.fetch(lat, lon, size[0] / 1000, size[1] / 1000, year=layer(polygons[0]["year"]))
            path.parent.mkdir(parents=True, exist_ok=True)
            scenario.save(path)
        return scenario, weather.hourly(lat, lon, *days)
    except OSError as error:
        print(f"{name}: skipped, {error}")
        _down = True
        return None


def inside(scenario, d):
    """Cells whose centre lies in a polygon of the data: inside an odd number of its rings, so
    a hole is outside and an island in a hole is inside."""
    if not d["rings"]:
        return np.zeros(scenario.fuel.shape, bool)
    grid = from_origin(*scenario.meta["origin"], scenario.cell_m, scenario.cell_m)
    rings = [{"type": "Polygon", "coordinates": [ring]} for ring in d["rings"]]
    return rasterize(rings, out_shape=scenario.fuel.shape, transform=grid, merge_alg=MergeAlg.add) % 2 == 1


def observed(scenario, polygons):
    """When each cell was first seen burned, as a datetime64 raster (NaT = never)."""
    when = np.full(scenario.fuel.shape, np.datetime64("NaT", "s"))
    seen = [(d["end"] if d["type"] == "p" else d["start"], d) for d in polygons]
    for t, d in sorted(((t, d) for t, d in seen if t), key=lambda x: x[0], reverse=True):
        when[inside(scenario, d)] = np.datetime64(t, "s")  # earlier polygons are painted last
    return when


def edge(m):
    return m & ~ndimage.binary_erosion(m, np.ones((3, 3), bool))


def compare(sim, obs, start, cell_m):
    """Simulated against observed burned area, both including the area `start` burned before.
    Returns Sørensen overlap and area ratio of what burned since, and the mean distance in
    metres between the two fronts where either moved."""
    new_sim, new_obs = sim & ~start, obs & ~start
    total = int(new_sim.sum()) + int(new_obs.sum())
    overlap = 2 * int((new_sim & new_obs).sum()) / total if total else math.nan
    ratio = new_sim.sum() / new_obs.sum() if new_obs.any() else math.nan
    # A front that did not move stays on the start line, so the distance is taken to the whole
    # outline of the other area but only from the cells that advanced.
    apart = []
    for a, b in ((sim, obs), (obs, sim)):
        moved = edge(a) & ~start
        if moved.any() and b.any():
            apart.append(float(ndimage.distance_transform_edt(~edge(b))[moved].mean()) * cell_m)
    return overlap, float(ratio), sum(apart) / len(apart) if apart else math.nan


def test_fire(name, polygons, rows):
    """One row per start time and later observation of a fire: the fire is started from what
    had burned at the start and run to the later observations within the longest horizon.
    False for a fire without a map."""
    loaded = terrain(name, polygons)
    if not loaded:
        return False
    scenario, hours = loaded
    scenario.fuel = geo.to_fuel(scenario.landcover)  # the table as it is now
    burnable = scenario.fuel > 0
    when = observed(scenario, polygons)
    times = sorted({d["end"] for d in polygons if d["type"] == "p" and d["end"]})
    # A run starts at an observation or where an ignition or burning zone was reported.
    for t0 in sorted({*times, *(d["start"] for d in polygons if d["type"] == "z" and d["start"])}):
        later = [t for t in times if timedelta(0) < t - t0 <= timedelta(hours=HORIZONS_H[-1] * 1.25)]
        start = when <= np.datetime64(t0, "s")  # NaT compares false
        if not later or not start.any():
            continue
        # ponytail: the fire is taken to be alive where it advanced last (what was first seen
        # burned at the start time) and out everywhere else; older flanks that still burn are
        # missed. Upgrade: an active-front layer from the thermal detections.
        alive = when == np.datetime64(t0, "s")
        ys, xs = np.nonzero(edge(start) & alive)
        run = Scenario(
            fuel=np.where(start, 0, scenario.fuel).astype(np.uint8),
            cell_m=scenario.cell_m,
            elevation=scenario.elevation,
            ignitions=list(zip(xs.tolist(), ys.tolist())),
            # ponytail: fuel moisture of the start hour for the whole run; the night's recovery
            # is not followed. Upgrade: restart the run every hour with that hour's moisture.
            moisture=weather.moisture(*weather.at(hours, t0)[1:3]),
            wind=weather.wind_schedule(hours, t0),
        )
        run.fuel[ys, xs] = scenario.fuel[ys, xs]
        arrival = _core.burn(run.to_dict(), (later[-1] - t0).total_seconds())
        for t1 in later:
            elapsed = (t1 - t0).total_seconds()
            obs = when <= np.datetime64(t1, "s")
            sim = start | (arrival <= elapsed)
            overlap, ratio, apart = compare(sim & (burnable | start), obs & (burnable | start), start, scenario.cell_m)
            new = obs & ~start
            rows.append({
                "fire": name, "start": t0.isoformat(" ", "minutes"), "hours": round(elapsed / 3600, 2),
                "obs_ha": round(float(new.sum()) * scenario.cell_m**2 / 1e4, 1),
                "sim_ha": round(float((sim & ~start).sum()) * scenario.cell_m**2 / 1e4, 1),
                "sorensen": round(overlap, 3), "ratio": round(ratio, 3), "front_m": round(apart, 0),
                "unburnable": round(float((new & ~burnable).sum() / max(1, new.sum())), 3),
                "wind_ms": round(weather.at(hours, t0)[3], 1), "dead_1h": round(run.moisture[0], 3),
            })  # fmt: skip
    return True


def bucket(hours):
    """The horizon an observation counts for: the nearest of HORIZONS_H on a log scale."""
    return min(HORIZONS_H, key=lambda h: abs(math.log(hours / h)))


def test(by_fire, held_out, label):
    rows = []
    for name in sorted(held_out):
        before = len(rows)
        if test_fire(name, by_fire[name], rows):
            print(f"{name}: {len(rows) - before} comparisons")
    write(f"test_{label}.csv", rows)
    # Median over fires of each fire's median, so a fire with many observations counts once.
    print(f"\n{'horizon':>8} {'fires':>6} {'rows':>5} {'overlap':>8} {'area sim/obs':>13} {'fronts apart m':>15}")
    for h in HORIZONS_H:
        rs = [r for r in rows if bucket(r["hours"]) == h and r["obs_ha"] > 0]
        names = sorted({r["fire"] for r in rs})
        if rs:
            mid = {
                k: median(median(r[k] for r in rs if r["fire"] == n and not math.isnan(r[k])) for n in names)
                for k in ("sorensen", "ratio", "front_m")
            }
            print(f"{h:>6} h {len(names):>6} {len(rs):>5} {mid['sorensen']:>8.2f} {mid['ratio']:>13.2f} {mid['front_m']:>15.0f}")


def spread_rows(by_fire, held_out, min_qc):
    """One row per observed spread rate of the fit fires that lies mostly in one class."""
    rows = []
    for name in sorted(set(by_fire) - held_out):
        polygons = by_fire[name]
        runs = [d for d in polygons if d["type"] == "p" and d["ros_p"] > 0 and d["start"] and d["end"] and d["qc"] >= min_qc]
        if not runs:
            continue
        loaded = terrain(name, polygons)
        if not loaded:
            continue
        scenario, hours = loaded
        down, east = np.gradient(scenario.elevation, scenario.cell_m)  # rise per metre to the south, east
        for d in runs:
            cells = inside(scenario, d)
            if not cells.any():
                continue
            shares = np.bincount(scenario.landcover[cells], minlength=12) / cells.sum()
            cls = int(shares.argmax())
            if cls not in CLASSES or shares[cls] < PURE:
                continue
            between = [r for r in hours if d["start"] - timedelta(hours=1) < r[0] <= d["end"]] or [weather.at(hours, d["start"])]
            temp, rh, wind = (float(np.mean([r[k] for r in between])) for k in (1, 2, 3))
            a = math.radians(d["spdir_p"])  # direction of spread, degrees clockwise from north
            slope = float((east[cells] * math.sin(a) - down[cells] * math.cos(a)).mean())
            rows.append({
                "fire": name, "id": d["id"], "class": cls, "share": round(float(shares[cls]), 2), "qc": d["qc"],
                "hours": d["duration_p"], "obs_m_min": round(d["ros_p"] / 60, 2), "wind_ms": round(wind, 1),
                "slope": round(slope, 3), "temp_c": round(temp, 1), "rh": round(rh), "moisture": weather.moisture(temp, rh),
            })  # fmt: skip
    return rows


def calibrate(by_fire, held_out, min_qc):
    rows = spread_rows(by_fire, held_out, min_qc)
    models = _core.fuel_models()
    for r in rows:
        r["model"] = {m: _core.head_ros(m, r["moisture"], r["wind_ms"], r["slope"]) * 60 for m in models}
        r["now_m_min"] = round(r["model"].get(geo.CROSSWALK[r["class"]], 0.0), 2)
    write("calibrate.csv", [{k: v for k, v in r.items() if k not in ("model", "moisture")} | {"dead_1h": round(r["moisture"][0], 3)} for r in rows])
    for cls, label in CLASSES.items():
        rs = [r for r in rows if r["class"] == cls]
        if not rs:
            continue
        obs = np.array([r["obs_m_min"] for r in rs])
        print(f"\n{cls} {label}: {len(rs)} spread rates from {len({r['fire'] for r in rs})} fires, "
              f"observed median {np.median(obs):.1f} m/min (quartiles {np.percentile(obs, 25):.1f} to {np.percentile(obs, 75):.1f})")  # fmt: skip
        print(f"   {'model':6} {'median m/min':>13} {'model/observed':>15} {'within x2':>10} {'RMSE m/min':>11}")
        scored = []
        for m in models:
            sim = np.array([r["model"][m] for r in rs])
            ratio = np.maximum(sim, 1e-3) / obs
            scored.append((abs(math.log(np.median(ratio))), m, np.median(sim), np.median(ratio),
                           np.mean((ratio > 0.5) & (ratio < 2)), math.sqrt(np.mean((sim - obs) ** 2))))  # fmt: skip
        now = geo.CROSSWALK[cls]
        for _, m, mid, ratio, close, rmse in sorted(scored)[:6] + [s for s in sorted(scored)[6:] if s[1] == now]:
            print(f"   {m:6} {mid:>13.1f} {ratio:>15.2f} {close:>9.0%} {rmse:>11.1f}{'   <- table now' if m == now else ''}")


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(OUT / name, "w", newline="") as f:
            out = csv.DictWriter(f, rows[0].keys())
            out.writeheader()
            out.writerows(rows)
    print(f"{OUT / name}: {len(rows)} rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("calibrate", "test"))
    parser.add_argument("--qc", type=int, default=3, help="calibrate: lowest quality flag used (1 worst, 5 best)")
    parser.add_argument("--set", nargs="*", default=[], metavar="CLASS=MODEL", help="try another fuel model for a class")
    parser.add_argument("--label", default="table", help="test: name of the result file")
    args = parser.parse_args()
    for pair in args.set:
        cls, model = pair.split("=")
        if model not in _core.fuel_models():
            parser.error(f"no fuel model '{model}'")
        geo.CROSSWALK[int(cls)] = model
    by_fire, held_out = fires(progressions())
    if args.command == "calibrate":
        calibrate(by_fire, held_out, args.qc)
    else:
        test(by_fire, held_out & set(by_fire), args.label)


if __name__ == "__main__":
    main()
