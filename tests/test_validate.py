"""Pieces of the fire-model validation: weather conversion and the two fire bindings. No network."""

from datetime import datetime

import numpy as np
import pytest

from roshan import _core, weather
from roshan.scenario import Scenario


def test_wind_direction_becomes_the_vector_it_blows_towards():
    # Meteorological direction is where the wind comes from; y grows to the south.
    assert weather.wind_to(0) == pytest.approx((0, 1)), "a north wind blows south"
    assert weather.wind_to(270) == pytest.approx((1, 0)), "a west wind blows east"
    assert weather.wind_to(135) == pytest.approx((-(0.5**0.5), -(0.5**0.5))), "south-east wind blows north-west"


def test_wind_schedule_starts_at_zero_in_the_hour_of_the_start():
    rows = [(datetime(2022, 8, 6, h), 30.0, 20.0, 2.0 + h, 270.0) for h in range(10, 14)]
    schedule = weather.wind_schedule(rows, datetime(2022, 8, 6, 11, 30))
    assert [w[0] for w in schedule] == [0.0, 1800.0, 5400.0]
    assert [w[1] for w in schedule] == [13.0, 14.0, 15.0]
    assert all(w[2:] == pytest.approx((1, 0)) for w in schedule)
    assert weather.at(rows, datetime(2022, 8, 6, 12, 59))[0].hour == 12


def test_dead_moisture_follows_the_equilibrium_curve():
    hot_dry, mild, humid = (weather.dead_moisture(t, h)[0] for t, h in ((35, 15), (25, 40), (15, 80)))
    assert 0.02 < hot_dry < 0.05 < mild < 0.10 < humid < 0.20
    # Simard's middle branch at 80 F and 20 %: 2.22749 + 0.160107 * 20 - 0.01478 * 80 = 4.247 %.
    assert weather.dead_moisture((80 - 32) * 5 / 9, 20)[0] == pytest.approx(0.04247, abs=1e-5)
    d1, d10, d100 = weather.dead_moisture(30, 30)
    assert (d10, d100) == pytest.approx((d1 + 0.01, d1 + 0.02))
    assert len(weather.moisture(30, 30)) == 5


def test_head_ros_is_the_simulators_rate():
    heath = (0.20, 0.21, 0.22, 0.75, 0.75)
    # docs/systems.md, "Calibration", heath table: SH8 at 4 m/s spreads at 4.43 m/min.
    assert _core.head_ros("SH8", heath, 4.0) * 60 == pytest.approx(4.43, rel=0.02)
    flat = _core.head_ros("SH8", heath, 4.0)
    assert _core.head_ros("SH8", heath, 8.0) > flat
    assert _core.head_ros("SH8", heath, 4.0, slope=0.3) > flat > _core.head_ros("SH8", heath, 4.0, slope=-0.3)
    with pytest.raises(ValueError, match="fuel"):
        _core.head_ros("XX9", heath, 4.0)


def test_burn_returns_arrival_times():
    names = _core.fuel_models()
    fuel = np.full((21, 60), names.index("GR2") + 1, np.uint8)
    fuel[:, 50] = 0  # a road the fire does not cross
    s = Scenario(fuel=fuel, cell_m=10.0, ignitions=[(5, 10)])  # default wind: 5 m/s to the east
    t = _core.burn(s.to_dict(), 900.0)
    assert t.shape == (21, 60) and t.dtype == np.float32
    assert t[10, 5] == 0.0
    row = t[10, 5:50]
    reached = row[~np.isnan(row)]
    assert len(reached) > 5 and (np.diff(reached) > 0).all(), "arrival grows downwind"
    assert np.nanmax(t) <= 900.0 and np.isnan(t[:, 50:]).all()
    assert np.nansum(~np.isnan(t[10, :5])) < len(reached), "slower against the wind"
    assert np.array_equal(t, _core.burn(s.to_dict(), 900.0), equal_nan=True)


def _square(x0, y0, x1, y1):
    return [(x0, y0), (x0, y1), (x1, y1), (x1, y0), (x0, y0)]


def test_polygons_become_cells_and_holes_stay_out():
    from datetime import timedelta

    from roshan import validate

    # 40 x 30 cells of 10 m; the origin is the north-west corner, y falls with the row.
    s = Scenario(fuel=np.ones((30, 40), np.uint8), cell_m=10.0, meta={"origin": [1000.0, 5300.0]})
    outer, hole = _square(1100, 5050, 1300, 5250), _square(1150, 5100, 1250, 5200)
    cells = validate.inside(s, {"rings": [outer, hole]})
    assert cells.sum() == 20 * 20 - 10 * 10 and cells[6, 11] and not cells[12, 20]
    assert not validate.inside(s, {"rings": []}).any()

    t = datetime(2022, 8, 6, 12)
    polygons = [
        {"type": "z", "start": t, "end": None, "rings": [_square(1100, 5200, 1120, 5220)]},
        {"type": "p", "start": t, "end": t + timedelta(hours=1), "rings": [_square(1100, 5150, 1200, 5250)]},
        {"type": "p", "start": t, "end": t + timedelta(hours=3), "rings": [outer]},
        {"type": "p", "start": None, "end": None, "rings": [_square(1000, 5000, 1400, 5300)]},  # no time: ignored
    ]
    when = validate.observed(s, polygons)
    burned = [int((when <= np.datetime64(t + timedelta(hours=h), "s")).sum()) for h in (0, 1, 2, 3)]
    assert burned == [4, 100, 100, 400], "each cell holds the first time it was seen burned"
    assert np.isnat(when).sum() == 30 * 40 - 400


def test_fronts_are_compared_on_what_burned_since_the_start():
    from roshan import validate

    start = np.zeros((40, 60), bool)
    start[15:25, 5:10] = True
    obs = start.copy()
    obs[15:25, 10:30] = True
    same = validate.compare(obs, obs, start, 10.0)
    assert same == (1.0, 1.0, 0.0)
    short = start.copy()
    short[15:25, 10:20] = True  # half as far
    overlap, ratio, apart = validate.compare(short, obs, start, 10.0)
    assert overlap == pytest.approx(2 * 100 / 300) and ratio == pytest.approx(0.5)
    assert 10 < apart < 100, "the heads are 100 m apart, the flanks coincide: a mean over the outline"
    nothing = validate.compare(start, obs, start, 10.0)
    assert nothing[0] == 0.0 and nothing[1] == 0.0 and nothing[2] > apart
    assert validate.bucket(0.7) == 1 and validate.bucket(2.0) == 3 and validate.bucket(8.0) == 6 and validate.bucket(14) == 12
    assert validate.layer(2018) is None and validate.layer(2021) == 2018 and validate.layer(2022) == 2021
