"""Observed weather for a real fire: hourly reanalysis to a wind schedule and dead fuel moisture.

Source: ERA5 through the Open-Meteo archive API (no account). Answers are kept in
`data/weather/`, so a second run needs no network. Times are local to `tz`.
"""

import json
import math
import time
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

URL = "https://archive-api.open-meteo.com/v1/archive"
CACHE = Path("data/weather")
FIELDS = ("temperature_2m", "relative_humidity_2m", "wind_speed_10m", "wind_direction_10m")
# Assumed: live fuel moisture of a Mediterranean summer (herbs cured to 60 %, woody 90 %),
# the values the calibration tables use. Not observed.
LIVE = (0.60, 0.90)


def hourly(lat, lon, start, end, tz="Europe/Lisbon"):
    """Rows (time, temp_c, rh_percent, wind_ms, wind_from_deg) for every hour of the days
    `start` to `end` (dates as 'YYYY-MM-DD'), wind at 10 m."""
    path = CACHE / f"{lat:.3f}_{lon:.3f}_{start}_{end}.json"
    if path.exists():
        data = json.loads(path.read_text())
    else:
        query = urllib.parse.urlencode(
            {
                "latitude": f"{lat:.3f}", "longitude": f"{lon:.3f}", "start_date": start, "end_date": end,
                "hourly": ",".join(FIELDS), "wind_speed_unit": "ms", "timezone": tz,
            }
        )
        for attempt in range(4):  # the archive drops a connection now and then
            try:
                with urllib.request.urlopen(f"{URL}?{query}", timeout=60) as response:
                    data = json.loads(response.read())["hourly"]
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(5 * (attempt + 1))
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
    times = [datetime.fromisoformat(t) for t in data["time"]]
    return list(zip(times, *(data[f] for f in FIELDS)))


def at(rows, when):
    """The row of the hour that contains `when`."""
    return max((r for r in rows if r[0] <= when), key=lambda r: r[0], default=rows[0])


def wind_to(from_deg):
    """Unit vector the wind blows towards (x east, y south) from the meteorological direction
    (degrees clockwise from north that it blows from)."""
    a = math.radians(from_deg)
    return (-math.sin(a), math.cos(a))


def wind_schedule(rows, start):
    """A scenario's wind list, (seconds after `start`, speed m/s, to_x, to_y), from the hour
    that contains `start` on."""
    first = at(rows, start)[0]
    return [
        (max(0.0, (t - start).total_seconds()), speed, *wind_to(from_deg))
        for t, _, _, speed, from_deg in rows
        if t >= first
    ]


def dead_moisture(temp_c, rh):
    """1-h, 10-h and 100-h dead fuel moisture as fractions: the equilibrium moisture content of
    Simard (1968), as used in the US fire danger rating system, with the 10-h and 100-h classes
    one and two points wetter (as the calibration tables do)."""
    # ponytail: equilibrium with the air of that hour; no time lag, no sun on the fuel and no
    # rain. Upgrade: the Nelson model, or a time-lag filter over the hourly rows.
    t, h = temp_c * 9 / 5 + 32, rh
    if h < 10:
        emc = 0.03229 + 0.281073 * h - 0.000578 * h * t
    elif h < 50:
        emc = 2.22749 + 0.160107 * h - 0.01478 * t
    else:
        emc = 21.0606 + 0.005565 * h * h - 0.00035 * h * t - 0.483199 * h
    d1 = emc / 100
    return (d1, d1 + 0.01, d1 + 0.02)


def moisture(temp_c, rh):
    """The five moistures of a scenario for one hour's air."""
    return (*dead_moisture(temp_c, rh), *LIVE)
