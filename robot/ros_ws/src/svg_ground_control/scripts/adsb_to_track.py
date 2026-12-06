#!/usr/bin/env python3
"""Turn a slice of a real ADS-B trace into a replay track for the adsb_replay
scenario (tracks/<name>.json).

Input: a ``trace_full_<hex>.json`` file in the readsb / tar1090 format, as
published per aircraft and day by e.g. the ADS-B Exchange sample archive
(https://samples.adsbexchange.com/traces/YYYY/MM/DD/<last two hex digits>/)
or adsb.lol. Each row is

    [seconds after "timestamp", lat, lon, baro altitude ft | "ground",
     ground speed kt, track deg, flags, baro rate, details, source,
     geometric altitude ft, ...]

Output: the chosen time window, smoothed and resampled on a uniform grid, in
REAL units -- metres east/north of the window's centre and metres above the
ground. The replay scale (1:50, 5x time, ...) is applied when the scenario
loads it, never here, so every number in the file is the aircraft's own.

Height above ground = geometric altitude (height above the WGS-84 ellipsoid)
minus the airport's ellipsoidal height, i.e. its published elevation (MSL)
plus the geoid height there (NOAA GEOID18:
https://geodesy.noaa.gov/api/geoid/ght?lat=..&lon=..). The ground is taken
as flat at the airport's elevation, which is what the simulation has.

    adsb_to_track.py --trace trace_full_a623fb.json --start 1717285650 \\
        --duration 600 --name kcpm_r22_pattern \\
        --title "Robinson R22 traffic pattern, Compton/Woodley (KCPM)" \\
        --airport KCPM --airports-csv airports.csv --runways-csv runways.csv \\
        --geoid-m -35.877 --out ../tracks/kcpm_r22_pattern.json
"""

import argparse
import csv
import datetime
import gzip
import json
import math
import os

import numpy as np

FT = 0.3048
KT = 0.514444


def load_trace(path: str) -> dict:
    raw = open(path, 'rb').read()
    try:
        raw = gzip.decompress(raw)
    except OSError:
        pass
    return json.loads(raw)


def hermite(t, values, rates, grid):
    """Cubic Hermite interpolation of values(t) with known rates d/dt.

    ADS-B reports a velocity with every position, so the curve between two
    positions several seconds apart follows the reported headings instead of
    cutting the corner along the chord.
    """
    t = np.asarray(t, dtype=float)
    k = np.clip(np.searchsorted(t, grid, side='right') - 1, 0, len(t) - 2)
    h = t[k + 1] - t[k]
    u = np.clip((grid - t[k]) / h, 0.0, 1.0)
    return ((2 * u ** 3 - 3 * u ** 2 + 1) * values[k]
            + (u ** 3 - 2 * u ** 2 + u) * h * rates[k]
            + (-2 * u ** 3 + 3 * u ** 2) * values[k + 1]
            + (u ** 3 - u ** 2) * h * rates[k + 1])


def smooth(values, dt, sigma):
    """Gaussian low-pass of a uniformly sampled series (edges renormalised)."""
    half = int(math.ceil(4.0 * sigma / dt))
    kernel = np.exp(-0.5 * (np.arange(-half, half + 1) * dt / sigma) ** 2)
    weight = np.convolve(np.ones(len(values)), kernel, mode='same')
    return np.convolve(values, kernel, mode='same') / weight


def airport_row(csv_path: str, ident: str) -> dict:
    for row in csv.DictReader(open(csv_path, encoding='utf-8')):
        if ident in (row['ident'], row['gps_code'], row['local_code']):
            return row
    raise SystemExit(f'airport {ident} not found in {csv_path}')


def runway_rows(csv_path: str, ident: str) -> list:
    return [row for row in csv.DictReader(open(csv_path, encoding='utf-8'))
            if row['airport_ident'] == ident and row['closed'] != '1'
            and row['le_latitude_deg'] and row['he_latitude_deg']]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--trace', required=True)
    ap.add_argument('--start', type=float, required=True, help='unix time (s)')
    ap.add_argument('--duration', type=float, required=True, help='s')
    ap.add_argument('--name', required=True)
    ap.add_argument('--title', default='')
    ap.add_argument('--source', default='ADS-B Exchange historical sample archive')
    ap.add_argument('--source-url', default='')
    ap.add_argument('--airport', default='', help='ident for the ground elevation')
    ap.add_argument('--airports-csv', default='', help='OurAirports airports.csv')
    ap.add_argument('--runways-csv', default='', help='OurAirports runways.csv')
    ap.add_argument('--elevation-ft', type=float, default=None,
                    help='ground elevation MSL (instead of --airport)')
    ap.add_argument('--geoid-m', type=float, required=True,
                    help='geoid height at the site (m, negative in the US)')
    ap.add_argument('--dt', type=float, default=1.0, help='output grid (s)')
    ap.add_argument('--sigma-xy', type=float, default=2.0, help='smoothing (s)')
    ap.add_argument('--sigma-z', type=float, default=5.0, help='smoothing (s)')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    trace = load_trace(args.trace)
    base = float(trace['timestamp'])
    rows = []
    for p in trace['trace']:
        t = base + float(p[0])
        if not args.start - 20.0 <= t <= args.start + args.duration + 20.0:
            continue
        geom = p[10] if len(p) > 10 else None
        if geom is None or p[1] is None or p[2] is None:
            continue
        rows.append((t - args.start, float(p[1]), float(p[2]), float(geom),
                     float(p[4]) if p[4] is not None else np.nan,
                     float(p[5]) if p[5] is not None else np.nan))
    if len(rows) < 30:
        raise SystemExit(f'only {len(rows)} usable positions in the window')
    a = np.array(rows)
    gaps = np.diff(a[:, 0])

    airport = None
    elevation_ft = args.elevation_ft
    if args.airport:
        airport = airport_row(args.airports_csv, args.airport)
        if elevation_ft is None:
            elevation_ft = float(airport['elevation_ft'])
    if elevation_ft is None:
        raise SystemExit('give --airport (with --airports-csv) or --elevation-ft')
    ground_hae_m = elevation_ft * FT + args.geoid_m

    inside = (a[:, 0] >= 0.0) & (a[:, 0] <= args.duration)
    ref_lat = round(0.5 * (a[inside, 1].min() + a[inside, 1].max()), 5)
    ref_lon = round(0.5 * (a[inside, 2].min() + a[inside, 2].max()), 5)
    m_per_deg_lat = 111132.92 - 559.82 * math.cos(2 * math.radians(ref_lat))
    m_per_deg_lon = 111412.84 * math.cos(math.radians(ref_lat)) \
        - 93.5 * math.cos(3 * math.radians(ref_lat))

    def enu(lat, lon):
        return ((np.asarray(lon) - ref_lon) * m_per_deg_lon,
                (np.asarray(lat) - ref_lat) * m_per_deg_lat)

    east, north = enu(a[:, 1], a[:, 2])
    agl = a[:, 3] * FT - ground_hae_m
    # Reported velocity (ground speed along the track angle, clockwise from
    # north); a row without one counts as standing still.
    known = np.isfinite(a[:, 4]) & np.isfinite(a[:, 5])
    v = np.where(known, a[:, 4], 0.0) * KT
    course = np.radians(np.where(known, a[:, 5], 0.0))
    fine_dt = 0.25
    fine = np.arange(a[0, 0], a[-1, 0] + 1e-9, fine_dt)
    e_fine = smooth(hermite(a[:, 0], east, v * np.sin(course), fine), fine_dt, args.sigma_xy)
    n_fine = smooth(hermite(a[:, 0], north, v * np.cos(course), fine), fine_dt, args.sigma_xy)
    z_fine = smooth(np.interp(fine, a[:, 0], agl), fine_dt, args.sigma_z)
    grid = np.arange(0.0, args.duration + 1e-9, args.dt)
    e = np.interp(grid, fine, e_fine)
    n = np.interp(grid, fine, n_fine)
    z = np.maximum(np.interp(grid, fine, z_fine), 0.0)
    speed = np.hypot(np.gradient(e, args.dt), np.gradient(n, args.dt))
    reported = a[np.isfinite(a[:, 4])]
    gs = np.interp(grid, reported[:, 0], reported[:, 4])

    runways = []
    if args.airport and args.runways_csv:
        for row in runway_rows(args.runways_csv, airport['ident']):
            le = enu(float(row['le_latitude_deg']), float(row['le_longitude_deg']))
            he = enu(float(row['he_latitude_deg']), float(row['he_longitude_deg']))
            runways.append({
                'name': f"{row['le_ident']}/{row['he_ident']}",
                'ends_m': [[round(float(le[0]), 1), round(float(le[1]), 1)],
                           [round(float(he[0]), 1), round(float(he[1]), 1)]],
                'width_m': round(float(row['width_ft'] or 60.0) * FT, 1),
                'surface': row['surface']})

    start = datetime.datetime.fromtimestamp(args.start, datetime.timezone.utc)
    track = {
        'name': args.name,
        'title': args.title or args.name,
        'source': {
            'provider': args.source,
            'url': args.source_url,
            'icao_hex': trace.get('icao'),
            'registration': trace.get('r'),
            'aircraft_type': trace.get('t'),
            'description': trace.get('desc'),
            'start_utc': start.strftime('%Y-%m-%dT%H:%M:%SZ'),
            'duration_s': args.duration,
            'positions_used': int(inside.sum()),
            'median_update_s': round(float(np.median(gaps)), 2),
            'longest_gap_s': round(float(gaps.max()), 1),
        },
        'reference': {
            'lat': ref_lat, 'lon': ref_lon,
            'airport': airport['ident'] if airport else None,
            'airport_name': airport['name'] if airport else None,
            'ground_elevation_ft_msl': elevation_ft,
            'geoid_height_m': args.geoid_m,
            'note': 'east/north are metres from (lat, lon); agl is geometric '
                    'altitude minus the flat ground at the airport elevation',
        },
        'stats': {
            'median_speed_kt': round(float(np.median(speed)) / KT, 1),
            'max_speed_kt': round(float(speed.max()) / KT, 1),
            'min_speed_kt': round(float(speed.min()) / KT, 1),
            'min_agl_ft': round(float(z.min()) / FT),
            'median_agl_ft': round(float(np.median(z)) / FT),
            'max_agl_ft': round(float(z.max()) / FT),
            'extent_m': [round(float(e.max() - e.min())), round(float(n.max() - n.min()))],
            'path_length_m': round(float(np.sum(np.hypot(np.diff(e), np.diff(n))))),
        },
        'runways': runways,
        'dt_s': args.dt,
        't_s': [round(float(v), 3) for v in grid],
        'east_m': [round(float(v), 2) for v in e],
        'north_m': [round(float(v), 2) for v in n],
        'agl_m': [round(float(v), 2) for v in z],
        'reported_gs_kt': [round(float(v), 1) for v in gs],
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(track, f, separators=(',', ':'))
        f.write('\n')
    s = track['stats']
    print(f"{args.name}: {inside.sum()} positions -> {len(grid)} samples; "
          f"speed {s['min_speed_kt']}-{s['max_speed_kt']} kt (median {s['median_speed_kt']}), "
          f"AGL {s['min_agl_ft']}-{s['max_agl_ft']} ft (median {s['median_agl_ft']}), "
          f"extent {s['extent_m'][0]} x {s['extent_m'][1]} m, "
          f"longest gap {track['source']['longest_gap_s']} s, {len(runways)} runway(s)")


if __name__ == '__main__':
    main()
