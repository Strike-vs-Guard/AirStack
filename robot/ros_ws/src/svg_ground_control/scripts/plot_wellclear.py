#!/usr/bin/env python3
"""Draw ADS-B replay runs: the helicopter's real track, the drones shot across
it, and whether they stayed WELL CLEAR -- in the helicopter's own units.

One bag -> one figure:

    python3 src/svg_ground_control/scripts/plot_wellclear.py bags/adsb_kcpm_20261203_230500

Several bags -> the aggregate, one row per replayed track (all runs of that
track overlaid); with --each also one figure per bag:

    python3 src/svg_ground_control/scripts/plot_wellclear.py --each bags/adsb_*

Everything is drawn at REAL scale: the simulation flew the track shrunk
(1:50 in space, 5x in time by default) and the bag's commander status carries
those two numbers, so feet are feet and knots are knots here.

  map            the ground track over the aerial photograph of the airport,
                 the drones' paths, each shot's closest approach with the
                 helicopter's 1000 ft circle at that moment
  separation     horizontal against vertical distance to the helicopter, with
                 the forbidden box (closer than the well-clear radius AND
                 closer than the well-clear height) -- a drone is well clear
                 as long as its curve stays out of that box
  height         above ground over time, with the drones' ceiling (400 ft)
  speed          the helicopter's and the drones' (one fifth of its median)

Run it inside the robot container (rosbag2_py, matplotlib). Figures land next
to the bags: <bag>/wellclear_trajectory.png, <parent>/wellclear_aggregate_<N>runs.png
(-o / --out-dir to change). Tracks are cached in <bag>/wellclear_tracks.npz.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

FT = 0.3048
KT = 0.514444

INTRUDER = '#eb6834'
AVOIDERS = ('#2a78d6', '#1baf7a', '#6250d6', '#e87ba4')
SURFACE = '#fcfcfb'
INK = '#0b0b0b'
INK_2 = '#52514e'
INK_3 = '#8a8984'
GRID = '#e9e8e4'
LIMIT = '#d03b3b'


# --------------------------------------------------------------------- bags

def read_bag(path: str) -> dict:
    """One run from its bag, in SIMULATED units (see `real`)."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id='mcap'),
                rosbag2_py.ConverterOptions('', ''))
    topics = ['/svg/viz/markers', '/svg/commander_status', '/svg/cbf_active']
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    missing = set(topics) - set(types)
    if missing:
        raise RuntimeError(f'{path}: no {", ".join(sorted(missing))} in the bag')
    reader.set_filter(rosbag2_py.StorageFilter(topics=topics))
    classes = {name: get_message(types[name]) for name in topics}
    marker_t, marker_xyz, status, cbf = [], [], [], []
    while reader.has_next():
        topic, data, stamp = reader.read_next()
        t = stamp * 1e-9
        msg = deserialize_message(data, classes[topic])
        if topic == '/svg/viz/markers':
            row = {m.id // 10: (m.pose.position.x, m.pose.position.y, m.pose.position.z)
                   for m in msg.markers if m.ns == 'body'}
            if row:
                marker_t.append(t)
                marker_xyz.append(row)
        elif topic == '/svg/commander_status':
            try:
                status.append((t, json.loads(msg.data)))
            except ValueError:
                pass
        else:
            cbf.append((t, {n for n in msg.data.split(',') if n}))
    if not status or not marker_t:
        raise RuntimeError(f'{path}: no commander status / drone markers recorded')
    first = status[0][1]
    if first.get('scenario') != 'adsb_replay':
        raise RuntimeError(f'{path}: scenario is {first.get("scenario")!r}, not adsb_replay')
    names = [d['name'] for d in first['drones']]
    info, shots = {}, {}
    for _, snap in status:
        info = snap.get('scenario_info') or info
        for i, history in enumerate(info.get('shots', [])):
            for shot in history:
                shots[(i, shot['t_cross'])] = dict(shot, avoider=i)
    clear = first['cbf'].get('wellclear') or {}
    if not clear:
        raise RuntimeError(f'{path}: the run had no well-clear filter (cbf_intruder_radius_m)')

    # The replay itself: mission running, track not finished, not flying home.
    st_t = np.array([t for t, _ in status])
    replay = np.array([bool(s['mission_active'])
                       and not s.get('scenario_info', {}).get('homing', False)
                       and not s.get('scenario_info', {}).get('finished', False)
                       for _, s in status])
    st_time = np.array([s.get('scenario_info', {}).get('replay_time_s', 0.0)
                        for _, s in status])
    t_all = np.array(marker_t)
    on = np.interp(t_all, st_t, replay.astype(float)) > 0.5
    complete = np.array([all(i in row for i in range(len(names))) for row in marker_xyz])
    keep = on & complete
    if not keep.any():
        raise RuntimeError(f'{path}: the replay never ran (no ~/start in the bag)')
    t = t_all[keep]
    xyz = np.array([[row[i] for i in range(len(names))]
                    for row, k in zip(marker_xyz, keep) if k])
    # Replay clock of every sample (the commander's, so shots line up).
    replay_t = np.interp(t, st_t[replay], st_time[replay])
    cbf_t = np.array([c[0] for c in cbf]) if cbf else np.zeros(0)
    cbf_on = np.zeros((len(t), len(names)), dtype=bool)
    if len(cbf_t):
        idx = np.clip(np.searchsorted(cbf_t, t), 0, len(cbf_t) - 1)
        for k, j in enumerate(idx):
            for n in cbf[j][1]:
                if n in names:
                    cbf_on[k, names.index(n)] = True
    fence = first.get('fence', {})
    meta = {
        'path': os.path.abspath(path),
        'label': os.path.basename(os.path.normpath(path)),
        'names': names, 'intruder': int(info.get('intruder_index', len(names) - 1)),
        'seed': first.get('scenario_seed'), 't0': float(t[0]),
        'track': info.get('track'), 'title': info.get('track_title'),
        'source': info.get('track_source', {}), 'reference': info.get('track_reference', {}),
        'scale': float(info.get('scale', 1.0)), 'time_scale': float(info.get('time_scale', 1.0)),
        'origin': info.get('origin', [0.0, 0.0, 0.0]),
        'radius': float(clear['radius_m']), 'half_height': float(clear['half_height_m']),
        'smooth_radius': float(clear.get('smooth_radius_m', clear['radius_m'])),
        'prediction': clear.get('prediction', '?'),
        'lookahead_s': float(clear.get('lookahead_s', 0.0)),
        'ceiling': fence.get('ceiling_m') or 0.0,
        'floor': (fence.get('min') or [0, 0, 0])[2],
        'avoider_speed': float(info.get('avoider_speed_mps', 0.0)),
        'intruder_median_speed': float(info.get('intruder_median_speed_mps', 0.0)),
        'speed_ratio': float(info.get('speed_ratio', 0.0)),
        'shots': [shots[k] for k in sorted(shots)],
    }
    return dict(meta, t=replay_t, wall=t - t[0], xyz=xyz, cbf=cbf_on)


META_KEYS = ('path', 'label', 'names', 'intruder', 'seed', 't0', 'track', 'title', 'source',
             'reference', 'scale', 'time_scale', 'origin', 'radius', 'half_height',
             'smooth_radius',
             'prediction', 'lookahead_s', 'ceiling', 'floor', 'avoider_speed',
             'intruder_median_speed', 'speed_ratio', 'shots')


def load_run(path: str, refresh: bool = False) -> dict:
    cache = os.path.join(path, 'wellclear_tracks.npz')
    if os.path.exists(cache) and not refresh:
        z = np.load(cache, allow_pickle=False)
        meta = json.loads(str(z['meta']))
        if all(k in meta for k in META_KEYS):
            run = {k: z[k] for k in ('t', 'wall', 'xyz', 'cbf')}
            run.update(meta)
            return run
    run = read_bag(path)
    try:
        np.savez_compressed(cache, t=run['t'], wall=run['wall'], xyz=run['xyz'],
                            cbf=run['cbf'], meta=json.dumps({k: run[k] for k in META_KEYS}))
    except OSError as exc:
        print(f'  (not cached: {exc})', file=sys.stderr)
    return run


# ----------------------------------------------------------------- analysis

def avoider_indices(run: dict) -> list:
    return [i for i in range(len(run['names'])) if i != run['intruder']]


def real(run: dict) -> dict:
    """The run in real units: feet east/north of the track's reference point
    and above ground, seconds of the helicopter's own clock, knots."""
    scale, time_scale = run['scale'], run['time_scale']
    origin = np.asarray(run['origin'], dtype=float)
    feet = (run['xyz'] - origin) * scale / FT
    t = run['t'] * time_scale
    step = np.gradient(run['wall'])                 # simulated seconds per sample
    velocity = np.gradient(run['xyz'], axis=0) / np.maximum(step, 1e-6)[:, None, None]
    speed = np.linalg.norm(velocity[:, :, :2], axis=2) * scale / time_scale / KT
    # 1 s (simulated) moving average: the markers are 20 Hz position samples.
    width = max(1, int(round(1.0 / max(float(np.median(step)), 1e-3))))
    kernel = np.ones(width) / width
    speed = np.stack([np.convolve(speed[:, i], kernel, mode='same')
                      for i in range(speed.shape[1])], axis=1)
    intr = feet[:, run['intruder']]
    out = {'t': t, 'feet': feet, 'speed_kt': speed,
           'radius_ft': run['radius'] * scale / FT,
           'half_height_ft': run['half_height'] * scale / FT,
           'ceiling_ft': run['ceiling'] * scale / FT, 'floor_ft': run['floor'] * scale / FT,
           'horizontal': {}, 'vertical': {}, 'margin': {}}
    for i in avoider_indices(run):
        off = feet[:, i] - intr
        out['horizontal'][i] = np.hypot(off[:, 0], off[:, 1])
        out['vertical'][i] = np.abs(off[:, 2])
        out['margin'][i] = np.maximum(out['horizontal'][i] / out['radius_ft'],
                                      out['vertical'][i] / out['half_height_ft'])
    return out


def lookahead_footprint(run: dict, k: int):
    """Outline (M, 2), in simulated metres, of the look-ahead keep-out on
    the ground at sample ``k``: the strip ahead of the helicopter that the
    drones are moved out of, as wide as the (smoothed) well-clear circle at
    the helicopter and tapering to a point ``lookahead_s`` ahead. Drawn
    along the path the helicopter went on to fly. None without look-ahead.
    """
    horizon = run['lookahead_s']
    if horizon <= 0.0:
        return None
    wall = run['wall']
    last = int(np.searchsorted(wall, wall[k] + horizon))
    path = run['xyz'][k:last + 1, run['intruder'], :2]
    if len(path) < 3:
        return None
    ahead = (wall[k:last + 1] - wall[k]) / horizon
    step = np.gradient(path, axis=0)
    norm = np.maximum(np.linalg.norm(step, axis=1, keepdims=True), 1e-9)
    normal = np.stack([-step[:, 1], step[:, 0]], axis=1) / norm
    half = run['smooth_radius'] * np.clip(1.0 - ahead, 0.0, 1.0)[:, None]
    return np.vstack([path + half * normal, (path - half * normal)[::-1]])


def encounters(run: dict, r: dict = None) -> list:
    """One entry per shot that was flown: its closest approach to the
    helicopter in well-clear terms.

    ``margin`` is the smallest value over the shot of max(horizontal / R,
    vertical / H): >= 1 means well clear throughout, and how the conflict was
    resolved is which of the two was the larger at that moment.
    """
    r = r or real(run)
    out = []
    time_scale = run['time_scale']
    for shot in run['shots']:
        if shot.get('t_left') is None:
            continue
        i = avoider_indices(run)[shot['avoider']]
        start = shot['t_left'] * time_scale
        end = (shot['t_done'] if shot.get('t_done') is not None
               else run['t'][-1]) * time_scale
        sel = np.flatnonzero((r['t'] >= start) & (r['t'] <= end))
        if len(sel) < 2:
            continue
        k = sel[int(np.argmin(r['margin'][i][sel]))]
        horizontal, vertical = float(r['horizontal'][i][k]), float(r['vertical'][i][k])
        out.append({
            'avoider': i, 'k': int(k), 't': float(r['t'][k]),
            'margin': float(r['margin'][i][k]), 'horizontal_ft': horizontal,
            'vertical_ft': vertical,
            'by': ('height' if vertical / r['half_height_ft'] >= horizontal / r['radius_ft']
                   else 'distance'),
            'corrected': bool(run['cbf'][sel, i].any()),
            'bearing_deg': float(shot['bearing_deg']), 'offset_s': float(shot['offset_s']),
            'outcome': shot.get('outcome'),
        })
    return out


def summary(run: dict, r: dict = None) -> dict:
    r = r or real(run)
    avoid = avoider_indices(run)
    step = np.gradient(r['t'])
    inside = sum(float(step[r['margin'][i] < 1.0].sum()) for i in avoid)
    enc = encounters(run, r)
    heights = np.concatenate([r['feet'][:, i, 2] for i in avoid])
    drone_speed = np.concatenate([r['speed_kt'][:, i] for i in avoid])
    heli_speed = r['speed_kt'][:, run['intruder']]
    cruise = run['avoider_speed'] * run['scale'] / run['time_scale'] / KT
    return {
        'cruise_kt': cruise,
        'track_median_kt': run['intruder_median_speed'] * run['scale'] / run['time_scale'] / KT,
        'shots': len(enc), 'corrected': sum(e['corrected'] for e in enc),
        'inside_s': inside, 'violations': sum(e['margin'] < 1.0 for e in enc),
        'closest_margin': min((float(r['margin'][i].min()) for i in avoid), default=np.inf),
        'by_height': sum(e['by'] == 'height' for e in enc if e['corrected']),
        'by_distance': sum(e['by'] == 'distance' for e in enc if e['corrected']),
        'max_height_ft': float(heights.max()), 'min_height_ft': float(heights.min()),
        'drone_speed_kt': float(np.percentile(drone_speed, 99)),
        'heli_median_kt': float(np.median(heli_speed)),
        'heli_max_kt': float(heli_speed.max()),
    }


# ------------------------------------------------------------------ drawing

def _style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 11,
        'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
        'axes.edgecolor': INK_3, 'axes.linewidth': 0.8, 'axes.labelcolor': INK_2,
        'xtick.color': INK_2, 'ytick.color': INK_2, 'text.color': INK,
        'axes.facecolor': SURFACE, 'figure.facecolor': SURFACE,
        'savefig.facecolor': SURFACE, 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
        'grid.linewidth': 0.8, 'legend.frameon': False,
    })
    return plt


def _colours(run: dict) -> dict:
    colours = {run['intruder']: INTRUDER}
    for slot, i in enumerate(avoider_indices(run)):
        colours[i] = AVOIDERS[slot % len(AVOIDERS)]
    return colours


def track_file(run: dict):
    """The track's JSON (for its aerial photograph and runways), or None."""
    tracks = os.path.join(os.path.dirname(HERE), 'tracks')
    try:
        from ament_index_python.packages import get_package_share_directory
        tracks_installed = os.path.join(
            get_package_share_directory('svg_ground_control'), 'tracks')
    except Exception:
        tracks_installed = tracks
    for folder in (tracks, tracks_installed):
        path = os.path.join(folder, f'{run["track"]}.json')
        if os.path.isfile(path):
            return path
    return None


_PHOTOS = {}


def photo(run: dict):
    """(image array, [west, east, south, north] in feet) or (None, None)."""
    key = run['track']
    if key not in _PHOTOS:
        _PHOTOS[key] = (None, None)
        path = track_file(run)
        if path:
            with open(path) as f:
                data = json.load(f)
            image = data.get('imagery')
            if image:
                import matplotlib.image as mpimg
                try:
                    picture = mpimg.imread(os.path.join(os.path.dirname(path), image['file']))
                    extent = [image[k] / FT for k in ('west_m', 'east_m', 'south_m', 'north_m')]
                    _PHOTOS[key] = (picture[::2, ::2], extent)
                except OSError:
                    pass
    return _PHOTOS[key]


def draw_map(ax, runs: list, light: bool = False, closest: bool = True):
    """Ground tracks of ``runs`` (one replayed track) over its photograph."""
    from matplotlib.patches import Circle
    run0 = runs[0]
    picture, extent = photo(run0)
    r0 = real(run0)
    if picture is not None:
        ax.imshow(picture, extent=extent, zorder=0)
        # a veil keeps the lines readable over a busy photograph
        ax.imshow(np.full((2, 2, 4), [1.0, 1.0, 1.0, 0.30]), extent=extent, zorder=1)
    intr = r0['feet'][:, run0['intruder']]
    ax.plot(intr[:, 0], intr[:, 1], color='white', lw=3.4, zorder=3,
            solid_capstyle='round')
    ax.plot(intr[:, 0], intr[:, 1], color=INTRUDER, lw=1.9, zorder=4,
            solid_capstyle='round')
    ax.plot(intr[0, 0], intr[0, 1], '>', color=INTRUDER, mec='white', mew=1.2, ms=9, zorder=6)
    for run in runs:
        r = real(run)
        colours = _colours(run)
        for i in avoider_indices(run):
            xy = r['feet'][:, i, :2]
            ax.plot(xy[:, 0], xy[:, 1], color='white', lw=2.6 if not light else 2.0,
                    alpha=0.9 if not light else 0.6, zorder=5)
            ax.plot(xy[:, 0], xy[:, 1], color=colours[i], lw=1.5 if not light else 1.0,
                    alpha=1.0 if not light else 0.85, zorder=6)
            ax.plot(xy[0, 0], xy[0, 1], 'o', color=colours[i], mec='white', mew=1.0,
                    ms=6 if not light else 4, zorder=7)
        if not closest:
            continue
        for e in encounters(run, r):
            if not e['corrected']:
                continue
            a = r['feet'][e['k'], e['avoider'], :2]
            b = r['feet'][e['k'], run['intruder'], :2]
            if not light:
                ax.add_patch(Circle(b, r['radius_ft'], fc='none', ec=INTRUDER, lw=1.0,
                                    ls=(0, (4, 3)), zorder=5))
                ax.plot([a[0], b[0]], [a[1], b[1]], color=INK, lw=0.9, zorder=7)
                ax.plot(*b, 's', color=INTRUDER, mec='white', mew=0.9, ms=5, zorder=8)
            ax.plot(*a, 'o', color=colours[e['avoider']], mec=INK, mew=0.9,
                    ms=5 if not light else 3.5, zorder=8)
    if extent is not None:
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
    ax.set_aspect('equal')
    ax.grid(False)
    ax.set_xlabel('east (ft)')
    ax.set_ylabel('north (ft)')
    ax.ticklabel_format(style='plain')


def draw_separation(ax, runs: list, light: bool = False):
    """Horizontal against vertical distance to the helicopter."""
    from matplotlib.patches import Rectangle
    r0 = real(runs[0])
    radius, height = r0['radius_ft'], r0['half_height_ft']
    ax.add_patch(Rectangle((0, 0), radius, height, fc=LIMIT, ec='none', alpha=0.14, zorder=1))
    ax.plot([radius, radius, 0], [0, height, height], color=LIMIT, lw=1.4, zorder=2)
    ax.text(0.5 * radius, 0.5 * height, 'not\nwell\nclear', color=LIMIT, fontsize=9,
            ha='center', va='center', fontweight='bold', linespacing=1.1)
    top = 2.4 * height
    for run in runs:
        r = real(run)
        colours = _colours(run)
        for i in avoider_indices(run):
            ax.plot(r['horizontal'][i], r['vertical'][i], color=colours[i],
                    lw=1.3 if not light else 0.8, alpha=1.0 if not light else 0.7, zorder=3)
        for e in encounters(run, r):
            if e['corrected']:
                ax.plot(e['horizontal_ft'], e['vertical_ft'], 'o',
                        color=colours[e['avoider']], mec=INK, mew=0.8,
                        ms=5 if not light else 4, zorder=5)
        top = max(top, max(float(r['vertical'][i].max()) for i in avoider_indices(run)))
    ax.set_xlim(0.0, 5.0 * radius)
    ax.set_ylim(0.0, 1.05 * top)
    ax.set_xlabel('horizontal distance to the helicopter (ft)')
    ax.set_ylabel('vertical distance (ft)')
    ax.set_title(f'Separation — well clear is {radius:.0f} ft away OR {height:.0f} ft above/below')


def plot_run(run: dict, out: str) -> dict:
    plt = _style()
    r = real(run)
    s = summary(run, r)
    colours = _colours(run)
    names = run['names']
    fig = plt.figure(figsize=(16.5, 10.2))
    grid = fig.add_gridspec(3, 2, width_ratios=[1.35, 1.0], height_ratios=[1.5, 1.0, 0.8],
                            left=0.055, right=0.975, top=0.80, bottom=0.07,
                            wspace=0.16, hspace=0.42)
    source = run['source']
    fig.text(0.055, 0.965, run['title'] or run['track'], fontsize=15, fontweight='bold',
             va='top')
    fig.text(0.055, 0.928,
             f'Real ADS-B track: {source.get("aircraft_type")} '
             f'{source.get("registration") or source.get("icao_hex")}, '
             f'{str(source.get("start_utc", ""))[:16].replace("T", " ")} UTC, '
             f'{source.get("duration_s", 0) / 60:.0f} min ({source.get("provider")}).  '
             f'Replayed 1:{run["scale"]:g} at {run["time_scale"]:g}x speed; '
             f'all figures below are at REAL scale.  Seed {run["seed"]}.',
             fontsize=10, color=INK_2, va='top')
    verdict = ('WELL CLEAR throughout' if s['inside_s'] == 0.0
               else f'NOT well clear for {s["inside_s"]:.0f} s')
    fig.text(0.055, 0.898,
             f'{verdict}: closest {s["closest_margin"]:.2f}x the well-clear volume  ·  '
             f'{s["shots"]} shots, {s["corrected"]} needed avoiding '
             f'({s["by_distance"]} by distance, {s["by_height"]} by height)',
             fontsize=10.5, color=INK if s['inside_s'] == 0.0 else LIMIT, va='top',
             fontweight='bold')
    fig.text(0.055, 0.871,
             f'Drones: {s["min_height_ft"]:.0f}-{s["max_height_ft"]:.0f} ft AGL, cruising '
             f'{s["cruise_kt"]:.1f} kt = 1/{run["speed_ratio"]:g} of the helicopter\'s median '
             f'{s["track_median_kt"]:.0f} kt (fastest measured {s["drone_speed_kt"]:.1f} kt).  '
             f'Look-ahead {run["lookahead_s"] * run["time_scale"]:.0f} s along the '
             f'helicopter\'s {run["prediction"]}.',
             fontsize=10, color=INK_2, va='top')

    ax = fig.add_subplot(grid[:, 0])
    draw_map(ax, [run])
    ax.set_title('Ground track — dashed: the helicopter\'s '
                 f'{r["radius_ft"]:.0f} ft circle at each closest approach')
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=INTRUDER, lw=2.2,
                      label=f'{names[run["intruder"]]} helicopter (ADS-B replay)')]
    handles += [Line2D([], [], color=colours[i], lw=2.2, label=f'{names[i]} drone')
                for i in avoider_indices(run)]
    ax.legend(handles=handles, loc='upper left', facecolor='white', framealpha=0.85,
              frameon=True, edgecolor='none')

    ax2 = fig.add_subplot(grid[0, 1])
    draw_separation(ax2, [run])

    ax3 = fig.add_subplot(grid[1, 1])
    for i in [run['intruder']] + avoider_indices(run):
        ax3.plot(r['t'], r['feet'][:, i, 2], color=colours[i], lw=1.7)
    if r['ceiling_ft'] > 0.0:
        ax3.axhline(r['ceiling_ft'], color=LIMIT, lw=1.2)
        ax3.text(r['t'][-1], r['ceiling_ft'] + 15, f'drone ceiling {r["ceiling_ft"]:.0f} ft AGL ',
                 ha='right', va='bottom', fontsize=8.5, color=INK)
    ax3.set_ylim(0.0, max(float(r['feet'][:, :, 2].max()) * 1.08, 600.0))
    ax3.set_title('Height above ground (ft)')
    ax3.tick_params(labelbottom=False)

    ax4 = fig.add_subplot(grid[2, 1], sharex=ax3)
    for i in [run['intruder']] + avoider_indices(run):
        ax4.plot(r['t'], r['speed_kt'][:, i], color=colours[i], lw=1.5)
    ax4.set_ylim(0.0, None)
    ax4.set_title('Ground speed (kt)')
    ax4.set_xlabel('time on the helicopter\'s clock (s)')
    ax4.set_xlim(0.0, float(r['t'][-1]))
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return s


def plot_aggregate(runs: list, out: str) -> list:
    """One row per replayed track: every run of it overlaid."""
    plt = _style()
    groups = {}
    for run in runs:
        groups.setdefault(run['track'], []).append(run)
    rows = len(groups)
    fig = plt.figure(figsize=(18.0, 5.6 * rows + 1.7))
    grid = fig.add_gridspec(rows, 3, width_ratios=[1.25, 1.0, 0.85], left=0.05, right=0.98,
                            top=1.0 - 1.6 / (5.6 * rows + 1.7), bottom=0.6 / (5.6 * rows + 1.7),
                            wspace=0.17, hspace=0.34)
    totals = []
    for row, (name, group) in enumerate(groups.items()):
        stats = [summary(run) for run in group]
        enc = [e for run in group for e in encounters(run)]
        shots = sum(s['shots'] for s in stats)
        corrected = sum(s['corrected'] for s in stats)
        inside = sum(s['inside_s'] for s in stats)
        closest = min(s['closest_margin'] for s in stats)
        r0 = real(group[0])
        totals.append({'track': name, 'runs': len(group), 'shots': shots,
                       'corrected': corrected, 'inside_s': inside, 'closest': closest,
                       'violations': sum(s['violations'] for s in stats),
                       'max_height_ft': max(s['max_height_ft'] for s in stats),
                       'drone_speed_kt': max(s['drone_speed_kt'] for s in stats),
                       'heli_median_kt': float(np.median([s['heli_median_kt'] for s in stats]))})
        ax = fig.add_subplot(grid[row, 0])
        draw_map(ax, group, light=True)
        source = group[0]['source']
        import textwrap
        ax.set_title('\n'.join(textwrap.wrap(group[0]['title'] or name, 46)) + '\n'
                     f'{source.get("aircraft_type")} '
                     f'{source.get("registration") or source.get("icao_hex")}, '
                     f'{str(source.get("start_utc", ""))[:10]} — {len(group)} runs, '
                     f'{shots} shots', fontsize=10.5)
        ax2 = fig.add_subplot(grid[row, 1])
        draw_separation(ax2, group, light=True)
        ax2.set_title(f'Separation: {corrected} of {shots} shots needed avoiding; '
                      + ('never inside the box' if inside == 0.0
                         else f'inside the box for {inside:.0f} s'), fontsize=10.5)
        # Closest approach of every shot, as a multiple of the well-clear volume.
        ax3 = fig.add_subplot(grid[row, 2])
        colours = _colours(group[0])
        rng = np.random.default_rng(0)
        for e in enc:
            if not e['corrected']:
                continue
            y = (0.0 if e['by'] == 'distance' else 1.0) + rng.uniform(-0.22, 0.22)
            ax3.plot(e['margin'], y, 'o', color=colours[e['avoider']], mec='white',
                     mew=0.8, ms=7, alpha=0.9)
        ax3.axvline(1.0, color=LIMIT, lw=1.4)
        ax3.axvspan(0.0, 1.0, color=LIMIT, alpha=0.10, lw=0)
        ax3.set_xlim(0.0, max(2.0, 1.05 * max([e['margin'] for e in enc if e['corrected']],
                                               default=2.0)))
        ax3.set_ylim(-0.6, 1.6)
        ax3.set_yticks([0.0, 1.0])
        ax3.set_yticklabels([])
        ax3.grid(axis='y', visible=False)
        for y, text in ((0.0, f'kept its distance (>= {r0["radius_ft"]:.0f} ft away)'),
                        (1.0, f'cleared by height (>= {r0["half_height_ft"]:.0f} ft below)')):
            ax3.text(0.99, (y + 0.6) / 2.2 + 0.12, text, transform=ax3.transAxes,
                     ha='right', va='bottom', fontsize=9.5, color=INK_2)
        ax3.set_xlabel('closest approach, x the well-clear volume (1 = on its edge)')
        ax3.set_title(f'Closest approach per shot: min {closest:.2f}x', fontsize=10.5)
        ax3.text(0.99, 0.03,
                 f'drones <= {totals[-1]["max_height_ft"]:.0f} ft AGL, '
                 f'<= {totals[-1]["drone_speed_kt"]:.0f} kt\n'
                 f'helicopter median {totals[-1]["heli_median_kt"]:.0f} kt',
                 transform=ax3.transAxes, ha='right', va='bottom', fontsize=9, color=INK_2)
    all_inside = sum(t['inside_s'] for t in totals)
    fig.text(0.05, 1.0 - 0.3 / (5.6 * rows + 1.7),
             f'ADS-B replay: {len(runs)} runs over {rows} real helicopter '
             f'track{"s" if rows != 1 else ""}, {sum(t["shots"] for t in totals)} shots — '
             + ('well clear in every one' if all_inside == 0.0
                else f'not well clear for {all_inside:.0f} s in total'),
             fontsize=15, fontweight='bold', va='top')
    fig.text(0.05, 1.0 - 0.68 / (5.6 * rows + 1.7),
             f'Well clear = {real(runs[0])["radius_ft"]:.0f} ft horizontally OR '
             f'{real(runs[0])["half_height_ft"]:.0f} ft vertically from the helicopter; '
             f'drones below {real(runs[0])["ceiling_ft"]:.0f} ft AGL at one fifth of its '
             f'median speed.  Replayed 1:{runs[0]["scale"]:g} at {runs[0]["time_scale"]:g}x; '
             'drawn at real scale.  Blue / green: the two drones; orange: the helicopter.',
             fontsize=10.5, color=INK_2, va='top')
    fig.savefig(out, dpi=105)
    plt.close(fig)
    return totals


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('bags', nargs='+')
    parser.add_argument('--each', action='store_true',
                        help='with several bags: also one figure per bag')
    parser.add_argument('-o', '--output', help='file name of the (aggregate) figure')
    parser.add_argument('--out-dir', help='where the aggregate goes (default: the '
                                          "bags' common parent)")
    parser.add_argument('--refresh', action='store_true')
    args = parser.parse_args(argv)
    runs = []
    for bag in args.bags:
        bag = os.path.normpath(bag)
        try:
            runs.append(load_run(bag, args.refresh))
        except Exception as exc:               # one broken bag must not stop the rest
            print(f'skipped {bag}: {exc}', file=sys.stderr)
    if not runs:
        print('no usable bag', file=sys.stderr)
        return 1
    if len(runs) == 1 or args.each:
        for run in runs:
            out = (args.output if len(runs) == 1 and args.output
                   else os.path.join(run['path'], 'wellclear_trajectory.png'))
            s = plot_run(run, out)
            print(f'{out}: seed {run["seed"]}, {s["shots"]} shots ({s["corrected"]} needed '
                  f'avoiding), closest {s["closest_margin"]:.2f}x, inside for '
                  f'{s["inside_s"]:.1f} s, drones {s["min_height_ft"]:.0f}-'
                  f'{s["max_height_ft"]:.0f} ft AGL up to {s["drone_speed_kt"]:.1f} kt, '
                  f'helicopter median {s["heli_median_kt"]:.0f} kt')
    if len(runs) > 1:
        folder = args.out_dir or os.path.commonpath([os.path.dirname(r['path']) for r in runs])
        out = args.output or os.path.join(folder, f'wellclear_aggregate_{len(runs)}runs.png')
        for t in plot_aggregate(runs, out):
            print(f'  {t["track"]}: {t["runs"]} runs, {t["shots"]} shots, {t["corrected"]} '
                  f'needed avoiding, closest {t["closest"]:.2f}x, inside {t["inside_s"]:.1f} s '
                  f'({t["violations"]} shots)')
        print(out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
