#!/usr/bin/env python3
"""Draw the intruder and the avoiders from recorded patrol runs.

One bag -> one figure (top-down trajectories, separation over time, altitude):

    python3 src/svg_ground_control/scripts/plot_patrol.py bags/patrol_20261120_041500

Several bags -> one figure each (with --each) plus the aggregate (all runs
overlaid, every encounter's closest approach, how far the avoiders left their
routes and came back):

    python3 src/svg_ground_control/scripts/plot_patrol.py bags/patrol_2026*
    python3 src/svg_ground_control/scripts/plot_patrol.py --each bags/patrol_2026*

Run it inside the robot container (it needs rosbag2_py and matplotlib; the
host has neither): `cd ~/AirStack/robot/ros_ws && sws` first. Figures are
written next to the bags: <bag>/patrol_trajectory.png and
<common parent>/patrol_aggregate_<N>runs.png (or -o / --out-dir).

What is read from a bag (everything the commander publishes anyway):
  /svg/viz/markers        world positions of every drone (the `body` markers,
                          20 Hz, offset-corrected, so sim and real drones are
                          in one frame) and the geofence box
  /svg/commander_status   drone names, which one is the intruder, the seed,
                          the avoiders' routes, the CBF radius, and when the
                          mission was running (only that part is drawn)
  /svg/cbf_active         which drones the CBF was correcting each tick
The extracted tracks are cached in <bag>/patrol_tracks.npz; --refresh re-reads.

It is not tied to simulation: a bag of real drones, or of real avoiders and a
simulated helicopter, draws the same way.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

# ---- look: three series, validated all-pairs in the reference palette
INTRUDER = '#eb6834'          # orange: the helicopter
AVOIDERS = ('#2a78d6', '#1baf7a', '#6250d6', '#e87ba4')   # blue, aqua (+2 spare)
SURFACE = '#fcfcfb'
INK = '#0b0b0b'
INK_2 = '#52514e'
INK_3 = '#8a8984'
GRID = '#e9e8e4'
LIMIT = '#d03b3b'             # the keep-out line (status: critical)

# A pass = a stretch with the intruder closer than PASS_RANGE_FACTOR * 2r in
# which the CBF corrected the avoider (or which came within
# PASS_CLOSE_FACTOR * 2r regardless) -- i.e. a real conflict, not two drones
# that merely flew by each other.
PASS_RANGE_FACTOR = 1.5
PASS_CLOSE_FACTOR = 1.25


# --------------------------------------------------------------------- bags

def read_bag(path: str) -> dict:
    """Tracks of one run, mission part only (see the module docstring)."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    storage = 'mcap'
    meta = os.path.join(path, 'metadata.yaml')
    if os.path.exists(meta):
        with open(meta) as f:
            if 'storage_identifier: sqlite3' in f.read():
                storage = 'sqlite3'
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id=storage),
                rosbag2_py.ConverterOptions('', ''))
    topics = {'/svg/viz/markers', '/svg/commander_status', '/svg/cbf_active'}
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    missing = topics - set(types)
    if missing:
        raise RuntimeError(f'{path}: no {", ".join(sorted(missing))} in the bag')
    scenery = '/svg/viz/scenery'              # optional: the forest backdrop
    wanted = sorted(topics | ({scenery} & set(types)))
    reader.set_filter(rosbag2_py.StorageFilter(topics=wanted))
    classes = {name: get_message(types[name]) for name in wanted}
    tree_top = 0.0                            # height of the tallest tree drawn (m)
    scenery_read = False

    marker_t, marker_xyz = [], []          # body markers: (t, {id: xyz})
    status = []                            # (t, dict)
    cbf = []                               # (t, set of names)
    fence = None
    while reader.has_next():
        topic, data, stamp = reader.read_next()
        t = stamp * 1e-9
        if topic == scenery:
            if not scenery_read:              # it is re-sent unchanged: read it once
                scenery_read = True
                for m in deserialize_message(data, classes[topic]).markers:
                    if m.ns == 'trees' and m.points:
                        tree_top = max(tree_top, max(p.z for p in m.points))
            continue
        msg = deserialize_message(data, classes[topic])
        if topic == '/svg/viz/markers':
            row = {}
            for m in msg.markers:
                if m.ns == 'body':
                    row[m.id // 10] = (m.pose.position.x, m.pose.position.y,
                                       m.pose.position.z)
                elif m.ns == 'fence' and fence is None and m.points:
                    pts = np.array([[p.x, p.y, p.z] for p in m.points])
                    fence = np.vstack([pts.min(axis=0), pts.max(axis=0)])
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
    names = [d['name'] for d in first['drones']]
    info = {}
    for _, snap in status:
        info = snap.get('scenario_info') or info
    intruder = int(info.get('intruder_index', len(names) - 1))
    radius = float(first['cbf']['safety_radius_m'])

    # Mission window(s): status ticks at 5 Hz, markers at 20 Hz.
    st_t = np.array([t for t, _ in status])
    st_on = np.array([bool(s['mission_active']) for _, s in status])
    t_all = np.array(marker_t)
    active = np.interp(t_all, st_t, st_on.astype(float)) > 0.5
    complete = np.array([all(i in row for i in range(len(names))) for row in marker_xyz])
    keep = active & complete
    if not keep.any():
        raise RuntimeError(f'{path}: the mission never ran (no ~/start in the bag)')
    t = t_all[keep]
    xyz = np.array([[row[i] for i in range(len(names))]
                    for row, k in zip(marker_xyz, keep) if k])       # (T, N, 3)
    cbf_t = np.array([c[0] for c in cbf]) if cbf else np.zeros(0)
    cbf_on = np.zeros((len(t), len(names)), dtype=bool)
    if len(cbf_t):
        idx = np.clip(np.searchsorted(cbf_t, t), 0, len(cbf_t) - 1)
        for k, j in enumerate(idx):
            for n in cbf[j][1]:
                if n in names:
                    cbf_on[k, names.index(n)] = True
    routes = np.array(info.get('avoider_routes', []), dtype=float)
    if routes.ndim != 3:                    # no routes (or an old flat list)
        routes = routes.reshape(-1, 2, 3)
    return {
        'path': os.path.abspath(path), 'label': os.path.basename(os.path.normpath(path)),
        'names': names, 'intruder': intruder, 'radius': radius,
        'seed': first.get('scenario_seed'), 'scenario': first.get('scenario', '?'),
        # t0: bag (wall-clock) time of the first mission sample, so the tracks
        # can be lined up with anything else stamped by the wall clock (the
        # Isaac frames of make_patrol_video.py).
        't0': float(t[0]),
        'tree_top': float(tree_top),
        'route_mode': str(info.get('route_mode', 'shuttle')),
        't': t - t[0], 'xyz': xyz, 'cbf': cbf_on, 'routes': routes,
        'fence': fence if fence is not None else np.zeros((0, 3)),
        'modes': [d.get('mode', '?') for d in first['drones']],
    }


def load_run(path: str, refresh: bool = False) -> dict:
    cache = os.path.join(path, 'patrol_tracks.npz')
    if os.path.exists(cache) and not refresh:
        z = np.load(cache, allow_pickle=False)
        meta = json.loads(str(z['meta']))
        if all(k in meta for k in ('t0', 'tree_top', 'route_mode')):   # older caches are re-read
            run = {k: z[k] for k in ('t', 'xyz', 'cbf', 'routes', 'fence')}
            run.update(meta)
            return run
    run = read_bag(path)
    meta = {k: run[k] for k in ('path', 'label', 'names', 'intruder', 'radius',
                                'seed', 'scenario', 'modes', 't0', 'tree_top',
                                'route_mode')}
    try:
        np.savez_compressed(cache, t=run['t'], xyz=run['xyz'], cbf=run['cbf'],
                            routes=run['routes'], fence=run['fence'],
                            meta=json.dumps(meta))
    except OSError as exc:
        print(f'  (not cached: {exc})', file=sys.stderr)
    return run


# ----------------------------------------------------------------- analysis

def avoider_indices(run: dict) -> list:
    return [i for i in range(len(run['names'])) if i != run['intruder']]


def encounters(run: dict) -> list:
    """Every pass of an avoider near the intruder: dicts with the avoider
    index, the time and sample of the closest approach and that distance."""
    out = []
    near = PASS_RANGE_FACTOR * 2.0 * run['radius']
    close = PASS_CLOSE_FACTOR * 2.0 * run['radius']
    intr = run['xyz'][:, run['intruder']]
    for i in avoider_indices(run):
        d = np.linalg.norm(run['xyz'][:, i] - intr, axis=1)
        inside = d < near
        edges = np.flatnonzero(np.diff(np.concatenate([[0], inside.astype(int), [0]])))
        for a, b in zip(edges[::2], edges[1::2]):
            k = a + int(np.argmin(d[a:b]))
            corrected = bool(run['cbf'][a:b, i].any())
            if corrected or d[k] < close:
                out.append({'avoider': i, 'k': k, 't': float(run['t'][k]),
                            'distance': float(d[k]), 'corrected': corrected})
    return out


def legs(run: dict, i: int, slot: int, end_radius: float = 0.45) -> list:
    """An avoider's flight cut into legs, waypoint to waypoint of its route.

    Each leg is a dict with ``s`` = the distance made good along the straight
    line from the waypoint it LEFT to the one it reached (so every leg runs
    0 -> L, whichever way it was flown), ``e`` = the signed horizontal
    distance off that line (m, + = to the left of the direction of travel),
    ``segment`` = the two waypoint indices and ``forward`` = True when the
    second index is the higher one (A -> B rather than B -> A on a 2-point
    lane). A leg starts when the drone was last within ``end_radius`` of a
    waypoint and stops when it first is within it of a different one.
    """
    if slot >= len(run['routes']):
        return []
    points = np.asarray(run['routes'][slot], dtype=float)
    xy = run['xyz'][:, i, :2]
    zone = np.full(len(xy), -1, dtype=int)
    for w, p in enumerate(points):
        zone[np.linalg.norm(xy - p[:2], axis=1) < end_radius] = w
    out, last_k, last_zone = [], None, -1
    for k in np.flatnonzero(zone >= 0):
        z = int(zone[k])
        if last_zone >= 0 and z != last_zone and k > last_k + 1:
            a, b = points[last_zone, :2], points[z, :2]
            axis = b - a
            length = float(np.linalg.norm(axis))
            if length > 1e-6:
                axis /= length
                left = np.array([-axis[1], axis[0]])
                rel = xy[last_k:k + 1] - a
                out.append({'s': rel @ axis, 'e': rel @ left,
                            'cbf': run['cbf'][last_k:k + 1, i],
                            'segment': (last_zone, z), 'forward': z > last_zone})
        last_k, last_zone = k, z
    return out


# ------------------------------------------------------------------ drawing

def _style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE,
        'savefig.facecolor': SURFACE, 'font.size': 10,
        'font.family': ['DejaVu Sans'],
        'axes.edgecolor': GRID, 'axes.labelcolor': INK_2,
        'axes.titlesize': 11, 'axes.titleweight': 'bold', 'axes.titlecolor': INK,
        'axes.titlelocation': 'left', 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
        'grid.linewidth': 0.8, 'xtick.color': INK_2, 'ytick.color': INK_2,
        'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.frameon': False,
        'legend.fontsize': 9, 'lines.solid_capstyle': 'round',
        'lines.solid_joinstyle': 'round',
    })
    return plt


def _colours(run: dict) -> dict:
    colours = {run['intruder']: INTRUDER}
    for slot, i in enumerate(avoider_indices(run)):
        colours[i] = AVOIDERS[slot % len(AVOIDERS)]
    return colours


def _segments(xy: np.ndarray, mask: np.ndarray) -> list:
    """Runs of consecutive True samples of ``mask`` as polylines."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    return [xy[max(a - 1, 0):b + 1] for a, b in zip(edges[::2], edges[1::2])]


def _arrows(ax, xy: np.ndarray, colour: str, every_m: float = 2.5, alpha: float = 1.0):
    """Small direction arrowheads along a path, one every ``every_m`` metres."""
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    dist = np.concatenate([[0.0], np.cumsum(step)])
    for target in np.arange(0.5 * every_m, dist[-1], every_m):
        k = int(np.searchsorted(dist, target))
        if 1 <= k < len(xy) - 1 and np.linalg.norm(xy[k + 1] - xy[k - 1]) > 1e-3:
            ax.annotate('', xy=xy[k + 1], xytext=xy[k - 1],
                        arrowprops=dict(arrowstyle='-|>', color=colour, lw=0,
                                        alpha=alpha, mutation_scale=11,
                                        shrinkA=0, shrinkB=0))


def _map_frame(ax, runs: list):
    """Geofence, routes and limits shared by the top-down panels."""
    from matplotlib.patches import Rectangle
    run = runs[0]
    pts = np.vstack([r['xyz'].reshape(-1, 3)[:, :2] for r in runs])
    if len(run['fence']):
        lo, hi = run['fence']
        ax.add_patch(Rectangle(lo[:2], *(hi - lo)[:2], fill=False, ec=INK_3,
                               lw=1.0, zorder=1))
        ax.text(lo[0] + 0.1, hi[1] - 0.12, 'geofence', color=INK_3, fontsize=8,
                va='top')
        pts = np.vstack([pts, lo[:2], hi[:2]])
    closed = run.get('route_mode', 'shuttle') == 'loop'
    for slot, route in enumerate(run['routes']):
        line = np.vstack([route, route[:1]]) if closed and len(route) > 2 else route
        ax.plot(line[:, 0], line[:, 1], color=INK_3, lw=1.0, ls=(0, (4, 3)),
                zorder=2)
        for k, end in enumerate(route):
            ax.text(end[0], end[1], f' {chr(65 + k)}{slot + 1}', color=INK_2, fontsize=8,
                    va='center', zorder=6)
    pad = 0.4
    ax.set_xlim(pts[:, 0].min() - pad, pts[:, 0].max() + pad)
    ax.set_ylim(pts[:, 1].min() - pad, pts[:, 1].max() + pad)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')


def _legend_handles(run: dict, with_cbf: bool = True) -> list:
    from matplotlib.lines import Line2D
    colours = _colours(run)
    handles = [Line2D([], [], color=colours[run['intruder']], lw=2,
                      label=f'{run["names"][run["intruder"]]} — intruder (helicopter)')]
    for i in avoider_indices(run):
        handles.append(Line2D([], [], color=colours[i], lw=2,
                              label=f'{run["names"][i]} — avoider'))
    if with_cbf:
        handles.append(Line2D([], [], color=INK_2, lw=5, alpha=0.45,
                              label='thick = CBF correcting that drone'))
    handles.append(Line2D([], [], color=INK_3, lw=1, ls=(0, (4, 3)),
                          label='avoider route (nominal)'))
    return handles


def plot_run(run: dict, out: str) -> dict:
    plt = _style()
    colours = _colours(run)
    enc = encounters(run)
    fig = plt.figure(figsize=(14.5, 8.6))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0], height_ratios=[1.35, 1.0],
                            left=0.06, right=0.985, top=0.875, bottom=0.17,
                            wspace=0.16, hspace=0.42)
    ax = fig.add_subplot(grid[:, 0])
    _map_frame(ax, [run])
    order = [run['intruder']] + avoider_indices(run)
    for i in order:
        xy = run['xyz'][:, i, :2]
        ax.plot(xy[:, 0], xy[:, 1], color=colours[i], lw=2.0, zorder=3 if i == run['intruder'] else 4)
        for seg in _segments(xy, run['cbf'][:, i]):
            ax.plot(seg[:, 0], seg[:, 1], color=colours[i], lw=6.0, alpha=0.4,
                    zorder=3)
        _arrows(ax, xy, colours[i])
        ax.plot(*xy[0], 'o', ms=8, color=colours[i], mec=SURFACE, mew=2, zorder=7)
        ax.plot(*xy[-1], 's', ms=7, color=colours[i], mec=SURFACE, mew=2, zorder=7)
    # Closest approach of the tight passes: a tie between the two drones;
    # only the tightest one per avoider is labelled.
    tightest = {}
    tie_range = PASS_CLOSE_FACTOR * 2.0 * run['radius']
    for e in enc:
        a = run['xyz'][e['k'], e['avoider'], :2]
        b = run['xyz'][e['k'], run['intruder'], :2]
        if e['distance'] < tie_range:
            ax.plot([a[0], b[0]], [a[1], b[1]], color=INK, lw=1.0, zorder=8)
            ax.plot(*a, 'o', ms=4.5, color=INK, mec=SURFACE, mew=1.0, zorder=9)
            ax.plot(*b, 'o', ms=4.5, color=INK, mec=SURFACE, mew=1.0, zorder=9)
        if e['avoider'] not in tightest or e['distance'] < tightest[e['avoider']]['distance']:
            tightest[e['avoider']] = e
    for e in tightest.values():
        a = run['xyz'][e['k'], e['avoider'], :2]
        b = run['xyz'][e['k'], run['intruder'], :2]
        ax.annotate(f'{e["distance"]:.2f} m', xy=0.5 * (a + b), xytext=(8, 8),
                    textcoords='offset points', color=INK, fontsize=9,
                    fontweight='bold', zorder=10,
                    bbox=dict(boxstyle='round,pad=0.2', fc=SURFACE, ec='none', alpha=0.9))
    ax.set_title(f'Top-down trajectories   ● start  ■ end  ●—● closest approach '
                 f'(passes under {tie_range:.2f} m)')
    fig.legend(handles=_legend_handles(run), loc='lower left',
               bbox_to_anchor=(0.055, 0.015), ncol=3, columnspacing=1.8)

    # Separation over time (one axis: metres).
    ax2 = fig.add_subplot(grid[0, 1])
    intr = run['xyz'][:, run['intruder']]
    avoid = avoider_indices(run)
    for i in avoid:
        d = np.linalg.norm(run['xyz'][:, i] - intr, axis=1)
        ax2.plot(run['t'], d, color=colours[i], lw=2.0,
                 label=f'{run["names"][i]} ↔ intruder')
    if len(avoid) >= 2:
        d = np.linalg.norm(run['xyz'][:, avoid[0]] - run['xyz'][:, avoid[1]], axis=1)
        ax2.plot(run['t'], d, color=INK_3, lw=1.4,
                 label=f'{run["names"][avoid[0]]} ↔ {run["names"][avoid[1]]}')
    keep_out = 2.0 * run['radius']
    ax2.axhline(keep_out, color=LIMIT, lw=1.2)
    ax2.text(run['t'][-1], keep_out - 0.08, f'keep-out 2r = {keep_out:.2f} m ',
             color=INK, fontsize=8.5, va='top', ha='right')
    for e in enc:
        ax2.plot(e['t'], e['distance'], 'o', ms=5, color=INK, mec=SURFACE, mew=1.0,
                 zorder=5)
    # CBF activity as a strip under the curves.
    top = max(5.0, keep_out * 4.0)
    for slot, i in enumerate(avoid):
        y = -0.22 - 0.2 * slot
        for seg in _segments(np.column_stack([run['t'], np.full(len(run['t']), y)]),
                             run['cbf'][:, i]):
            ax2.plot(seg[:, 0], seg[:, 1], color=colours[i], lw=4.0,
                     solid_capstyle='butt')
    ax2.text(0.0, -0.22 - 0.2 * len(avoid) + 0.02, 'bars: CBF correcting', color=INK_2,
             fontsize=8, va='top')
    ax2.set_ylim(-0.3 - 0.2 * len(avoid) - 0.25, top)
    ax2.set_xlim(0.0, run['t'][-1])
    ax2.set_ylabel('distance between centres (m)')
    inside = sum(1 for e in enc if e['distance'] < keep_out)
    ax2.set_title('Separation — each ● is a pass; '
                  + ('none is inside the keep-out' if inside == 0
                     else f'{inside} of {len(enc)} dip inside the keep-out'), pad=24)
    ax2.legend(loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=3,
               columnspacing=1.4, handlelength=1.4, borderaxespad=0.2)

    # Altitude.
    ax3 = fig.add_subplot(grid[1, 1], sharex=ax2)
    for i in order:
        ax3.plot(run['t'], run['xyz'][:, i, 2], color=colours[i], lw=2.0)
    z = run['xyz'][:, :, 2]
    ax3.set_ylim(0.0, max(2.5, float(z.max()) + 0.3))
    floor = float(run['fence'][0][2]) if len(run['fence']) else 0.0
    if floor > 0.0:                       # the geofence's protected AGL floor
        ax3.set_ylim(0.0, max(2.5, float(z.max()) + 0.3, 1.25 * floor))
        ax3.axhspan(0.0, floor, color=LIMIT, alpha=0.10, lw=0)
        ax3.axhline(floor, color=LIMIT, lw=1.2)
        ax3.text(run['t'][-1], floor - 0.04 * ax3.get_ylim()[1],
                 f'AGL floor {floor:.1f} m — protected, lowest flown {float(z.min()):.2f} m ',
                 color=INK, fontsize=8.5, va='top', ha='right')
        tree_top = float(run.get('tree_top', 0.0))
        if 0.0 < tree_top < floor:
            ax3.axhline(tree_top, color=INK_3, lw=1.0, ls=(0, (4, 3)))
            ax3.text(0.0, tree_top, f' tallest tree {tree_top:.1f} m', color=INK_2,
                     fontsize=8.5, va='bottom', ha='left')
    ax3.set_xlabel('time since ~/start (s)')
    ax3.set_ylabel('altitude z (m)')
    spread = float(z.max() - z.min())
    ax3.set_title('Altitude — ' + (f'all within {spread:.2f} m: the dodges are sideways'
                                   if spread < 0.5 else
                                   f'{spread:.1f} m of spread: the dodges go over / under'))

    worst = min((e['distance'] for e in enc), default=float('nan'))
    modes = ', '.join(sorted(set(run['modes'])))
    fig.suptitle(
        f'Patrol run {run["label"]}  ·  seed {run["seed"]}  ·  {run["t"][-1]:.0f} s  ·  '
        f'{len(enc)} passes, closest {worst:.2f} m (keep-out {keep_out:.2f} m)  ·  '
        f'drones: {modes}',
        x=0.06, ha='left', fontsize=12.5, fontweight='bold', color=INK)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return {'encounters': enc, 'closest': worst}


def plot_aggregate(runs: list, out: str) -> dict:
    """All runs in one figure, one drone per map.

    Overlaying every drone of every run in a single map is a knot of lines:
    the helicopter alone flies some forty laps. So the top row is three small
    multiples on the same axes -- the helicopter, then each avoider -- each
    drawn in its own colour over the others in faint grey; the bottom row
    holds what the maps cannot show: how close every pass came, how far each
    lane crossing went off its lane, and the altitude against the AGL floor.
    """
    plt = _style()
    ref = runs[0]
    colours = _colours(ref)
    avoid = avoider_indices(ref)
    order = [ref['intruder']] + avoid
    fig = plt.figure(figsize=(16.5, 10.6))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.25, 1.0], left=0.05, right=0.985,
                            top=0.9, bottom=0.07, wspace=0.2, hspace=0.3)
    alpha = float(np.clip(1.8 / np.sqrt(len(runs)), 0.25, 0.85))
    keep_out = 2.0 * ref['radius']
    floor = float(ref['fence'][0][2]) if len(ref['fence']) else 0.0
    tree_top = float(ref.get('tree_top', 0.0))

    all_enc = []
    for r, run in enumerate(runs):
        enc = encounters(run)
        for e in enc:
            e['run'] = r
        all_enc.extend(enc)
    all_legs = {i: [leg for run in runs for leg in legs(run, i, slot)]
                for slot, i in enumerate(avoid)}

    # ---- top row: one map per drone
    for column, i in enumerate(order):
        ax = fig.add_subplot(grid[0, column])
        _map_frame(ax, runs)
        if column:
            ax.set_ylabel('')
        for run in runs:                                  # the others, as context
            for j in order:
                if j != i:
                    xy = run['xyz'][:, j, :2]
                    ax.plot(xy[:, 0], xy[:, 1], color=INK_3, lw=0.6, alpha=0.10, zorder=2)
        for run in runs:
            xy = run['xyz'][:, i, :2]
            ax.plot(xy[:, 0], xy[:, 1], color=colours[i], lw=1.2, alpha=alpha, zorder=4)
            if i != run['intruder']:
                for seg in _segments(xy, run['cbf'][:, i]):
                    ax.plot(seg[:, 0], seg[:, 1], color=colours[i], lw=4.5,
                            alpha=0.45 * alpha, zorder=3)
        name = ref['names'][i]
        if i == ref['intruder']:
            laps = sum(float(np.linalg.norm(np.diff(run['xyz'][:, i, :2], axis=0),
                                            axis=1).sum()) for run in runs)
            ax.set_title(f'{name} — helicopter: {len(runs)} random patrols, {laps:.0f} m')
        else:
            mine = [e for e in all_enc if e['avoider'] == i]
            for e in mine:
                p = runs[e['run']]['xyz'][e['k'], i, :2]
                ax.plot(*p, 'o', ms=4.5, color=INK, mec=SURFACE, mew=1.0, zorder=8)
            ax.set_title(f'{name} — avoider: {len(all_legs[i])} legs, '
                         f'{len(mine)} passes (●)')
    from matplotlib.lines import Line2D
    fig.legend(handles=[
        Line2D([], [], color=INK_2, lw=5, alpha=0.4, label='thick = CBF correcting that avoider'),
        Line2D([], [], color=INK, marker='o', ms=4.5, mec=SURFACE, mew=1.0, lw=0,
               label='avoider at the closest approach of a pass'),
        Line2D([], [], color=INK_3, lw=1, ls=(0, (4, 3)), label='avoider route (nominal)'),
        Line2D([], [], color=INK_3, lw=1, alpha=0.5, label='thin grey = the other drones'),
    ], loc='upper right', bbox_to_anchor=(0.985, 0.955), ncol=4, columnspacing=1.6)

    # ---- closest approach of every pass (one axis: metres), a row per avoider
    ax2 = fig.add_subplot(grid[1, 0])
    rng = np.random.default_rng(0)
    for row, i in enumerate(avoid):
        d = np.array([e['distance'] for e in all_enc if e['avoider'] == i])
        y = row + rng.uniform(-0.22, 0.22, size=len(d))
        ax2.plot(d, y, 'o', ms=6.5, color=colours[i], mec=SURFACE, mew=1.2,
                 alpha=0.9, zorder=3)
        if len(d):
            ax2.plot([np.median(d)] * 2, [row - 0.34, row + 0.34], color=INK, lw=1.6,
                     zorder=4)
            ax2.text(np.median(d), row + 0.38, f'median {np.median(d):.2f} m',
                     color=INK, fontsize=8.5, ha='center', va='bottom')
    ax2.axvline(keep_out, color=LIMIT, lw=1.2)
    ax2.text(keep_out, len(avoid) - 0.42, f' keep-out 2r = {keep_out:.2f} m', color=INK,
             fontsize=8.5, va='bottom', ha='left')
    dist = np.array([e['distance'] for e in all_enc]) if all_enc else np.zeros(0)
    lo = min(keep_out - 0.35, dist.min() - 0.1) if len(dist) else keep_out - 0.35
    ax2.set_xlim(max(0.0, lo), PASS_RANGE_FACTOR * keep_out + 0.05)
    ax2.set_ylim(-0.6, len(avoid) - 0.25)
    ax2.set_yticks(range(len(avoid)))
    ax2.set_yticklabels([ref['names'][i] for i in avoid])
    ax2.grid(axis='y', visible=False)
    ax2.set_xlabel('closest distance to the helicopter in a pass (m)')
    below = int((dist < keep_out).sum()) if len(dist) else 0
    ax2.set_title(f'Closest approach, {len(all_enc)} passes: '
                  + ('none inside the keep-out' if below == 0
                     else f'{below} inside the keep-out'))

    # ---- sideways excursion along every lane crossing (one axis: metres)
    ax3 = fig.add_subplot(grid[1, 1])
    n_legs, widest = 0, 0.0
    for i in avoid:
        for leg in all_legs[i]:
            n_legs += 1
            widest = max(widest, float(np.abs(leg['e']).max()))
            ax3.plot(leg['s'], leg['e'], color=colours[i], lw=1.1,
                     alpha=max(0.18, 0.6 * alpha), zorder=3)
    ax3.axhline(0.0, color=INK_3, lw=1.0, ls=(0, (4, 3)))
    ax3.set_xlabel('distance made good along the leg, from the waypoint it left (m)')
    ax3.set_ylabel('off the route (m, + = left of travel)')
    ax3.set_title(f'{n_legs} route legs: up to {widest:.1f} m off the route')

    # ---- altitude of every drone against the floor (one axis: metres)
    ax4 = fig.add_subplot(grid[1, 2])
    lowest, highest = np.inf, 0.0
    for run in runs:
        for i in order:
            z = run['xyz'][:, i, 2]
            lowest, highest = min(lowest, float(z.min())), max(highest, float(z.max()))
            ax4.plot(run['t'], z, color=colours[i], lw=1.0, alpha=max(0.2, 0.6 * alpha))
    top = max(2.5, highest + 0.5)
    # With a floor, the axis starts just under the floor (and the treetops)
    # rather than at the ground, so the metre or two the drones move in is
    # readable; the labels say where it starts.
    bottom = 0.0
    if floor > 0.0:
        bottom = max(0.0, min(floor, tree_top if tree_top > 0.0 else floor, lowest) - 1.2)
    ax4.set_ylim(bottom, top)
    span = top - bottom
    ax4.set_xlim(0.0, max(float(run['t'][-1]) for run in runs))
    if floor > 0.0:
        ax4.axhspan(bottom, floor, color=LIMIT, alpha=0.10, lw=0)
        ax4.axhline(floor, color=LIMIT, lw=1.2)
        ax4.text(ax4.get_xlim()[1], floor - 0.03 * span, f'AGL floor {floor:.1f} m — protected ',
                 color=INK, fontsize=8.5, va='top', ha='right')
        if 0.0 < tree_top < floor:
            ax4.axhline(tree_top, color=INK_3, lw=1.0, ls=(0, (4, 3)))
            ax4.text(0.0, tree_top - 0.03 * span, f' tallest tree {tree_top:.1f} m',
                     color=INK_2, fontsize=8.5, va='top', ha='left')
        ax4.set_title(f'Altitude: lowest {lowest:.2f} m, '
                      + ('never below the floor' if lowest >= floor
                         else f'{floor - lowest:.2f} m under the floor'))
    else:
        ax4.set_title(f'Altitude: {lowest:.2f} to {highest:.2f} m')
    ax4.set_xlabel('time since ~/start (s)')
    ax4.set_ylabel('altitude z (m)')

    worst = float(dist.min()) if len(dist) else float('nan')
    total = sum(float(r['t'][-1]) for r in runs)
    seeds = sorted((r['seed'] for r in runs), key=lambda v: (not isinstance(v, int), v))
    seed_text = (', '.join(str(v) for v in seeds) if len(seeds) <= 4
                 else f'{seeds[0]} … {seeds[-1]}')
    fig.suptitle(
        f'Patrol demo, {len(runs)} runs  ·  {total / 60.0:.1f} min of mission  ·  '
        f'{len(all_enc)} passes  ·  closest {worst:.2f} m, {below} inside the '
        f'{keep_out:.2f} m keep-out  ·  seeds {seed_text}',
        x=0.05, ha='left', fontsize=12.5, fontweight='bold', color=INK)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return {'encounters': all_enc, 'closest': worst, 'below': below, 'legs': n_legs,
            'lowest': lowest}


# --------------------------------------------------------------------- main

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('bags', nargs='+', help='bag directories (patrol runs)')
    parser.add_argument('-o', '--output', help='output file (single bag, or the '
                        'aggregate when several are given)')
    parser.add_argument('--out-dir', help='directory for the figures')
    parser.add_argument('--each', action='store_true',
                        help='with several bags, also draw each run')
    parser.add_argument('--no-aggregate', action='store_true')
    parser.add_argument('--refresh', action='store_true',
                        help='re-read the bags instead of the cached tracks')
    args = parser.parse_args(argv)
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)

    runs = []
    for path in args.bags:
        path = os.path.normpath(path)
        if not os.path.isdir(path):
            continue
        try:
            run = load_run(path, args.refresh)
        except Exception as exc:  # one bad bag must not lose the others
            print(f'skipped {path}: {exc}', file=sys.stderr)
            continue
        runs.append(run)
        print(f'{run["label"]}: seed {run["seed"]}, {run["t"][-1]:.0f} s of mission, '
              f'{len(encounters(run))} passes')
    if not runs:
        print('no usable patrol bag', file=sys.stderr)
        return 1

    single = len(runs) == 1
    if single or args.each:
        for run in runs:
            out = (args.output if single and args.output else os.path.join(
                args.out_dir or run['path'],
                'patrol_trajectory.png' if not args.out_dir
                else f'{run["label"]}_trajectory.png'))
            result = plot_run(run, out)
            print(f'  wrote {out}  (closest {result["closest"]:.2f} m)')
    if not single and not args.no_aggregate:
        parent = args.out_dir or os.path.dirname(runs[0]['path'])
        out = args.output or os.path.join(parent, f'patrol_aggregate_{len(runs)}runs.png')
        result = plot_aggregate(runs, out)
        print(f'wrote {out}: {len(result["encounters"])} passes over {len(runs)} runs, '
              f'closest {result["closest"]:.2f} m, {result["below"]} inside the keep-out, '
              f'{result["legs"]} legs')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
