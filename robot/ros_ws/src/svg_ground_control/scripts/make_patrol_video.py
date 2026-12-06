#!/usr/bin/env python3
"""Patrol run video: the Isaac Sim view full screen, a live trajectory
dashboard laid over it.

    python3 src/svg_ground_control/scripts/make_patrol_video.py \\
        bags/patrol_20261120_051500 bags/_isaac_frames/patrol_20261120_051500

    -> bags/patrol_20261120_051500/patrol_video.mp4   (H.264, the frames' size)

Inputs, both from ONE run:
  the bag       as for plot_patrol.py (drone markers, commander status,
                /svg/cbf_active)
  the frames    frame_NNNNNN.jpg + frames.csv, written by the Isaac launcher
                while its SVG_VIDEO_DIR/record file existed (see
                svg_multi_drone_single_domain.py; `patrol_runs.py --video`
                does the whole thing). frames.csv stamps every frame with the
                wall clock, the bag stamps every message with it, so the
                dashboard on a frame shows exactly what had happened by then.

The dashboard is the plot_patrol.py figure growing in real time: top-down
trails with the drones' keep-out circles, the thick stretches where the CBF
is correcting an avoider, the closest approach of each pass as it happens,
the separation and the altitude over time.

AGL floor: when the run's geofence has a floor above the ground (fence_min z
> 0, read from the bag's fence marker), the film says so -- a caption on the
picture and the floor drawn in the altitude panel, with the lowest altitude
actually flown, so the claim can be checked against the curve next to it.

Runs in the robot container (rosbag2_py, matplotlib, OpenCV with x264).
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import plot_patrol as pp  # noqa: E402

PANEL_FRACTION = 0.36     # dashboard width as a fraction of the frame width
PANEL_MARGIN = 0.022      # gap to the frame edge, fraction of the frame height
PANEL_OPACITY = 0.93
RECENT_S = 6.0            # the bright tail of each trail


def read_frames(frames_dir: str) -> list:
    """[(wall_time, path)] of the frames that exist, in order."""
    out = []
    with open(os.path.join(frames_dir, 'frames.csv')) as f:
        for row in csv.DictReader(f):
            index = int(row['index'])
            for ext in ('jpg', 'png', 'jpeg'):
                path = os.path.join(frames_dir, f'frame_{index:06d}.{ext}')
                if os.path.exists(path) and os.path.getsize(path) > 0:
                    out.append((float(row['wall_time']), path))
                    break
    return out


def floor_caption(floor: float, lowest: float, phase: str, tree_top: float = 0.0) -> list:
    """The AGL-floor note for the picture: [(text, bold)], or [] without a floor."""
    if floor <= 0.0:
        return []
    lines = [(f'AGL floor protected at {floor:.1f} m', True)]
    if 0.0 < tree_top < floor:
        lines.append((f'{floor - tree_top:.1f} m above the tallest tree ({tree_top:.1f} m).', False))
    lines += [('Avoiding the helicopter, a drone may sidestep or climb —', False),
              ('it is never let below the floor (geofence keep-in).', False)]
    if phase == 'mission':
        lines.append((f'Lowest so far: {lowest:.2f} m', False))
    else:
        lines.append(('(takeoff and landing pass through it on purpose)', False))
    return lines


def draw_caption(frame, lines: list, height: int) -> None:
    """A dark translucent chip with ``lines`` in the bottom-left of ``frame``."""
    if not lines:
        return
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont
    scale = height / 1080.0
    fonts = {bold: ImageFont.truetype(
        font_manager.findfont(font_manager.FontProperties(
            family='DejaVu Sans', weight='bold' if bold else 'normal')),
        int(round((27 if bold else 20) * scale))) for bold in (True, False)}
    pad, gap = int(18 * scale), int(7 * scale)
    probe = ImageDraw.Draw(frame)
    sizes = [probe.textbbox((0, 0), text, font=fonts[bold]) for text, bold in lines]
    width = max(b[2] for b in sizes) + 2 * pad
    line_h = [fonts[bold].size + gap for _, bold in lines]
    total = sum(line_h) - gap + 2 * pad
    x0, y0 = int(0.022 * height), height - int(0.022 * height) - total
    chip = Image.new('RGBA', (width, total), (0, 0, 0, 0))
    ImageDraw.Draw(chip).rounded_rectangle([0, 0, width - 1, total - 1],
                                           radius=int(14 * scale), fill=(16, 18, 20, 178))
    draw = ImageDraw.Draw(chip)
    y = pad
    for (text, bold), h in zip(lines, line_h):
        draw.text((pad, y), text, font=fonts[bold],
                  fill=(255, 255, 255, 255) if bold else (232, 232, 228, 255))
        y += h
    frame.paste(chip, (x0, y0), chip)


class Dashboard:
    """The figure, built once; ``draw(k, t)`` moves it to sample ``k``."""

    def __init__(self, run: dict, width: int, height: int):
        plt = pp._style()
        from matplotlib.patches import Circle
        self.run = run
        self.plt = plt
        scale = height / 1032.0
        plt.rcParams.update({'font.size': 10.5 * scale, 'axes.titlesize': 11 * scale,
                             'xtick.labelsize': 8.5 * scale, 'ytick.labelsize': 8.5 * scale,
                             'legend.fontsize': 9 * scale})
        self.fig = plt.figure(figsize=(width / 100.0, height / 100.0), dpi=100)
        grid = self.fig.add_gridspec(
            3, 1, height_ratios=[3.55, 1.0, 0.72], left=0.115, right=0.965,
            top=0.865, bottom=0.055, hspace=0.3)
        self.colours = pp._colours(run)
        self.avoid = pp.avoider_indices(run)
        self.order = [run['intruder']] + self.avoid
        self.keep_out = 2.0 * run['radius']
        self.enc = sorted(pp.encounters(run), key=lambda e: e['k'])
        intr = run['xyz'][:, run['intruder']]
        self.dist = {i: np.linalg.norm(run['xyz'][:, i] - intr, axis=1) for i in self.avoid}
        # The geofence floor (m above ground), 0 when the run had none.
        self.floor = float(run['fence'][0][2]) if len(run['fence']) else 0.0
        self.pair = (np.linalg.norm(run['xyz'][:, self.avoid[0]]
                                    - run['xyz'][:, self.avoid[1]], axis=1)
                     if len(self.avoid) >= 2 else None)
        lw = scale

        # ---- header
        names = run['names']
        self.fig.text(0.045, 0.972, f'Patrol demo  ·  seed {run["seed"]}', fontsize=15 * scale,
                      fontweight='bold', color=pp.INK, va='top')
        self.clock = self.fig.text(0.955, 0.972, '', fontsize=15 * scale, fontweight='bold',
                                   color=pp.INK, va='top', ha='right')
        self.status = self.fig.text(0.045, 0.938, '', fontsize=10.5 * scale,
                                    color=pp.INK_2, va='top')
        from matplotlib.lines import Line2D
        handles = [Line2D([], [], color=self.colours[run['intruder']], lw=2.4 * lw,
                          label=f'{names[run["intruder"]]} helicopter (intruder)')]
        handles += [Line2D([], [], color=self.colours[i], lw=2.4 * lw,
                           label=f'{names[i]} avoider') for i in self.avoid]
        handles.append(Line2D([], [], color=pp.INK_2, lw=6 * lw, alpha=0.4,
                              label='CBF correcting'))
        self.fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.03, 0.918),
                        ncol=2, columnspacing=1.2, handlelength=1.6, borderaxespad=0.0)

        # ---- top-down map
        ax = self.fig.add_subplot(grid[0])
        pp._map_frame(ax, [run])
        ax.set_xlabel('')
        ax.set_ylabel('')
        ax.tick_params(length=2)
        self.trail, self.recent, self.thick, self.dot, self.ring = {}, {}, {}, {}, {}
        for i in self.order:
            c = self.colours[i]
            self.trail[i], = ax.plot([], [], color=c, lw=1.3 * lw, alpha=0.5, zorder=3)
            self.thick[i], = ax.plot([], [], color=c, lw=6.5 * lw, alpha=0.38, zorder=3)
            self.recent[i], = ax.plot([], [], color=c, lw=2.8 * lw, zorder=5)
            self.ring[i] = Circle((0, 0), run['radius'], fc=c, ec=c, alpha=0.16,
                                  lw=1.0 * lw, zorder=4)
            ax.add_patch(self.ring[i])
            self.dot[i], = ax.plot([], [], 'o', ms=9 * lw, color=c, mec=pp.SURFACE,
                                   mew=2 * lw, zorder=8)
        self.ties, = ax.plot([], [], color=pp.INK, lw=1.0 * lw, marker='o', ms=4 * lw,
                             mec=pp.SURFACE, mew=0.8 * lw, zorder=9)
        self.map_ax = ax

        # ---- separation
        ax2 = self.fig.add_subplot(grid[1])
        total = float(run['t'][-1])
        self.sep = {i: ax2.plot([], [], color=self.colours[i], lw=2.0 * lw)[0]
                    for i in self.avoid}
        self.sep_pair, = ax2.plot([], [], color=pp.INK_3, lw=1.2 * lw)
        ax2.axhline(self.keep_out, color=pp.LIMIT, lw=1.2 * lw)
        ax2.text(total, self.keep_out - 0.12, f'keep-out {self.keep_out:.2f} m ',
                 color=pp.INK, fontsize=8.5 * scale, va='top', ha='right')
        self.sep_dots, = ax2.plot([], [], 'o', ms=5 * lw, color=pp.INK, mec=pp.SURFACE,
                                  mew=1.0 * lw, zorder=5)
        self.cursors = [ax2.axvline(0.0, color=pp.INK_3, lw=0.9 * lw)]
        ax2.set_xlim(0.0, total)
        ax2.set_ylim(0.0, max(5.0, 4.0 * self.keep_out))
        ax2.set_title('Distance to the helicopter (m)', pad=3 * scale)
        ax2.tick_params(labelbottom=False, length=2)

        # ---- altitude
        ax3 = self.fig.add_subplot(grid[2], sharex=ax2)
        self.alt = {i: ax3.plot([], [], color=self.colours[i], lw=1.8 * lw)[0]
                    for i in self.order}
        self.cursors.append(ax3.axvline(0.0, color=pp.INK_3, lw=0.9 * lw))
        ax3.set_ylim(0.0, max(2.5, float(run['xyz'][:, :, 2].max()) + 0.3))
        self.tree_top = float(run.get('tree_top', 0.0))
        if self.floor > 0.0:
            top = max(ax3.get_ylim()[1], 1.25 * self.floor)
            ax3.set_ylim(0.0, top)
            ax3.axhspan(0.0, self.floor, color=pp.LIMIT, alpha=0.10, lw=0)
            ax3.axhline(self.floor, color=pp.LIMIT, lw=1.2 * lw)
            ax3.text(total, self.floor - 0.04 * top,
                     f'AGL floor {self.floor:.1f} m — protected ',
                     color=pp.INK, fontsize=8.5 * scale, va='top', ha='right')
            if 0.0 < self.tree_top < self.floor:
                ax3.axhline(self.tree_top, color=pp.INK_3, lw=1.0 * lw, ls=(0, (4, 3)))
                ax3.text(0.0, self.tree_top - 0.04 * top,
                         f' tallest tree {self.tree_top:.1f} m', color=pp.INK_2,
                         fontsize=8.5 * scale, va='top', ha='left')
            ax3.set_title('Altitude (m) — no drone may go below the floor', pad=3 * scale)
        else:
            ax3.set_title('Altitude (m)', pad=3 * scale)
        ax3.set_xlabel('time since start (s)', labelpad=1)
        ax3.tick_params(length=2)

    def draw(self, k: int, t: float, phase: str) -> np.ndarray:
        """Render the state at sample ``k`` (time ``t`` s); returns RGB (H, W, 3)."""
        run = self.run
        k = int(np.clip(k, 0, len(run['t']) - 1))
        ts = run['t'][:k + 1]
        first_recent = int(np.searchsorted(run['t'], run['t'][k] - RECENT_S))
        for i in self.order:
            xy = run['xyz'][:k + 1, i, :2]
            self.trail[i].set_data(xy[:, 0], xy[:, 1])
            self.recent[i].set_data(xy[first_recent:, 0], xy[first_recent:, 1])
            on = run['cbf'][:k + 1, i]
            if on.any():
                # keep the sample before each corrected stretch so it is drawn
                keep = on | np.append(on[1:], False)
                masked = np.where(keep[:, None], xy, np.nan)
                self.thick[i].set_data(masked[:, 0], masked[:, 1])
            self.dot[i].set_data([xy[-1, 0]], [xy[-1, 1]])
            self.ring[i].center = (xy[-1, 0], xy[-1, 1])
            self.alt[i].set_data(ts, run['xyz'][:k + 1, i, 2])
        for i in self.avoid:
            self.sep[i].set_data(ts, self.dist[i][:k + 1])
        if self.pair is not None:
            self.sep_pair.set_data(ts, self.pair[:k + 1])
        done = [e for e in self.enc if e['k'] <= k]
        tie_x, tie_y = [], []
        tie_range = pp.PASS_CLOSE_FACTOR * self.keep_out
        for e in done:
            if e['distance'] < tie_range:
                a = run['xyz'][e['k'], e['avoider'], :2]
                b = run['xyz'][e['k'], run['intruder'], :2]
                tie_x += [a[0], b[0], np.nan]
                tie_y += [a[1], b[1], np.nan]
        self.ties.set_data(tie_x, tie_y)
        self.sep_dots.set_data([e['t'] for e in done], [e['distance'] for e in done])
        for cursor in self.cursors:
            cursor.set_xdata([run['t'][k], run['t'][k]])
        self.clock.set_text(f't = {max(t, 0.0):5.1f} s' if phase == 'mission' else phase)
        now = [self.dist[i][k] for i in self.avoid]
        correcting = [run['names'][i] for i in self.avoid if run['cbf'][k, i]]
        closest = min((e['distance'] for e in done), default=None)
        self.status.set_text(
            f'{len(done)} passes'
            + (f'  ·  closest {closest:.2f} m' if closest is not None else '')
            + f'  ·  now {min(now):.2f} m'
            + (f'  ·  CBF on {", ".join(correcting)}' if correcting else ''))
        self.lowest = float(run['xyz'][:k + 1, :, 2].min())
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3].copy()


def make_video(bag: str, frames_dir: str, out: str, refresh: bool = False,
               fps: float = 0.0, lead_s: float = 30.0, tail_s: float = 30.0) -> dict:
    import cv2
    from PIL import Image, ImageDraw

    run = pp.load_run(bag, refresh)
    frames = read_frames(frames_dir)
    # The mission plus the takeoff before it and the landing after it, as
    # far as they were filmed (the dashboard only has data for the mission).
    t_end = run['t0'] + float(run['t'][-1])
    frames = [f for f in frames if run['t0'] - lead_s <= f[0] <= t_end + tail_s]
    if len(frames) < 2:
        raise RuntimeError(f'{frames_dir}: no frames overlap the mission in {bag}')
    if fps <= 0.0:
        fps = (len(frames) - 1) / max(frames[-1][0] - frames[0][0], 1e-3)
    first = Image.open(frames[0][1]).convert('RGB')
    width, height = first.size
    width -= width % 2
    height -= height % 2
    margin = int(round(PANEL_MARGIN * height))
    panel_w = int(round(PANEL_FRACTION * width))
    panel_h = height - 2 * margin
    dash = Dashboard(run, panel_w, panel_h)
    mask = Image.new('L', (panel_w, panel_h), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        [0, 0, panel_w - 1, panel_h - 1], radius=int(0.018 * height),
        fill=int(round(255 * PANEL_OPACITY)))
    corner = (width - panel_w - margin, margin)

    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*'avc1'), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError('OpenCV cannot open an H.264 (avc1) writer here')
    written = 0
    try:
        for wall, path in frames:
            try:
                frame = Image.open(path).convert('RGB').crop((0, 0, width, height))
            except Exception:                      # a frame cut off mid-write
                continue
            tau = wall - run['t0']
            phase = ('takeoff' if tau < 0.0
                     else 'mission' if tau <= run['t'][-1] else 'landing')
            k = int(np.searchsorted(run['t'], tau))
            panel = dash.draw(k, tau, phase)
            if panel.shape[1] != panel_w or panel.shape[0] != panel_h:
                panel = np.asarray(Image.fromarray(panel).resize((panel_w, panel_h)))
            frame.paste(Image.fromarray(panel), corner, mask)
            draw_caption(frame, floor_caption(dash.floor, dash.lowest, phase,
                                              dash.tree_top), height)
            writer.write(cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2BGR))
            written += 1
    finally:
        writer.release()
        dash.plt.close(dash.fig)
    return {'frames': written, 'fps': fps, 'size': (width, height),
            'seconds': written / fps, 'seed': run['seed'], 'floor': dash.floor,
            'lowest': float(run['xyz'][:, :, 2].min())}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('bag', help='bag directory of the run')
    parser.add_argument('frames', help='directory with frame_*.jpg and frames.csv')
    parser.add_argument('-o', '--output', help='default: <bag>/patrol_video.mp4')
    parser.add_argument('--fps', type=float, default=0.0,
                        help='playback rate (default: the rate the frames were '
                             'recorded at, i.e. real time)')
    parser.add_argument('--refresh', action='store_true',
                        help='re-read the bag instead of the cached tracks')
    args = parser.parse_args(argv)
    bag = os.path.normpath(args.bag)
    out = args.output or os.path.join(bag, 'patrol_video.mp4')
    result = make_video(bag, os.path.normpath(args.frames), out, args.refresh, args.fps)
    print(f'wrote {out}: seed {result["seed"]}, {result["frames"]} frames, '
          f'{result["size"][0]}x{result["size"][1]} at {result["fps"]:.1f} fps '
          f'({result["seconds"]:.0f} s, {os.path.getsize(out) / 1e6:.1f} MB)'
          + (f'; AGL floor {result["floor"]:.1f} m, lowest altitude in the mission '
             f'{result["lowest"]:.2f} m' if result['floor'] > 0.0 else '; no AGL floor in this run'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
