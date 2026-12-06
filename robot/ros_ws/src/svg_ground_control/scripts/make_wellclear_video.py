#!/usr/bin/env python3
"""ADS-B replay video: the Isaac Sim view full screen, a live well-clear
dashboard laid over it -- in the helicopter's real units.

    python3 src/svg_ground_control/scripts/make_wellclear_video.py \\
        bags/adsb_kcpm_20261203_230500 bags/_isaac_frames/seed101_1796339000

    -> bags/adsb_kcpm_20261203_230500/wellclear_video.mp4

Inputs, both from ONE run: the bag (as for plot_wellclear.py) and the frames
the Isaac launcher saved while its SVG_VIDEO_DIR/record file existed
(frame_NNNNNN.jpg + frames.csv, wall-clock stamped like the bag;
`patrol_runs.py --video` does the whole thing).

Without a frames directory the 3-D view is DRAWN from the bag instead
(wellclear_scene.py: the same aerial photograph, camera angle, keep-out cage
and drone markers as the Isaac scene, no simulator or GPU needed):

    python3 src/svg_ground_control/scripts/make_wellclear_video.py bags/adsb_kcpm_20261203_230500

The simulation flies the track shrunk (1:50, 5x time), so the film runs at
5x speed; every number on it is converted back: feet, knots and the
helicopter's own clock. The dashboard is the plot_wellclear.py figure growing
as the run goes: the ground track over the airport's aerial photograph with
the helicopter's well-clear circle, horizontal against vertical separation
with the forbidden box, and height above ground with the drones' ceiling.

Runs in the robot container (rosbag2_py, matplotlib, OpenCV with x264).
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import plot_wellclear as pw  # noqa: E402
from make_patrol_video import read_frames  # noqa: E402

PANEL_FRACTION = 0.36
PANEL_MARGIN = 0.022
PANEL_OPACITY = 0.94
RECENT_S = 60.0           # bright tail of each trail, on the helicopter's clock


def draw_caption(frame, lines: list, height: int, top: bool = True) -> None:
    """A dark translucent chip with ``lines`` ([(text, bold)]) in the top-left
    (or bottom-left) corner of ``frame``."""
    if not lines:
        return
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont
    scale = height / 1080.0
    fonts = {bold: ImageFont.truetype(
        font_manager.findfont(font_manager.FontProperties(
            family='DejaVu Sans', weight='bold' if bold else 'normal')),
        int(round((26 if bold else 19) * scale))) for bold in (True, False)}
    pad, gap = int(16 * scale), int(6 * scale)
    probe = ImageDraw.Draw(frame)
    sizes = [probe.textbbox((0, 0), text, font=fonts[bold]) for text, bold in lines]
    width = max(b[2] for b in sizes) + 2 * pad
    line_h = [fonts[bold].size + gap for _, bold in lines]
    total = sum(line_h) - gap + 2 * pad
    edge = int(0.022 * height)
    x0, y0 = edge, edge if top else height - edge - total
    chip = Image.new('RGBA', (width, total), (0, 0, 0, 0))
    ImageDraw.Draw(chip).rounded_rectangle([0, 0, width - 1, total - 1],
                                           radius=int(14 * scale), fill=(16, 18, 20, 190))
    draw = ImageDraw.Draw(chip)
    y = pad
    for (text, bold), h in zip(lines, line_h):
        draw.text((pad, y), text, font=fonts[bold],
                  fill=(255, 255, 255, 255) if bold else (232, 232, 228, 255))
        y += h
    frame.paste(chip, (x0, y0), chip)


def clock(seconds: float) -> str:
    seconds = max(0.0, seconds)
    return f'{int(seconds // 60):02d}:{int(seconds % 60):02d}'


class Dashboard:
    """The figure, built once; ``draw(k, phase)`` moves it to sample ``k``.

    The static parts (photograph, axes, limits) are rendered once and kept;
    each frame only redraws the moving lines over that background.
    """

    def __init__(self, run: dict, width: int, height: int):
        plt = pw._style()
        from matplotlib.patches import Circle, Rectangle
        self.run = run
        self.plt = plt
        self.r = r = pw.real(run)
        self.enc = sorted(pw.encounters(run, r), key=lambda e: e['k'])
        scale = height / 1032.0
        plt.rcParams.update({'font.size': 10.5 * scale, 'axes.titlesize': 10.5 * scale,
                             'xtick.labelsize': 8 * scale, 'ytick.labelsize': 8 * scale})
        self.fig = fig = plt.figure(figsize=(width / 100.0, height / 100.0), dpi=100)
        self.colours = pw._colours(run)
        self.avoid = pw.avoider_indices(run)
        self.order = [run['intruder']] + self.avoid
        names = run['names']
        lw = scale
        picture, extent = pw.photo(run)
        aspect = ((extent[3] - extent[2]) / (extent[1] - extent[0])) if extent else 0.75
        # Rows: map (as tall as its aspect allows), separation, height.
        map_h = float(np.clip(0.88 * aspect * width / height, 0.26, 0.47))
        top = 0.885
        gap = 0.058
        rest = top - map_h - 2 * gap - 0.05
        sep_h, alt_h = 0.60 * rest, 0.40 * rest
        left, right = 0.125, 0.965

        # ---- header
        source = run['source']
        fig.text(0.04, 0.978, 'ADS-B replay  ·  well clear', fontsize=14.5 * scale,
                 fontweight='bold', color=pw.INK, va='top')
        self.clock = fig.text(0.96, 0.978, '', fontsize=14.5 * scale, fontweight='bold',
                              color=pw.INK, va='top', ha='right', animated=True)
        fig.text(0.04, 0.948,
                 f'{source.get("aircraft_type")} '
                 f'{source.get("registration") or source.get("icao_hex")} at '
                 f'{run["reference"].get("airport")}, '
                 f'{str(source.get("start_utc", ""))[:10]}  ·  seed {run["seed"]}',
                 fontsize=9.5 * scale, color=pw.INK_2, va='top')
        self.status = fig.text(0.04, 0.923, '', fontsize=9.5 * scale, color=pw.INK,
                               va='top', animated=True)

        # ---- map
        ax = fig.add_axes([left, top - map_h, right - left, map_h])
        if picture is not None:
            ax.imshow(picture, extent=extent, zorder=0)
            ax.imshow(np.full((2, 2, 4), [1.0, 1.0, 1.0, 0.34]), extent=extent, zorder=1)
            ax.set_xlim(extent[0], extent[1])
            ax.set_ylim(extent[2], extent[3])
        intr = r['feet'][:, run['intruder']]
        ax.plot(intr[:, 0], intr[:, 1], color=pw.INTRUDER, lw=0.8 * lw, alpha=0.55, zorder=2,
                ls=(0, (3, 2)))
        ax.set_aspect('equal', adjustable='box')
        ax.grid(False)
        ax.tick_params(length=2)
        ax.set_title('Ground track (ft)', pad=3 * scale)
        self.trail, self.recent, self.dot = {}, {}, {}
        for i in self.order:
            c = self.colours[i]
            self.trail[i], = ax.plot([], [], color=c, lw=1.2 * lw, alpha=0.6, zorder=4,
                                     animated=True)
            self.recent[i], = ax.plot([], [], color=c, lw=2.6 * lw, zorder=5, animated=True)
            self.dot[i], = ax.plot([], [], 'o' if i != run['intruder'] else 's',
                                   ms=8 * lw, color=c, mec='white', mew=1.6 * lw, zorder=8,
                                   animated=True)
        self.circle = Circle((0, 0), r['radius_ft'], fc=pw.INTRUDER, ec=pw.INTRUDER,
                             alpha=0.20, lw=1.2 * lw, zorder=3, animated=True)
        ax.add_patch(self.circle)
        from matplotlib.patches import Polygon
        self.ahead = Polygon(np.zeros((3, 2)), closed=True, fc=pw.INTRUDER, ec=pw.INTRUDER,
                             alpha=0.20, lw=0.8 * lw, zorder=3, animated=True)
        ax.add_patch(self.ahead)
        self.edge = Circle((0, 0), r['radius_ft'], fc='none', ec=pw.INTRUDER, lw=1.4 * lw,
                           zorder=6, animated=True)
        ax.add_patch(self.edge)
        self.ties, = ax.plot([], [], color=pw.INK, lw=0.9 * lw, marker='o', ms=3.5 * lw,
                             mec='white', mew=0.7 * lw, zorder=9, animated=True)
        self.map_ax = ax

        # ---- separation: horizontal against vertical
        y0 = top - map_h - gap - sep_h
        ax2 = fig.add_axes([left, y0, right - left, sep_h])
        radius, half = r['radius_ft'], r['half_height_ft']
        ax2.add_patch(Rectangle((0, 0), radius, half, fc=pw.LIMIT, ec='none', alpha=0.14))
        ax2.plot([radius, radius, 0], [0, half, half], color=pw.LIMIT, lw=1.3 * lw)
        ax2.text(0.5 * radius, 0.5 * half, 'not\nwell clear', color=pw.LIMIT,
                 fontsize=8.5 * scale, ha='center', va='center', fontweight='bold')
        ax2.set_xlim(0.0, 5.0 * radius)
        ax2.set_ylim(0.0, 1.05 * max(2.4 * half, max(float(r['vertical'][i].max())
                                                    for i in self.avoid)))
        ax2.set_title(f'To the helicopter: horizontal vs vertical (ft) — '
                      f'{radius:.0f} ft OR {half:.0f} ft', pad=3 * scale)
        ax2.tick_params(length=2)
        self.sep_trail, self.sep_recent, self.sep_dot = {}, {}, {}
        for i in self.avoid:
            c = self.colours[i]
            self.sep_trail[i], = ax2.plot([], [], color=c, lw=1.0 * lw, alpha=0.45,
                                          animated=True)
            self.sep_recent[i], = ax2.plot([], [], color=c, lw=2.4 * lw, animated=True)
            self.sep_dot[i], = ax2.plot([], [], 'o', ms=8 * lw, color=c, mec='white',
                                        mew=1.6 * lw, zorder=6, animated=True)
        self.sep_ax = ax2

        # ---- height
        ax3 = fig.add_axes([left, 0.05, right - left, alt_h])
        total = float(r['t'][-1])
        ax3.set_xlim(0.0, total)
        ax3.set_ylim(0.0, max(float(r['feet'][:, :, 2].max()) * 1.1, 600.0))
        if r['ceiling_ft'] > 0.0:
            ax3.axhline(r['ceiling_ft'], color=pw.LIMIT, lw=1.2 * lw)
            ax3.text(total, r['ceiling_ft'] + 0.02 * ax3.get_ylim()[1],
                     f'drone ceiling {r["ceiling_ft"]:.0f} ft ', ha='right', va='bottom',
                     fontsize=8 * scale, color=pw.INK)
        ax3.set_title('Height above ground (ft) over the helicopter\'s clock (s)',
                      pad=3 * scale)
        ax3.tick_params(length=2)
        self.alt = {i: ax3.plot([], [], color=self.colours[i], lw=1.7 * lw, animated=True)[0]
                    for i in self.order}
        self.cursor = ax3.axvline(0.0, color=pw.INK_3, lw=0.9 * lw, animated=True)
        self.alt_ax = ax3

        # ---- legend (static)
        from matplotlib.lines import Line2D
        handles = [Line2D([], [], color=self.colours[run['intruder']], lw=2.4 * lw,
                          label=f'{names[run["intruder"]]} helicopter')]
        handles += [Line2D([], [], color=self.colours[i], lw=2.4 * lw, label=names[i])
                    for i in self.avoid]
        ax.legend(handles=handles, loc='upper left', ncol=3, columnspacing=1.0,
                  handlelength=1.4, borderaxespad=0.3, facecolor='white', framealpha=0.85,
                  frameon=True, edgecolor='none', fontsize=8.5 * scale)

        fig.canvas.draw()
        self.background = fig.canvas.copy_from_bbox(fig.bbox)
        self.lowest_margin = np.inf

    def draw(self, k: int, phase: str) -> np.ndarray:
        run, r = self.run, self.r
        k = int(np.clip(k, 0, len(r['t']) - 1))
        now = float(r['t'][k])
        first = int(np.searchsorted(r['t'], now - RECENT_S))
        for i in self.order:
            xy = r['feet'][:k + 1, i, :2]
            self.trail[i].set_data(xy[:, 0], xy[:, 1])
            self.recent[i].set_data(xy[first:, 0], xy[first:, 1])
            self.dot[i].set_data([xy[-1, 0]], [xy[-1, 1]])
            self.alt[i].set_data(r['t'][:k + 1], r['feet'][:k + 1, i, 2])
        heli = r['feet'][k, run['intruder']]
        self.circle.center = self.edge.center = (heli[0], heli[1])
        outline = pw.lookahead_footprint(run, k)
        if outline is None:
            self.ahead.set_xy(np.tile(heli[:2], (3, 1)))
        else:
            origin = np.asarray(run['origin'], dtype=float)[:2]
            self.ahead.set_xy((outline - origin) * run['scale'] / pw.FT)
        for i in self.avoid:
            h, v = r['horizontal'][i], r['vertical'][i]
            self.sep_trail[i].set_data(h[:k + 1], v[:k + 1])
            self.sep_recent[i].set_data(h[first:k + 1], v[first:k + 1])
            self.sep_dot[i].set_data([h[k]], [v[k]])
        done = [e for e in self.enc if e['k'] <= k and e['corrected']]
        tie_x, tie_y = [], []
        for e in done:
            a = r['feet'][e['k'], e['avoider'], :2]
            b = r['feet'][e['k'], run['intruder'], :2]
            tie_x += [a[0], b[0], np.nan]
            tie_y += [a[1], b[1], np.nan]
        self.ties.set_data(tie_x, tie_y)
        self.cursor.set_xdata([now, now])
        total = float(r['t'][-1])
        self.clock.set_text(f'{clock(now)} / {clock(total)}' if phase == 'replay' else phase)
        self.lowest_margin = min(float(r['margin'][i][:k + 1].min()) for i in self.avoid)
        self.status.set_text(
            f'closest so far {self.lowest_margin:.2f}x the well-clear volume'
            + (f'  ·  {len(done)} shot{"s" if len(done) != 1 else ""} avoided'
               if done else ''))
        canvas = self.fig.canvas
        canvas.restore_region(self.background)
        for artists, axes in (
                (list(self.trail.values()) + list(self.recent.values())
                 + [self.ahead, self.circle, self.edge]
                 + list(self.dot.values()) + [self.ties], self.map_ax),
                (list(self.sep_trail.values()) + list(self.sep_recent.values())
                 + list(self.sep_dot.values()), self.sep_ax),
                (list(self.alt.values()) + [self.cursor], self.alt_ax)):
            for artist in artists:
                axes.draw_artist(artist)
        self.fig.draw_artist(self.clock)
        self.fig.draw_artist(self.status)
        return np.asarray(canvas.buffer_rgba())[:, :, :3].copy()

    def caption(self, k: int, phase: str) -> list:
        """[(text, bold)] for the chip on the picture."""
        run, r = self.run, self.r
        k = int(np.clip(k, 0, len(r['t']) - 1))
        source = run['source']
        cruise = run['avoider_speed'] * run['scale'] / run['time_scale'] / pw.KT
        lines = [
            (f'WELL CLEAR: {r["radius_ft"]:.0f} ft horizontally or '
             f'{r["half_height_ft"]:.0f} ft vertically', True),
            (f'Drones stay below {r["ceiling_ft"]:.0f} ft AGL and fly {cruise:.0f} kt — '
             f'1/{run["speed_ratio"]:g} of the helicopter\'s speed.', False),
            (f'Helicopter: real ADS-B track ({source.get("aircraft_type")} '
             f'{source.get("registration") or source.get("icao_hex")}, '
             f'{str(source.get("start_utc", ""))[:10]}), replayed 1:{run["scale"]:g} '
             f'at {run["time_scale"]:g}x speed.', False),
        ]
        if phase == 'replay':
            heli = run['intruder']
            lines.append((f'Helicopter {r["speed_kt"][k, heli]:.0f} kt at '
                          f'{r["feet"][k, heli, 2]:.0f} ft AGL', False))
            for i in self.avoid:
                below = r['feet'][k, heli, 2] - r['feet'][k, i, 2]
                lines.append((f'{run["names"][i]}: {r["feet"][k, i, 2]:.0f} ft AGL, '
                              f'{r["horizontal"][i][k]:,.0f} ft away, '
                              f'{abs(below):.0f} ft {"below" if below >= 0 else "above"}', False))
        elif phase == 'takeoff':
            lines.append(('Getting into position; the replay starts in a moment.', False))
        else:
            lines.append(('Replay over: everyone returns to its takeoff point and lands.',
                          False))
        return lines


def make_video(bag: str, frames_dir, out: str, refresh: bool = False,
               fps: float = 0.0, lead_s: float = 25.0, tail_s: float = 35.0,
               size=(1920, 1080)) -> dict:
    import cv2
    from PIL import Image, ImageDraw

    run = pw.load_run(bag, refresh)
    scene = None
    if frames_dir:
        frames = read_frames(frames_dir)
        t_end = run['t0'] + float(run['wall'][-1])
        frames = [f for f in frames if run['t0'] - lead_s <= f[0] <= t_end + tail_s]
        if len(frames) < 2:
            raise RuntimeError(f'{frames_dir}: no frames overlap the replay in {bag}')
        if fps <= 0.0:
            fps = (len(frames) - 1) / max(frames[-1][0] - frames[0][0], 1e-3)
        first = Image.open(frames[0][1]).convert('RGB')
        width, height = first.size
    else:
        # No footage: draw the scene from the bag, the replay only, plus a
        # two-second hold on the last frame.
        from wellclear_scene import SceneView
        width, height = size
        fps = fps if fps > 0.0 else 30.0
        scene = SceneView(run, pw.track_file(run), width - width % 2, height - height % 2,
                          lookahead=pw.lookahead_footprint)
        last = float(run['wall'][-1])
        frames = [(run['t0'] + min(t, last), None)
                  for t in np.arange(0.0, last + 2.0, 1.0 / fps)]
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
            tau = wall - run['t0']
            phase = ('takeoff' if tau < 0.0
                     else 'replay' if tau <= run['wall'][-1] else 'landing')
            k = int(np.searchsorted(run['wall'], tau))
            if scene is not None:
                frame = Image.fromarray(scene.frame(k))
            else:
                try:
                    frame = Image.open(path).convert('RGB').crop((0, 0, width, height))
                except Exception:                  # a frame cut off mid-write
                    continue
            panel = dash.draw(k, phase)
            if panel.shape[1] != panel_w or panel.shape[0] != panel_h:
                panel = np.asarray(Image.fromarray(panel).resize((panel_w, panel_h)))
            frame.paste(Image.fromarray(panel), corner, mask)
            draw_caption(frame, dash.caption(k, phase), height)
            writer.write(cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2BGR))
            written += 1
    finally:
        writer.release()
        dash.plt.close(dash.fig)
    s = pw.summary(run)
    return {'frames': written, 'fps': fps, 'size': (width, height),
            'view': 'drawn from the bag' if scene is not None else 'Isaac footage',
            'seconds': written / fps, 'seed': run['seed'], 'track': run['track'],
            'closest': s['closest_margin'], 'inside_s': s['inside_s']}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('bag', help='bag directory of the run')
    parser.add_argument('frames', nargs='?', default=None,
                        help='directory with frame_*.jpg and frames.csv (Isaac footage); '
                             'omit to draw the 3-D view from the bag instead')
    parser.add_argument('-o', '--output', help='default: <bag>/wellclear_video.mp4')
    parser.add_argument('--fps', type=float, default=0.0,
                        help='playback rate (default: the rate the frames were recorded at)')
    parser.add_argument('--refresh', action='store_true')
    args = parser.parse_args(argv)
    bag = os.path.normpath(args.bag)
    out = args.output or os.path.join(bag, 'wellclear_video.mp4')
    result = make_video(bag, os.path.normpath(args.frames) if args.frames else None, out,
                        args.refresh, args.fps)
    print(f'wrote {out} ({result["view"]}): {result["track"]} seed {result["seed"]}, '
          f'{result["frames"]} frames, '
          f'{result["size"][0]}x{result["size"][1]} at {result["fps"]:.1f} fps '
          f'({result["seconds"]:.0f} s, {os.path.getsize(out) / 1e6:.1f} MB); closest '
          f'{result["closest"]:.2f}x the well-clear volume, inside it for '
          f'{result["inside_s"]:.1f} s')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
