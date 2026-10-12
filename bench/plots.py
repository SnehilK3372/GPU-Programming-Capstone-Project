"""Render the README charts from results/*.csv, in a light and a dark variant.

    python bench/plots.py
"""
import csv
import json
import math
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, 'results')
IMG = os.path.join(ROOT, 'docs', 'img')

# Categorical slots in fixed order (light, dark), plus chart chrome.
THEMES = {
    'light': dict(surface='#fcfcfb', ink='#0b0b0b', ink2='#52514e', muted='#898781',
                  grid='#e1e0d9', axis='#c3c2b7',
                  series=['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300']),
    'dark': dict(surface='#1a1a19', ink='#ffffff', ink2='#c3c2b7', muted='#898781',
                 grid='#2c2c2a', axis='#383835',
                 series=['#3987e5', '#d95926', '#199e70', '#c98500', '#d55181', '#008300']),
}


def read_csv(name):
    with open(os.path.join(RESULTS, name)) as f:
        return list(csv.DictReader(f))


def num(v):
    try:
        x = float(v)
        return None if math.isnan(x) else x
    except (TypeError, ValueError):
        return None


def setup(ax, fig, t, title, subtitle):
    fig.patch.set_facecolor(t['surface'])
    ax.set_facecolor(t['surface'])
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(t['axis'])
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=t['muted'], labelcolor=t['ink2'], labelsize=9, length=3, width=0.8)
    ax.grid(True, which='major', color=t['grid'], linewidth=0.8)
    ax.set_axisbelow(True)
    fig.text(0.015, 0.965, title, color=t['ink'], fontsize=13, fontweight='bold', va='top')
    fig.text(0.015, 0.905, subtitle, color=t['ink2'], fontsize=9.5, va='top')


def pow2_axis(axis, values):
    axis.set_major_locator(FixedLocator(values))
    axis.set_minor_locator(NullLocator())
    axis.set_major_formatter(FuncFormatter(lambda v, _: f'{int(v):,}'))


def ms_formatter(v, _):
    if v >= 1:
        return f'{v:g} ms'
    return f'{v * 1e3:g} µs'


def line_chart(name, title, subtitle, xlabel, series, xticks, annotate=None, label_shift=None):
    """series: [(label, xs, ys)] in fixed slot order. Endpoints are direct-labelled."""
    label_shift = label_shift or {}
    for mode, t in THEMES.items():
        fig, ax = plt.subplots(figsize=(9, 5.4), dpi=150)
        fig.subplots_adjust(left=0.1, right=0.8, top=0.74, bottom=0.12)
        setup(ax, fig, t, title, subtitle)
        ax.set_xscale('log', base=2)
        ax.set_yscale('log')
        for i, (label, xs, ys) in enumerate(series):
            pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
            px, py = zip(*pts)
            c = t['series'][i]
            ax.plot(px, py, color=c, lw=2, marker='o', ms=4.5, mec=t['surface'], mew=1.2, label=label,
                    solid_capstyle='round', zorder=3)
            dy = label_shift.get(label, 1.0)
            ax.annotate(label, (px[-1], py[-1] * dy), xytext=(8, 0), textcoords='offset points',
                        color=t['ink2'], fontsize=9, va='center', annotation_clip=False)
        pow2_axis(ax.xaxis, xticks)
        ax.yaxis.set_major_formatter(FuncFormatter(ms_formatter))
        ax.set_xlabel(xlabel, color=t['ink2'], fontsize=9.5)
        for x, text in (annotate or []):
            ax.axvline(x, color=t['muted'], lw=0.8, zorder=1)
            ax.annotate(text, (x, 1), xycoords=('data', 'axes fraction'), xytext=(4, -4),
                        textcoords='offset points', color=t['ink2'], fontsize=8.5, va='top')
        leg = fig.legend(loc='upper left', bbox_to_anchor=(0.09, 0.865), ncol=3, frameon=False,
                         fontsize=8.5, labelcolor=t['ink2'], columnspacing=1.6, handlelength=1.8)
        for h in leg.legend_handles:
            h.set_markersize(5)
        out = os.path.join(IMG, f"{name}{'' if mode == 'light' else '-dark'}.png")
        fig.savefig(out, facecolor=t['surface'])
        plt.close(fig)
        print('wrote', os.path.relpath(out, ROOT))


def bar_chart(name, title, subtitle, labels, values, unit='ms', note=None):
    """One series -> one colour. Bars are horizontal, labelled with their value."""
    for mode, t in THEMES.items():
        fig, ax = plt.subplots(figsize=(9, 0.55 * len(labels) + 1.9), dpi=150)
        fig.subplots_adjust(left=0.27, right=0.9, top=1 - 1.1 / (0.55 * len(labels) + 1.9), bottom=0.1)
        setup(ax, fig, t, title, subtitle)
        ax.grid(True, axis='x', color=t['grid'], linewidth=0.8)
        ax.grid(False, axis='y')
        y = list(range(len(labels)))[::-1]
        ax.barh(y, values, height=0.62, color=t['series'][0], zorder=3)
        ax.set_yticks(y, labels)
        ax.tick_params(axis='y', length=0)
        for yi, v in zip(y, values):
            ax.annotate(f'{v:.1f} {unit}', (v, yi), xytext=(5, 0), textcoords='offset points',
                        color=t['ink2'], fontsize=9, va='center')
        ax.set_xlim(0, max(values) * 1.15)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
        ax.set_xlabel(f'latency ({unit}, lower is better)', color=t['ink2'], fontsize=9.5)
        if note:
            fig.text(0.015, 0.02, note, color=t['muted'], fontsize=8)
        out = os.path.join(IMG, f"{name}{'' if mode == 'light' else '-dark'}.png")
        fig.savefig(out, facecolor=t['surface'])
        plt.close(fig)
        print('wrote', os.path.relpath(out, ROOT))


def plot_iou():
    rows = read_csv('iou_crossover.csv')
    with open(os.path.join(RESULTS, 'iou_crossover_meta.json')) as f:
        meta = json.load(f)
    n = [int(r['n']) for r in rows]
    col = lambda k: [num(r[k]) for r in rows]  # noqa: E731
    line_chart(
        'iou_crossover',
        'Pairwise IoU: where the GPU starts to win',
        f"N tracks x N detections, median latency incl. sync. {meta['gpu'].replace('NVIDIA GeForce ', '')} + "
        f"{meta['cpu'].split(' with ')[0]} (WSL2)",
        'N (= M) boxes',
        [('GPU, boxes resident', n, col('gpu_resident_ms')),
         ('CPU NumPy', n, col('cpu_numpy_ms')),
         ('GPU + H2D/D2H copies', n, col('gpu_roundtrip_ms')),
         ('GPU, original (N+M)² path', n, col('gpu_legacy_ms')),
         ('CPU Python loops (original)', n, col('cpu_loops_ms'))],
        xticks=[16, 64, 256, 1024, 4096],
        annotate=[(meta['crossover_resident_vs_numpy'], f"resident wins\nfrom N={meta['crossover_resident_vs_numpy']}"),
                  (meta['crossover_roundtrip_vs_numpy'], f"with copies,\nfrom N={meta['crossover_roundtrip_vs_numpy']}")],
        label_shift={'GPU + H2D/D2H copies': 0.8, 'GPU, original (N+M)² path': 1.25},
    )


def plot_nms():
    rows = read_csv('nms.csv')
    n = [int(r['n']) for r in rows]
    col = lambda k: [num(r[k]) for r in rows]  # noqa: E731
    line_chart(
        'nms',
        'NMS latency: bitmask kernel vs torchvision',
        'Clustered boxes (~8 candidates per object), IoU 0.5, identical kept sets. GTX 1650 / Ryzen 5 4600H',
        'candidate boxes',
        [('this repo (CUDA)', n, col('ours_ms')),
         ('torchvision (CUDA)', n, col('torchvision_gpu_ms')),
         ('torchvision (CPU)', n, col('torchvision_cpu_ms')),
         ('NumPy (CPU)', n, col('numpy_ms'))],
        xticks=[256, 1024, 4096, 16384],
        label_shift={'this repo (CUDA)': 0.85, 'torchvision (CUDA)': 1.15},
    )


def plot_detector():
    path = os.path.join(RESULTS, 'detector_backends.csv')
    if not os.path.exists(path):
        return
    rows = read_csv('detector_backends.csv')
    bar_chart(
        'detector_backends',
        'RetinaNet R50-FPN dense part: backend comparison',
        f"576x768 input, batch 1, median of CUDA-event timings. {rows[0].get('gpu', 'GTX 1650')}",
        [r['backend'] for r in rows], [float(r['dense_ms']) for r in rows],
    )


if __name__ == '__main__':
    os.makedirs(IMG, exist_ok=True)
    plot_iou()
    plot_nms()
    plot_detector()
