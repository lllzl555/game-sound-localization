"""Export a static scientific figure for the recent-direction replay study."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--stem', default='independent_fade_and_accumulation')
    args = parser.parse_args()
    load = lambda name: json.loads((args.study / name).read_text(encoding='utf-8'))
    ideal = load('ideal_controls.json')
    real = next(r for r in load('rendered_samples.json')
                if r['session'] == '20261207_175024_1e9386' and r['method'] == 'current_singletons_history_pair')
    t = np.array([r['time_ns'] for r in real['samples']]) / 1e9
    count = np.array([r['recent_direction_count'] for r in real['samples']])
    angles = sorted({m['azimuth_deg'] for r in real['samples'] for m in r['markers']})
    heat = np.zeros((len(angles), len(t)))
    for j, r in enumerate(real['samples']):
        for m in r['markers']:
            heat[angles.index(m['azimuth_deg']), j] = m['strength']
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(3, 1, figsize=(10, 8.6), gridspec_kw={'height_ratios': [1, 1, 1.2]}, layout='constrained')
    ts = np.array([r['time_ns'] for r in ideal['samples']]) / 1e9
    for angle, label in [(-45, 'A continues until 1.6 s'), (45, 'B stops at 0.6 s')]:
        strength = [next((m['strength'] for m in r['markers'] if m['azimuth_deg'] == angle), 0)
                    for r in ideal['samples']]
        axes[0].plot(ts, strength, label=label, lw=2)
    axes[0].axvline(1.25, ls=':', color='#c97b24', label='B expires at 1.25 s')
    axes[0].axvline(2.25, ls=':', color='#286c9e', label='A expires at 2.25 s')
    axes[0].set(xlim=(0, 2.6), ylim=(0, 1.08), ylabel='Marker strength',
                xlabel='Ideal evidence / display time (s)', title='A. Independent fade with ideal current-direction evidence')
    axes[0].legend(loc='lower left', ncol=2, fontsize=8, framealpha=.9)
    decisions = real['decisions']
    event_t = np.array([r['arrival_ns'] for r in decisions]) / 1e9
    estimated = [r['input_source_count'] if r.get('gate_active', True) else np.nan for r in decisions]
    axes[1].step(event_t, estimated, where='post', label='Latest current estimate (0-2)', lw=1.5, color='#236eae')
    axes[1].step(t, count, where='post', label='Recent directions, no association', lw=1.5, color='#bb462c')
    axes[1].fill_between(t, 2, count, where=count > 2, step='post', color='#bb462c', alpha=.12)
    for r in decisions:
        if not r.get('gate_active', True):
            end = r['evidence_end_ns'] / 1e9
            axes[1].axvspan(max(0, end - .2), end, color='gray', alpha=.08, lw=0)
    axes[1].set(xlim=(0, t[-1]), ylim=(-.1, max(count) + .5), yticks=range(max(count) + 1),
                ylabel='Count (not accuracy)', xlabel='Recording time (s)',
                title='B. Previously opened +/-45 degree gun pair: cached primary policy')
    axes[1].legend(loc='upper left', fontsize=8)
    mesh = axes[2].pcolormesh(t, np.arange(len(angles)), heat, shading='nearest', vmin=0, vmax=1, cmap='Blues')
    axes[2].set(xlim=(0, t[-1]), yticks=np.arange(len(angles)), yticklabels=[f'{a:+g}' for a in angles],
                ylabel='Recent direction (deg)', xlabel='Recording time (s)',
                title='C. Per-direction freshness; prediction angle changes leave multiple fading directions')
    fig.colorbar(mesh, ax=axes[2], label='Marker strength', fraction=.025, pad=.02)
    fig.suptitle('Offline lifecycle controls and marker accumulation', fontsize=14)
    fig.text(.5, -.012, '20 ms display samples; ideal zero inference delay; no per-window source/shot truth and no live GUI test.',
             ha='center', fontsize=8, color='#555555')
    for extension in ['png', 'svg']:
        path = args.study / f'{args.stem}.{extension}'
        if path.exists():
            raise FileExistsError(path)
        fig.savefig(path, dpi=170, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
