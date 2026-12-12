"""Rebuild the English tables and figures using the archived numerical records."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

from ..common import CACHE, PAPER
from ..revision_v2 import figures as f
from ..revision_v4.figures import TAGS, relabel

DEST = PAPER.parent / 'OLEN_submission_v4'
TEMP = CACHE / 'submission_v4'


def graphical_abstract():
    fig = f.plt.figure(figsize=(9.2, 3.64))
    left = fig.add_axes((.080, .180, .402, .605))
    right = fig.add_axes((.640, .180, .250, .605))
    fig.text(.281, .948, 'Axial strain across a 0° band', fontsize=14, weight='bold', ha='center')
    fig.text(.763, .948, 'Cubic residual fitting on Star 6', fontsize=14, weight='bold', ha='center')
    fig.text(.281, .862, 'Mean profile over 64 synthetic image pairs', ha='center', fontsize=11)
    fig.text(.763, .862, 'Double-precision GPU calculations', ha='center', fontsize=11)
    for ax in (left, right):
        ax.tick_params(direction='out', top=False, right=False, labelsize=10.5, pad=4)
        ax.spines[['top', 'right']].set_visible(False)
    t = f.p.df('band_profiles')
    z = t[t.case == 'band0'].groupby('center')[['x', 'truth', 'A', 'field', 'proposed']].mean().sort_values('x')
    for key, style in [('truth', '-'), ('A', ':'), ('field', '--'), ('proposed', '-')]:
        f.mline(left, z.x, z[key] * 100, key, ls=style, label={'field': 'Grid only', 'proposed': 'Selective fit'}.get(key, f.METHOD_LABEL[key]), lw=2 if key == 'proposed' else 1.55)
    left.set(xlim=(-36, 36), ylim=(0, 7.05), xticks=[-30, -15, 0, 15, 30], yticks=[0, 2, 4, 6])
    left.set_ylabel('Axial strain (%)', fontsize=11.5)
    left.set_xlabel('Distance from band centre (px)', fontsize=11.5, labelpad=5)
    left.legend(loc='upper right', frameon=False, handlelength=1.5, handletextpad=.5, fontsize=10, borderaxespad=0)
    left.grid(axis='y', color='#d9dfe4', linewidth=.55, linestyle='-')

    w = f.p.df('wave')
    w = w[(w.case == 'Star6_deformed') & (w.wavelength >= 40) & (w.wavelength < 80)]
    amp = 100 * w.groupby('method')['ratio'].median()
    times = f.p.df('time_Star6_deformed').groupby('method')['total_ms'].median()
    methods = ['field', 'proposed', 'dense']
    right.set(ylim=(-.48, 2.72), xlim=(0, 83), xticks=[0, 20, 40, 60, 80], yticks=[2, 1, 0],
              yticklabels=['Grid only', 'Selective fit', 'Full-grid fit'])
    right.tick_params(axis='y', length=0, labelsize=11.5)
    right.set_xlabel('Median GPU frame time (ms)', fontsize=11.5, labelpad=5)
    right.grid(axis='x', color='#d9dfe4', linewidth=.55, linestyle='-')
    for i, k in enumerate(methods):
        right.barh(2 - i, times[k], height=.49, color=f.METHOD_COLOR[k])
        right.text(times[k]-2, 2-i, f'{times[k]:.1f}', color='white', fontsize=11.5, weight='bold',
                   ha='right', va='center')
        right.text(98, 2-i, f'{amp[k]:.1f}%', color=f.METHOD_COLOR[k], fontsize=12.5, weight='bold',
                   ha='center', va='center', clip_on=False)
    right.text(98, 2.36, 'Amplitude\nrecovered\n40–80 px', ha='center', va='bottom', fontsize=10.0,
               linespacing=1.0, clip_on=False)
    return fig


def tables():
    from ..revision_v2.tables import make
    labels = Path(__file__).with_name('labels.json')
    if not labels.is_file():
        labels = TEMP / 'labels.json'
    values = make(False)
    for key, value in json.loads(labels.read_text('utf8')).items():
        values[key].update(value)
    TEMP.mkdir(parents=True, exist_ok=True)
    (TEMP / 'tables.json').write_text(json.dumps(values, ensure_ascii=False, indent=2), 'utf8')
    print(len(values), 'tables written to', TEMP / 'tables.json')


def figures(with_images):
    names = [f'Fig{i:02}' for i in range(1, 9 if with_images else 4)] + ['FigS1']
    drawing = {k.lower(): relabel(getattr(f, k.lower())) for k in TAGS}
    with patch.multiple(f, DEST=DEST, TMP=TEMP, LANG={'en': '.'}, REQUIRE_RAW=True,
                        graphical_abstract=graphical_abstract, **drawing):
        f.build('en', names)
        with patch.object(f, 'DEST', TEMP):
            f.build('en', ['abstract'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument('--with-images', action='store_true', help='Include Figs. 4–8 using the original image files.')
    flags.add_argument('--tables-only', action='store_true', help='Skip all figures.')
    args = parser.parse_args()
    tables()
    if not args.tables_only:
        figures(args.with_images)
