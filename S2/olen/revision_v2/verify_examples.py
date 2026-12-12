"""核验正文与补充材料中的解析恒等式、采样点理论中心差分、Star 6 拟合统计与核心算例。"""
import sys
import numpy as np
import pandas as pd
from ..common import OUT


def check_analytic():
    """不依赖 CUDA，核验式 (8)、式 (S6) 归一化因子、图 3d 采样点理论曲线及 Star 6 统计分母。"""
    from ..scenes import grid
    from ..width import ANGLES, WIDTHS, normal, deform, XC, YC, BASELINE, PEAK

    # 1. Eq. (8) exact centre-line identity
    errors = []
    for angle in ANGLES:
        c, s = normal(angle)
        for width in WIDTHS:
            h = 10.0
            du = deform(XC + h, YC, c, s, 0.0, width)[0] - deform(XC - h, YC, c, s, 0.0, width)[0]
            z = h * c / width
            errors.append(abs((du / (2.0 * h) - BASELINE) / PEAK - np.tanh(z) / z))
    assert len(errors) == 24 and max(errors) < 1e-12
    print('Eq. (8) maximum identity error:', max(errors))

    # 2. Eq. (S6) normalization factor mu_2
    R = 15
    v = np.arange(-R, R + 1, dtype=float)
    mu2 = np.mean(v ** 2)
    x2, y2 = np.meshgrid(v, v)
    lw_limit = None
    for wx, wy in [(1e-4, 0.0), (0.05, 0.0), (0.05, 0.03), (0.12, 0.08)]:
        a_num = np.mean((x2 / mu2) * np.sin(wx * x2 + wy * y2) / wx)
        dp = -np.mean(v * np.sin(wx * v))
        dy = np.mean(np.cos(wy * v))
        h_a = -dp * dy / (mu2 * wx)
        assert abs(a_num - h_a) < 1e-12
        if lw_limit is None:
            lw_limit = h_a
    assert abs(lw_limit - 1.0) < 1e-6
    print('Eq. (S6) normalization verified (R=15, mu_2=%.1f, long-wave limit=%.6f)' % (mu2, lw_limit))

    # 3. Fig. 3d sampled-grid analytic centred-difference response at 0 deg, FWHM 5.3 px
    w = pd.read_csv(OUT / 'width.csv')
    ws = pd.read_csv(OUT / 'width_summary.csv')
    offsets = w[['seed', 'offset']].drop_duplicates().sort_values('seed')['offset'].to_numpy()
    gx, gy = grid()
    inter = (gx > gx.min()) & (gx < gx.max()) & (gy > gy.min()) & (gy < gy.max())
    c0, s0 = normal(0)
    vals = []
    for off in offsets:
        d = (gx - XC) * c0 + (gy - YC) * s0 - off
        ds = d[inter & (np.abs(d) <= 5.0)]
        t_sum = np.sum(1.0 / np.cosh(ds / 3.0) ** 2)
        cd_sum = np.sum((3.0 / (20.0 * c0)) * (np.tanh((ds + 10.0 * c0) / 3.0) - np.tanh((ds - 10.0 * c0) / 3.0)))
        vals.append(cd_sum / t_sum * 100.0)
    eq8_0_3 = np.tanh(10.0 / 3.0) / (10.0 / 3.0) * 100.0
    samp_0_3 = float(np.mean(vals))
    qcd_0_3 = float(ws[(ws.angle == 0) & (ws.width == 3) & (ws.metric == 'response') & (ws.method == 'Q-CD')]['mean'].iloc[0] * 100.0)
    assert abs(eq8_0_3 - 29.92) < 0.05 and abs(samp_0_3 - 69.93) < 0.05 and abs(qcd_0_3 - 66.82) < 0.05
    print(f'Fig. 3d (0 deg, FWHM 5.3 px): Eq.(8)={eq8_0_3:.1f}%, Sampled CD={samp_0_3:.1f}%, Q-CD={qcd_0_3:.1f}%')

    # 4. Star 6 40-80 px coverage vs share of all cubic fits
    wave = pd.read_csv(OUT / 'wave.csv')
    w6 = wave[(wave.case == 'Star6_deformed') & (wave.method == 'proposed')]
    tot_nodes = len(w6) * 43
    tot_fits = int(w6['picked'].sum())
    band = w6[(w6.wavelength >= 40) & (w6.wavelength < 80)]
    band_nodes = len(band) * 43
    band_fits = int(band['picked'].sum())
    assert tot_nodes == 16856 and tot_fits == 3371 and band_nodes == 2365 and band_fits == 2245
    print(f'Star 6 40-80 px: coverage={band_fits/band_nodes*100:.1f}%, grid share={band_nodes/tot_nodes*100:.1f}%, fit share={band_fits/tot_fits*100:.1f}%')


def check_star():
    from ..tracker import Tracker
    from ..latency import Case

    case = 'Star6_deformed'
    s = Case(case)
    times = pd.read_csv(OUT / 'timing_summary.csv')
    times = times[times.case == case].set_index('method')
    target = s.convert(s.g, 'double')
    ref = s.convert(s.f, 'double')
    data = pd.read_csv(OUT / 'wave.csv')
    data = data[data.case == case]
    x, y = s.x, s.y
    cols = np.unique(y)
    wavelength = 10 + (300 - 10) * (cols + 1) / 4000
    interval = (wavelength >= 40) & (wavelength < 80)
    print('All columns', len(cols), '40-80', sum(interval), 'points', len(x))
    for method, mode in [('A', 'affine'), ('field', 'field'), ('proposed', 'selected'), ('dense', 'dense')]:
        with Tracker(ref, x, y, mode, r=15, precision='double') as tr:
            a = tr.frame(target, s.initial(), cap=0.20, keep=True)
        assert not a['status'].any()
        val = a['e'] if mode == 'affine' else a['out']
        ratios = []
        for col, L in zip(cols, wavelength, strict=True):
            use = y == col
            arg = 2 * np.pi * x[use] / L
            mat = np.stack((np.ones_like(arg), np.cos(arg), np.sin(arg)), axis=1)
            sol = np.linalg.lstsq(mat, val[use], rcond=None)[0]
            ratios.append(np.hypot(*sol[1:]) / 0.05 if L >= 40 else np.nan)
        table = data[data.method == method].sort_values('col')
        np.testing.assert_allclose(table.ratio, ratios, rtol=0, atol=3e-10, equal_nan=True)
        count = int(a['selected'].sum())
        assert count == times.loc[method, 'selected']
        hits = a['selected'][np.isin(y, cols[interval])].sum()
        if method == 'proposed':
            assert hits == 2245 and count == 3371
        print(method, 'fit count', count, 'in 40-80', hits, 'median response %', round(np.median(np.array(ratios)[interval]) * 100, 4), 'wall ms', times.loc[method, 'total_ms'])
    print('Time saving vs dense, %', 100 * (1 - times.loc['proposed', 'total_ms'] / times.loc['dense', 'total_ms']))


def check_band():
    from ..tracker import Tracker
    from ..collect import image_pairs
    from ..scenes import grid, motion

    data = pd.read_csv(OUT / 'controlled.csv')
    data = data.query("scope=='common' and case=='band0'")
    actual = []
    x, y = grid(10)
    use = (x > min(x)) & (x < max(x)) & (y > min(y)) & (y < max(y))
    for seed in range(31001, 31033):
        for name, noise, k, phase, blur, f, g in image_pairs(seed):
            if name != 'band0':
                continue
            e = motion(x, y, name, phase)[2]
            for method, mode in [('field', 'field'), ('proposed', 'selected'), ('dense', 'dense')]:
                with Tracker(f / 255.0, x, y, mode, r=15, precision='double') as tr:
                    a = tr.frame(g / 255.0, np.zeros((len(x), 2)), cap=0.20, keep=True)
                assert not a['status'].any()
                rmse = np.sqrt(np.mean((a['out'][use] - e[use]) ** 2)) * 1e6
                old = data[(data.seed == seed) & (data.noise == noise) & (data.method == method)].iloc[0]
                np.testing.assert_allclose(rmse, old.rmse, rtol=0, atol=1e-6)
                actual.append(dict(method=method, rmse=rmse, selected=int(a['selected'].sum())))
    t = pd.DataFrame(actual).groupby('method').agg({'rmse': 'mean', 'selected': 'sum'})
    assert len(actual) == 192
    print(t)
    print('band normal 0 deg, % selected', t.loc['proposed', 'selected'] / 64 / len(x) * 100,
          'RMSE reduction vs Grid, %', 100 * (1 - t.loc['proposed', 'rmse'] / t.loc['field', 'rmse']))


if __name__ == '__main__':
    check_analytic()
    if '--analytic' not in sys.argv:
        check_star()
        check_band()
