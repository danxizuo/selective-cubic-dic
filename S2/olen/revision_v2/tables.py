"""生成修订版 v2 的中英文三线表（正文 6 张主表 T1–T6 + 补充材料 9 张表 S1–S9，全部基于已有归档数值结果）。"""
from copy import deepcopy
from ..common import CACHE, json, read, np
from ..zh.tables import TABLES as zh_tables

SRC_TABLES = json.loads((CACHE / 'tables.json').read_text('utf8'))
# Remaining 9 supporting tables in Supplementary Material S1:
# S1: precision parity, S2: noise levels 1 vs 4, S3: full equal-count ranking (S6),
# S4: Sample 16 translation stage (S12), S5: AA5086 20 px gauges (S20),
# S6: AA5086 three-frame closure (T3), S7: CLOVER frame 70 (S14),
# S8: 5-image GPU/CPU precision timing (T4), S9: 5-image high-order timing (S18)
S_KEYS = ['S1', 'S3', 'S6', 'S12', 'S20', 'T3', 'S14', 'T4', 'S18']
TMP = CACHE / 'revision_v2'


def _bold_min_cols(rows, col_range):
    bold = []
    for r_idx, row in enumerate(rows):
        vals = [float(row[c].replace('−', '-').replace('*', '')) for c in col_range]
        best = min(vals)
        for c in col_range:
            if float(row[c].replace('−', '-').replace('*', '')) == best:
                bold.append([r_idx, c])
    return bold


def table_t1(src, zh):
    """Table 1: Primary 640-pair controlled synthetic suite across 10 fields."""
    base = src['T1']
    take = [0, 1, 2, 3, 4, 7, 8, 9, 10]
    rows = [[row[i] for i in take] for row in base['body']]
    bold_cells = _bold_min_cols(rows, range(1, 7))
    caption = (
        '不同变形场的轴向应变平均 RMSE（με）与三次拟合点占比' if zh else
        'Mean axial strain RMSE (με) and fraction of grid points selected for cubic residual fitting.'
    )
    header = (
        ['变形场', '仿射', '位移平面', 'Q–CD', '三次迭代', '网格修正', '选择性拟合', '全场拟合', '占比 (%)'] if zh else
        ['Field', 'Affine', 'Plane', 'Q–CD', 'Cubic IC', 'Grid', 'Selective', 'Dense', 'Fit (%)']
    )
    note = (
        '每行取 64 对可控仿真图像在 551 个共同内部测点上的均值。角度表示变形带法向与测量轴的夹角。'
        '粗体标出每行除全场拟合外误差最低的方法。占比列为选择性拟合法在全部 651 个测点中的实际拟合比例。'
        if zh else
        'Each row averages 64 controlled image pairs evaluated on 551 common interior nodes. Angles denote the band normal relative to the measurement axis. '
        'Bold entries indicate the lowest RMSE among non-dense methods in each row. Fit reports the actual fraction of all 651 grid nodes fitted by Selective.'
    )
    return dict(
        caption=caption, head=header, body=rows, bold_cells=bold_cells, note=note,
        size=9.2, weights=[2.5, 1.4, 1.5, 1.5, 1.6, 1.5, 1.7, 1.5, 1.4] if zh else [2.6, 1.4, 1.4, 1.5, 1.6, 1.4, 1.7, 1.4, 1.3],
    )


def table_t2(src, zh):
    """Table 2: Wider displacement gauges and AAR (Hu et al. [17]) on 375 shared interior nodes (formerly S3)."""
    item = deepcopy(src['T2'])
    item['bold_cells'] = _bold_min_cols(item['body'], range(1, len(item['head'])))
    if zh:
        item['caption'] = '不同子区尺寸及位移求导方法在 375 个共同内部测点上的轴向应变平均 RMSE（με）'
        item['note'] += ' 粗体标出每行误差最低的方法。'
    else:
        item['caption'] = 'Mean axial strain RMSE (με) on a shared interior of 375 nodes across subset sizes, displacement gauges and AAR.'
        item['note'] += ' Bold entries mark the lowest RMSE in each row.'
    return item


def table_t3(src, zh):
    """Table 3: Subset radius R and grid spacing h scale study (formerly S4)."""
    item = deepcopy(src['S5'])
    if zh:
        item['caption'] = '不同子区半径与网格间距组合下选择性拟合的轴向应变平均 RMSE（με）'
    else:
        item['caption'] = 'Selective axial strain RMSE (με) across subset radii and grid spacings at 54 matched locations and on each full interior.'
    return item


def table_t4(src, zh):
    """Table 4: Single-change formulation and parameter ablation (formerly S5)."""
    item = deepcopy(src['S7'])
    if zh:
        item['caption'] = '20% 上限下选择性估计算子的单项改动消融试验平均 RMSE（με）'
        item['note'] = (
            '各行相对首行仅改变一项设置。中心比值只决定能否参与三次拟合。正权重置 1 指排序前将正权重统一改为 1。换用仿射斜率作为基础值时保留修正权重。'
        )
    else:
        item['caption'] = 'Single-change ablation of the selective estimator at a 20% cap (mean RMSE in με).'
        item['note'] = (
            'Each variant changes one setting relative to the first row. The centre ratio affects eligibility only. '
            'Unit positive weight sets every positive weight to one before ranking. Affine base replaces the blend by the direct slope.'
        )
    return item


def table_t5(src, zh):
    """Table 5: DIC Challenge 1.0 Sample 14 (L1–L5) and Sample 15 (K50–K400) profiles (formerly S7)."""
    item = deepcopy(src['S11'])
    # Columns: Case, Nodes, Fits, Affine(3), Plane(4), Selective(5), Q-CD(6), Cubic IC(7), Grid(8), Dense(9)
    item['bold_cells'] = _bold_min_cols(item['body'], range(3, 9))
    if zh:
        item['caption'] = '20% 上限下 DIC Challenge 1.0 样例 14 与样例 15 的轴向应变 RMSE（με）'
        item['note'] += ' 三次迭代指三次多项式迭代配准。粗体标出每行除全场拟合外误差最低的方法。'
    else:
        item['caption'] = 'Axial strain RMSE (με) on DIC Challenge 1.0 Sample 14 (L1–L5) and Sample 15 (K50–K400) at a 20% cap.'
        item['note'] += ' Cubic IC denotes iterative cubic registration. Bold entries indicate the lowest RMSE among non-dense methods in each row.'
    return item


def table_t6(zh):
    """Table 6: Star 6 amplitude recovery and GPU/CPU processing time (formerly T2)."""
    wave = read('wave.csv')
    w6 = [r for r in wave if r['case'] == 'Star6_deformed' and 40.0 <= float(r['wavelength']) < 80.0]

    def med_amp(m):
        return float(np.median([float(r['ratio']) for r in w6 if r['method'] == m])) * 100.0

    trows = read('time_Star6_deformed.csv')

    def med_time(m, col):
        return float(np.median([float(r[col]) for r in trows if r['method'] == m]))

    tsum = {r['method']: r for r in read('timing_summary.csv') if r['case'] == 'Star6_deformed'}

    specs = [
        ('A', 'A', '仿射法（GPU FP64）' if zh else 'Affine (GPU FP64)', False),
        ('field', 'field', '网格修正（GPU FP64）' if zh else 'Grid (GPU FP64)', False),
        ('Q-CD', 'Q', 'Q–CD（Q31，GPU FP64）' if zh else 'Q–CD (Q31, GPU FP64)', False),
        ('C-iter', 'C-iter', '三次迭代（GPU FP64）' if zh else 'Cubic IC (GPU FP64)', False),
        ('dense', 'dense', '全场拟合（GPU FP64）' if zh else 'Dense (GPU FP64)', False),
        ('proposed', 'proposed', '选择性拟合（GPU FP64）' if zh else 'Selective (GPU FP64)', True),
        ('proposed', 'mixed', '选择性拟合（GPU 混合）' if zh else 'Selective (GPU Mixed)', True),
        ('proposed', 'CPU', '选择性拟合（24 线程 CPU）' if zh else 'Selective (24-thr CPU)', False),
    ]
    rows, bold_cells = [], []
    for r_idx, (wkey, tkey, label, highlight) in enumerate(specs):
        amp = med_amp(wkey)
        comp = med_time(tkey, 'compute_ms')
        wall = med_time(tkey, 'total_ms')
        fits_raw = int(float(tsum[tkey]['selected'])) if tkey in tsum and tsum[tkey]['selected'] else 0
        if tkey in ('A', 'field', 'Q', 'C-iter'):
            fits_str = '—' if tkey in ('Q', 'C-iter') else '0'
        else:
            fits_str = f'{fits_raw:,}'
        amp_str = f'{amp:.2f}*' if tkey == 'mixed' else f'{amp:.2f}'
        rows.append([label, fits_str, amp_str, f'{comp:.2f}', f'{wall:.2f}'])
        if highlight:
            for c in range(5):
                bold_cells.append([r_idx, c])

    assert rows[5][1:] == ['3,371', '97.52', '52.24', '54.98']
    assert rows[4][1:] == ['16,856', '97.52', '75.00', '77.72']
    assert rows[6][1:] == ['3,371', '97.52*', '23.79', '25.76']

    caption = (
        'Star 6 图像共 16,856 个测点上的幅值恢复与计算耗时' if zh else
        'Amplitude recovery and processing time on the Star 6 image across 16,856 grid points.'
    )
    head = (
        ['方法与精度', '三次拟合点数', '幅值响应 (%)', '设备计算 (ms)', '整帧耗时 (ms)'] if zh else
        ['Method', 'Cubic fits', 'Amplitude (%)', 'Compute (ms)', 'Frame time (ms)']
    )
    note = (
        '幅值响应取 40–80 px 波长段共 55 列幅值比的中位数。耗时取 RTX 4080 上 30 轮随机顺序试验的中位数，最后一行对应 24 线程 Core i9-13900K；整帧耗时包含转换、初始化与双向数据传输。'
        'Q–CD 耗时对应 Q31 二阶配准，后续差分开销可忽略。* 混合精度将图像与插值设为 FP32 而累加与矩阵求解保留 FP64，在表 S1 涵盖 140,751 点的 27 对公开图像上与 FP64 的均方根差仅为 0.028 με 且选点完全一致。'
        if zh else
        'Amplitude is the median harmonic response over the 55 columns spanning wavelengths of 40–80 px. Times are medians of 30 randomized trials on an RTX 4080, except the final row on 24 OpenMP threads of a Core i9-13900K; frame time includes conversion, initialization and host–device transfers. '
        'Q–CD timing covers Q31 registration, with negligible post-differentiation cost. * Mixed precision uses binary32 image storage and interpolation with binary64 accumulation and solves, matching FP64 to 0.028 με RMS with zero selection differences across all 27 public image pairs covering 140,751 points in Table S1.'
    )
    return dict(
        caption=caption, head=head, body=rows, bold_cells=bold_cells, note=note,
        size=9.6, weights=[4.2, 2.3, 2.4, 2.5, 2.6] if zh else [4.1, 2.2, 2.5, 2.5, 2.7],
    )


def make(zh):
    src = zh_tables if zh else SRC_TABLES
    data = {
        'T1': table_t1(src, zh),
        'T2': table_t2(src, zh),
        'T3': table_t3(src, zh),
        'T4': table_t4(src, zh),
        'T5': table_t5(src, zh),
        'T6': table_t6(zh),
    }
    for i, key in enumerate(S_KEYS, 1):
        item = deepcopy(src[key])
        if key == 'T3':
            item['note'] = (
                '受影响点在式（S11）的计算中至少用到 1 个三次拟合值。观测数为测点和窗口的有效组合数。增大数为选择性拟合的均方根高于网格修正法的窗口数，比较容差为 0.000001 με。mac02 有 3 个窗口缺少共同测点。'
                if zh else
                'Affected points use a residual fit in Eq. (S11). Observations count point–window pairs. Rises count windows with higher RMS for Selective than Grid at a tolerance of 0.000001 με. Three mac02 windows lacked common points.'
            )
        if key == 'S14' and not zh:
            item['note'] = item['note'].replace(
                'The expensive set for Selective is empty on this frame.',
                'Selective made no cubic fits on this frame.'
            )
        if key == 'S6' and zh:
            item['head'] = [h.replace('式（11）', '式（6）') for h in item['head']]
        if key == 'S6' and not zh:
            item['head'] = [h.replace('Eq. (11)', 'Eq. (6)') for h in item['head']]
        if key == 'S20' and not zh:
            item['caption'] = 'Pooled RMS disagreement for 20 px gauges in the AA5086 sequences (με).'
        data['S' + str(i)] = item
    return data


if __name__ == '__main__':
    for zh, lang in [(False, 'en'), (True, 'zh')]:
        target = TMP / lang
        target.mkdir(parents=True, exist_ok=True)
        d = make(zh)
        (target / 'tables.json').write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding='utf8')
        print(lang, len(d), 'tables')
