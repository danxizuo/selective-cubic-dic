"""按 Optics and Lasers in Engineering (OLEN) 期刊视觉规范绘制修订版 v2 的中英文插图（正文 8 图 + 补充图 S1 + 图文摘要），在相应试验图中直接呈现原始散斑/试件图像。"""
from pathlib import Path
from zipfile import ZipFile
import io
import re
import sys
import fitz
import numpy as np
from PIL import Image
from matplotlib import font_manager, ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Polygon, FancyArrowPatch
from matplotlib.text import Text
from mpl_toolkits.axes_grid1 import make_axes_locatable
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from .. import plots as p
from ..common import ROOT, CACHE, PAPER

plt = p.plt
DEST = PAPER.parent / 'OLEN_revision_v2'
TMP = CACHE / 'revision_v2'
LANG = {'en': 'English', 'zh': '中文'}
REQUIRE_RAW = False

# Classic OLEN / experimental mechanics high-contrast palette
C_BLK = '#111111'     # Target / Oracle / frames
C_RED = '#c62828'     # Proposed Selective (classic OLEN red solid)
C_GRN = '#00796b'     # Selective Mixed
C_BLU = '#1565c0'     # Grid (classic engineering blue)
C_GRY = '#59636e'     # Affine (neutral dark grey)
C_PLN = '#2e7d32'     # Plane (classic forest green)
C_PRP = '#6a1b9a'     # Q-CD (deep purple)
C_AMB = '#d97706'     # Cubic IC (ochre/amber)
C_NVY = '#1e293b'     # Dense (deep navy)
C_STR = '#5e4fa2'     # Strip (earlier rule)
C_CRV = '#1b7837'     # Curvature (earlier rule)

ANG_COLORS = {0: '#0b3c5d', 30: '#1f78b4', 60: '#b15928', 75: '#8c2d52'}
ANG_MARKERS = {0: 'o', 30: 's', 60: '^', 75: 'D'}
ANG_STYLES = {0: '-', 30: '--', 60: '-.', 75: ':'}

METHOD_COLOR = {
    'truth': C_BLK, 'A': C_GRY, 'A-V3': C_PLN, 'V3': C_PLN,
    'Q-CD': C_PRP, 'C-iter': C_AMB, 'field': C_BLU, 'proxy': C_BLU,
    'proposed': C_RED, 'selected': C_RED, 'dense': C_NVY,
    'previous': C_STR, 'curvature': C_CRV, 'mixed': C_GRN,
}
METHOD_DASH = {
    'truth': '-', 'A': '--', 'A-V3': ':', 'V3': ':',
    'Q-CD': (0, (3.0, 1.5)), 'C-iter': '-.', 'field': (0, (5.5, 2.0)),
    'proxy': (0, (5.5, 2.0)), 'proposed': '-', 'selected': '-',
    'dense': (0, (3.2, 1.2, 1.0, 1.2)), 'previous': ':', 'curvature': '--',
}
METHOD_LABEL = {
    'truth': 'Target', 'A': 'Affine', 'A-V3': 'Plane', 'V3': 'Plane',
    'Q-CD': 'Q–CD', 'C-iter': 'Cubic IC', 'field': 'Grid', 'proxy': 'Grid',
    'proposed': 'Selective', 'selected': 'Selective', 'dense': 'Dense',
    'previous': 'Strip', 'curvature': 'Curvature', 'mixed': 'Mixed',
}

ZH_MAP = {
    # Legends & methods
    'Target': '给定真值', 'Affine': '仿射法', 'Plane': '位移平面', 'Q–CD': 'Q–CD',
    'Cubic IC': '三次迭代', 'Grid': '网格修正', 'Selective': '选择性拟合',
    'Dense': '全场拟合', 'Strip': '条带筛选', 'Curvature': '曲率筛选',
    'Mixed': '混合精度', 'Random': '随机选点', 'Hessian': 'Hessian', 'Oracle': '理想排序',
    'Eq. (6)': '式 (6)', 'Fitted nodes': '拟合点占比', 'Fitted zone': '入选拟合区',
    'Affine (FP64)': '仿射法 (FP64)', 'Grid (FP64)': '网格修正 (FP64)',
    'Q31 (FP64)': 'Q31 二阶 (FP64)', 'Cubic IC (FP64)': '三次迭代 (FP64)',
    'Dense (FP64)': '全场拟合 (FP64)', 'Selective (FP64)': '选择性拟合 (FP64)',
    'Selective (Mixed)': '选择性拟合 (混合)', 'CPU 24-thr': '24 线程 CPU',
    'Selective (0°)': '选择性拟合 0°', 'Q–CD (0°)': 'Q–CD 0°',
    'Selective (75°)': '选择性拟合 75°', 'Q–CD (75°)': 'Q–CD 75°',
    'Sampled CD (0°)': '采样点理论差分 0°', 'Sampled CD (75°)': '采样点理论差分 75°',
    'Host & transfer': '主机与传输', 'Affine + spline': '仿射配准与样条',
    'Score & sort': '评分与排序', 'Cubic / high-order': '高阶与残差拟合',
    'Affine (σ = 1)': '仿射 (σ = 1)', 'Affine (σ = 4)': '仿射 (σ = 4)',
    'Selective (σ = 1)': '选择性 (σ = 1)', 'Selective (σ = 4)': '选择性 (σ = 4)',
    # Graphical abstract & Fig 1 block diagrams
    'Affine IC–GN': '仿射 IC–GN 配准',
    'All subsets': '全部子区',
    'Plane slope & 2D bias': '平面斜率与二维偏差',
    'Coherence & 2D bias': '相干平滑与偏差预测',
    'Grid update': '网格更新',
    'Nested cubic fit': '嵌套三次拟合',
    'Converged affine warp': '复用已收敛仿射映射',
    'No': '否', 'Yes': '是', 'Yes (≤20%)': '是 (≤20%)',
    '0° band profile (64 pairs)': '0° 变形带平均剖面（64 对）',
    'Star 6 amplitude vs. frame time': 'Star 6 幅值响应与整帧耗时',
    'GPU frame time (ms)': 'GPU 整帧耗时 (ms)',
    '40–80 px amplitude (%)': '40–80 px 幅值响应 (%)',
    '−29.3%': '−29.3%',
    'Selective\n(FP64)': '选择性\n(FP64)',
    'Selective\n(Mixed)': '选择性\n(混合)',
    # Fig 1
    'Synthetic speckle (seed 31001)': '合成散斑原图 (种子 31001)',
    'Affine |Affine − Target|': '仿射 |仿射 − 真值|',
    'Selective |Selective − Target|': '选择性 |选择性 − 真值|',
    'Absolute error (mε)': '绝对误差 (mε)',
    'Profile across the 30° band': '30° 变形带法向应变剖面',
    'Normal distance (px)': '法向距离 (px)', 'Axial strain (%)': '轴向应变 (%)',
    'RMSE = 3.23 mε': 'RMSE = 3.23 mε',
    'RMSE = 1.70 mε\n17.7%': 'RMSE = 1.70 mε\n17.7%',
    'ROI': '计算区', '30° band': '30° 带中心',
    # Fig 2
    '0° band mean profile': '0° 变形带平均剖面',
    'Error across image noise levels': '两档灰度噪声下的平均 RMSE',
    'Error versus fit budget': '误差随拟合比例上限的变化',
    'Ranking comparison at 20% cap': '20% 上限等点数排序对比',
    'Mean RMSE (mε)': '平均 RMSE (mε)', 'Mean RMSE (με)': '平均 RMSE (με)',
    'Fitted nodes (%)': '拟合点占比 (%)',
    'Maximum fitted fraction (%)': '拟合比例上限 (%)',
    'Uniform': '均匀场', 'Band 0°': '0° 带', 'Band 30°': '30° 带', 'Spot': '高斯斑', 'Step': '阶跃场',
    'Affine (0°)': '仿射 (0°)', 'Cubic IC (0°)': '三次迭代 (0°)',
    'Dense limits (dashed)': '虚线：全场拟合下界',
    # Fig 3
    'RMSE gain over Q–CD': '相对 Q–CD 的 RMSE 降幅',
    'RMSE gain over Grid': '相对网格修正的 RMSE 降幅',
    'Full-field RMSE at 0°': '0° 变形带全场 RMSE',
    'Central peak response at 0° and 75°': '0° 与 75° 中心峰值响应',
    'RMSE reduction (με)': 'RMSE 降幅 (με)',
    'Band FWHM (px)': '变形带半高全宽 (px)',
    'Central response (%)': '中心峰值响应 (%)',
    '↑ Selective better': '↑ 选择性拟合更优',
    '↓ Q–CD better': '↓ Q–CD 更优',
    # Fig 4 (DIC Challenge 1.0)
    'Sample 14 reference image': 'Sample 14 参考散斑原图',
    'Sample 15 reference image': 'Sample 15 参考散斑原图',
    'K250 profile at 20% cap': 'K250 应变剖面（20% 上限）',
    'K250 fit allocation at 2% cap': 'K250 逐行拟合点数（2% 上限）',
    'Reference row (px)': '参考图像行坐标 (px)', 'Fits per row': '每行拟合点数',
    'Column (px)': '列坐标 (px)', 'Row (px)': '行坐标 (px)',
    # Fig 5 (Star 6 + GPU)
    'Star 6 reference image (wavelength 10–300 px)': 'Star 6 参考散斑原图（波长 10–300 px）',
    'Star 6 fit allocation': 'Star 6 拟合点分布',
    'Star 6 amplitude recovery': 'Star 6 幅值响应',
    'Star 6 frame-time breakdown': 'Star 6 整帧分阶段耗时',
    'Wall time across five public images': '5 组公开图像相对整帧耗时',
    'Wavelength (px)': '波长 (px)', 'Amplitude (%)': '幅值响应 (%)',
    'Frame time (ms)': '整帧耗时 (ms)',
    'Wall time relative to Affine': '整帧耗时 / 仿射法耗时',
    '<40 px aliasing': '<40 px 混叠区',
    '40–80 px:\n94.9% of nodes\n(66.6% of fits)': '40–80 px:\n94.9% 节点入选\n(占总拟合 66.6%)',
    '40–80 px': '40–80 px',
    # Fig 6 (Sample 16 + 420-pair hybrid)
    'Sample 16 translation-stage image': 'Sample 16 实拍平移散斑原图',
    'Null translation apparent strain': '实拍平移零应变误差',
    'Commanded translation (px)': '位移台平移量 (px)',
    'Apparent RMSE (με)': '表观应变 RMSE (με)',
    'Band normal at 0°': '变形带法向角 0°',
    'Band normal at 30°': '变形带法向角 30°',
    'Band normal at 60°': '变形带法向角 60°',
    'Cubic fit fraction': '三次拟合点占比',
    'Imposed peak magnitude (%)': '叠加应变峰值 (%)',
    # Fig 7 (AA5086)
    'AA5086 mac01 specimen (frame 120)': 'AA5086 mac01 拉伸试件原图（第 120 帧）',
    'Selective axial strain in ROI': 'ROI 内选择性拟合轴向应变场',
    'PLC band profile at y = 340 px': 'PLC 变形带一维剖面 (y = 340 px)',
    'Affected 20 px gauge agreement': '受影响 20 px 标距一致性',
    'Three-frame temporal closure': '三帧时间闭合偏差',
    'Axial position (px)': '轴向坐标 (px)', 'Transverse position (px)': '横向坐标 (px)',
    'Pooled gauge RMS vs. Q21 (mε)': '相对 Q21 标距均方根差 (mε)',
    'Grid RMS (mε)': '网格修正均方根差 (mε)', 'Selective RMS (mε)': '选择性拟合均方根差 (mε)',
    'Strain (%)': '应变 (%)', 'y = 340 px': 'y = 340 px', '10 mm': '10 mm',
    'mac01\n(32 pairs)': 'mac01\n(32 对)', 'mac02\n(190 pairs)': 'mac02\n(190 对)',
    # Fig 8 (CLOVER)
    'CLOVER PMMA plate (frame 0)': 'CLOVER 四孔板原图（第 0 帧）',
    'Affine slope & Strip fits': '仿射斜率与条带选点',
    'Selective − Affine (0 fits)': '选择性 − 仿射（0 次拟合）',
    'Affine − UFreckles': '仿射 − UFreckles',
    'Selective − UFreckles': '选择性 − UFreckles',
    'RMS difference vs. UFreckles': '相对 UFreckles 均方根差',
    'RMS vs. UFreckles (με)': '相对 UFreckles 差值 (με)',
    'Slope (mε)': '斜率 (mε)', 'Diff. (mε)': '差值 (mε)',
    'Mat.\nall': '材料区\n全部', 'Mat.\nint.': '材料区\n内部', 'Rim\nall': '孔边带\n全部', 'Rim\nint.': '孔边带\n内部',
    # Fig S1
    'Signed response': '有符号响应',
    'Affine + prediction': '仿射斜率 + 网格预测',
    'Cubic projection': '三次多项式投影',
    'Wave normal at 0°': '波面法向角 0°', 'Wave normal at 60°': '波面法向角 60°',
}


def zh_text(s):
    if not s:
        return s
    m = re.match(r'^\(([a-z])\)\s+', s)
    if m:
        return f'({m.group(1)}) ' + zh_text(s[m.end():])
    if s in ZH_MAP:
        return ZH_MAP[s]
    s2 = s.replace('Band normal at ', '变形带法向角 ').replace('Wave normal at ', '波面法向角 ')
    return ZH_MAP.get(s2, s2)


def translate_fig(fig):
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if isinstance(axis.get_major_locator(), ticker.FixedLocator):
                old = [t.get_text() for t in axis.get_ticklabels()]
                new = [zh_text(t) for t in old]
                if new != old:
                    axis.set_ticklabels(new)
    for el in fig.findobj(Text):
        old = el.get_text()
        if old:
            new = zh_text(old)
            if new != old:
                el.set_text(new)


def style_rc(lang):
    """Classic Optics and Lasers in Engineering figure style."""
    family = ['Times New Roman']
    if lang == 'zh':
        font_manager.fontManager.addfont(r'C:\Windows\Fonts\simsun.ttc')
        family.append('SimSun')
    return {
        'font.family': family,
        'font.size': 9.0,
        'mathtext.fontset': 'stix',
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'axes.labelsize': 9.0,
        'axes.titlesize': 9.2,
        'axes.titleweight': 'normal',
        'axes.labelpad': 3.0,
        'axes.linewidth': 0.80,
        'axes.spines.top': True,
        'axes.spines.right': True,
        'axes.edgecolor': '#111111',
        'axes.axisbelow': True,
        'axes.unicode_minus': True,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.top': True,
        'ytick.right': True,
        'xtick.labelsize': 8.2,
        'ytick.labelsize': 8.2,
        'xtick.major.size': 3.0,
        'ytick.major.size': 3.0,
        'xtick.minor.size': 1.7,
        'ytick.minor.size': 1.7,
        'xtick.major.pad': 2.8,
        'ytick.major.pad': 2.8,
        'xtick.major.width': 0.72,
        'ytick.major.width': 0.72,
        'legend.frameon': True,
        'legend.facecolor': 'white',
        'legend.edgecolor': '#bbbbbb',
        'legend.framealpha': 0.94,
        'legend.fancybox': False,
        'legend.fontsize': 7.8,
        'legend.columnspacing': 1.0,
        'legend.handlelength': 2.0,
        'legend.handletextpad': 0.42,
        'legend.borderpad': 0.30,
        'grid.color': '#d8dce0',
        'grid.linestyle': ':',
        'grid.linewidth': 0.55,
        'grid.alpha': 0.85,
        'savefig.facecolor': 'white',
        'text.color': '#111111',
        'axes.labelcolor': '#111111',
    }


def mline(ax, x, y, key, **kw):
    prop = dict(
        color=METHOD_COLOR[key],
        ls=METHOD_DASH[key],
        label=METHOD_LABEL[key],
        lw=1.75 if key in ('proposed', 'selected') else (1.45 if key == 'truth' else 1.20),
        zorder=5 if key in ('proposed', 'selected') else (4 if key == 'truth' else 3),
    )
    prop.update(kw)
    return ax.plot(x, y, **prop)[0]


def mhandles(keys):
    return [
        Line2D([0], [0], color=METHOD_COLOR[k], ls=METHOD_DASH[k], label=METHOD_LABEL[k],
               lw=1.75 if k in ('proposed', 'selected') else 1.35)
        for k in keys
    ]


def panel_title(ax, letter, text, fs=9.1):
    ax.set_title(f'({letter}) {text}', loc='left', pad=4.5, fontsize=fs, fontweight='bold')


def map_ticks_out(ax):
    ax.tick_params(axis='both', direction='out', top=False, right=False, length=2.6, width=0.72)


def load_raw_image(kind):
    """Load actual raw reference images; fall back cleanly only when third-party zips are absent."""
    if kind == 'syn31001':
        npz_path = CACHE / 'scene_31001.npz'
        if npz_path.exists():
            with np.load(npz_path) as d:
                return d['f4']
        from ..scenes import Texture
        return Texture(31001).pair('uniform', 4.0)[0]

    try:
        if kind == 'sample14':
            p14 = ROOT / 'DIC_Challenge_2D' / 'Sample14' / 'Sample14 Reference.tif'
            if p14.exists():
                return np.array(Image.open(p14))
        elif kind == 'sample15':
            p15 = ROOT / 'DIC_Challenge_2D' / 'Sample15' / 'Reference.tif'
            if p15.exists():
                return np.array(Image.open(p15))
        elif kind == 'star6':
            ps6 = ROOT / 'DIC_Challenge_2D' / 'Star6' / 'DIC_Challenge_Star_Strain_Noise_Ref.tif'
            if ps6.exists():
                return np.array(Image.open(ps6))
        elif kind == 'sample16':
            z16 = ROOT / 'external' / 'Sample16.zip'
            if z16.exists():
                with ZipFile(z16) as z:
                    names = sorted(n for n in z.namelist() if n.lower().endswith('.tif'))
                    return np.array(Image.open(io.BytesIO(z.read(names[0]))))
        elif kind == 'mac01_120':
            zmac = ROOT / 'external' / '1312836' / '1e-1mac01.zip'
            if zmac.exists():
                with ZipFile(zmac) as z:
                    names = sorted(n for n in z.namelist() if n.lower().endswith(('.png', '.tif')))
                    return np.array(Image.open(io.BytesIO(z.read(names[120]))))
        elif kind == 'clover0':
            zclv = ROOT / 'external' / '7564984' / 'images.zip'
            if zclv.exists():
                with ZipFile(zclv) as z:
                    names = sorted(n for n in z.namelist() if n.lower().endswith(('.tif', '.tiff', '.png')))
                    return np.array(Image.open(io.BytesIO(z.read(names[0]))))
    except Exception:
        if REQUIRE_RAW:
            raise

    if REQUIRE_RAW:
        raise FileNotFoundError(f'Required raw image "{kind}" not found; run olen.datasets first.')
    return None


def draw_placeholder(ax, w, h, label):
    ax.set_facecolor('#f3f4f6')
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.text(w / 2, h / 2, f'{label}\n(external image not downloaded)',
            ha='center', va='center', fontsize=7.5, color='#555555')


def block_box(ax, x, y, w, h, line1, line2=None, lw=0.80, fill='white', fs1=8.0, fs2=7.2, bold1=False):
    rect = Rectangle((x, y), w, h, facecolor=fill, edgecolor=C_BLK,
                     linewidth=lw, transform=ax.transAxes, zorder=2)
    ax.add_patch(rect)
    if line2:
        ax.text(x + w / 2, y + h * 0.65, line1, ha='center', va='center',
                fontsize=fs1, fontweight='bold' if bold1 else 'normal', color=C_BLK,
                transform=ax.transAxes, zorder=3)
        ax.text(x + w / 2, y + h * 0.27, line2, ha='center', va='center',
                fontsize=fs2, color='#222222', transform=ax.transAxes, zorder=3)
    else:
        ax.text(x + w / 2, y + h * 0.50, line1, ha='center', va='center',
                fontsize=fs1, fontweight='bold' if bold1 else 'normal', color=C_BLK,
                transform=ax.transAxes, zorder=3)


def diamond_box(ax, cx, cy, hw, hh, text, fs=7.6, lw=0.80):
    verts = [(cx, cy + hh), (cx + hw, cy), (cx, cy - hh), (cx - hw, cy)]
    poly = Polygon(verts, closed=True, facecolor='white', edgecolor=C_BLK,
                   linewidth=lw, transform=ax.transAxes, zorder=2)
    ax.add_patch(poly)
    ax.text(cx, cy, text, ha='center', va='center', fontsize=fs, color=C_BLK,
            transform=ax.transAxes, zorder=3)


def ortho_arrow(ax, pts, lw=0.80, ls='-', head=True):
    xs, ys = zip(*pts)
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=C_BLK, lw=lw, ls=ls, transform=ax.transAxes, zorder=1)
    if head:
        arr = FancyArrowPatch(pts[-2], pts[-1], arrowstyle='-|>', mutation_scale=7.5,
                              lw=lw, linestyle=ls, color=C_BLK, transform=ax.transAxes,
                              shrinkA=0, shrinkB=0, zorder=2)
        ax.add_patch(arr)
    else:
        ax.plot(xs[-2:], ys[-2:], color=C_BLK, lw=lw, ls=ls, transform=ax.transAxes, zorder=1)


# ---------------------------------------------------------------------------
# Graphical Abstract
# ---------------------------------------------------------------------------
def graphical_abstract():
    fig = plt.figure(figsize=(8.6, 3.15))
    gs = fig.add_gridspec(1, 3, left=0.015, right=0.985, top=0.865, bottom=0.165,
                          wspace=0.28, width_ratios=[1.05, 1.15, 1.16])

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_axis_off()
    block_box(ax0, 0.14, 0.80, 0.72, 0.18, 'Affine IC–GN', r'$u_i, v_i, e_i, \sigma_i^2$', fs1=8.2, fs2=7.4)
    block_box(ax0, 0.14, 0.54, 0.72, 0.18, 'Coherence & 2D bias', r'$\lambda_i, w_i, p_i, a_i$', fs1=8.1, fs2=7.4)
    diamond_box(ax0, 0.50, 0.38, 0.24, 0.10, r'$i\in\mathcal{S}$?', fs=8.0)

    block_box(ax0, 0.02, 0.11, 0.44, 0.17, 'Grid update', r'$B_i + w_i p_i$', fs1=7.8, fs2=7.4)
    block_box(ax0, 0.54, 0.11, 0.44, 0.17, 'Nested cubic fit', r'$B_i + w_i \delta_i$', lw=1.15, fs1=7.8, fs2=7.4, bold1=True)

    ortho_arrow(ax0, [(0.50, 0.80), (0.50, 0.72)])
    ortho_arrow(ax0, [(0.50, 0.54), (0.50, 0.48)])
    ortho_arrow(ax0, [(0.26, 0.38), (0.24, 0.38), (0.24, 0.28)])
    ortho_arrow(ax0, [(0.74, 0.38), (0.76, 0.38), (0.76, 0.28)])
    ax0.text(0.18, 0.405, 'No', ha='right', va='bottom', fontsize=7.2, color='#222222', transform=ax0.transAxes)
    ax0.text(0.78, 0.405, 'Yes (≤20%)', ha='left', va='bottom', fontsize=7.0, color='#222222', transform=ax0.transAxes)

    ortho_arrow(ax0, [(0.24, 0.11), (0.24, 0.055), (0.76, 0.055), (0.76, 0.11)], head=False)
    ortho_arrow(ax0, [(0.50, 0.055), (0.50, 0.005)])
    ax0.text(0.50, -0.015, r'$\hat{\varepsilon}_i$', ha='center', va='top', fontsize=8.8, color=C_BLK, transform=ax0.transAxes)

    ax1 = fig.add_subplot(gs[0, 1])
    t = p.df('band_profiles')
    z = t[t.case == 'band0'].groupby('center')[['x', 'truth', 'A-V3', 'A', 'field', 'proposed']].mean().sort_values('x')
    for k in ['truth', 'A-V3', 'A', 'field', 'proposed']:
        mline(ax1, z.x, z[k] * 100, k)
    ax1.set(xlim=(-36, 36), ylim=(-0.3, 7.2), xticks=[-30, -15, 0, 15, 30],
            yticks=[0, 2, 4, 6], xlabel='Normal distance (px)', ylabel='Axial strain (%)')
    ax1.set_title('0° band profile (64 pairs)', fontsize=9.4, fontweight='bold', pad=6)
    ax1.grid(True)
    ax1.legend(loc='upper right', fontsize=7.4, handlelength=1.8, borderpad=0.28)

    ax2 = fig.add_subplot(gs[0, 2])
    wave = p.df('wave')
    w6 = wave[(wave.case == 'Star6_deformed') & (wave.wavelength >= 40) & (wave.wavelength < 80)]
    amp = (w6.groupby('method')['ratio'].median() * 100.0).to_dict()
    ts = p.df('time_Star6_deformed').groupby('method')['total_ms'].median().to_dict()

    pts = [
        ('A', 'A', C_GRY, 'o', 32, 'Affine', (54.0, 76.14), 'left', 'center'),
        ('Q-CD', 'Q', C_PRP, 's', 32, 'Q–CD', (98.0, 80.69), 'left', 'center'),
        ('field', 'field', C_BLU, '^', 36, 'Grid', (49.42, 91.2), 'center', 'top'),
        ('dense', 'dense', C_NVY, 'D', 34, 'Dense', (81.5, 98.2), 'left', 'bottom'),
        ('C-iter', 'C-iter', C_AMB, 'v', 36, 'Cubic IC', (128.2, 96.0), 'center', 'top'),
    ]
    for wkey, tkey, col, mk, sz, lab, pos, ha, va in pts:
        ax2.scatter(ts[tkey], amp[wkey], c=col, marker=mk, s=sz, edgecolor='black', lw=0.45, zorder=4)
        ax2.text(pos[0], pos[1], lab, fontsize=7.5, color=C_BLK, ha=ha, va=va)

    ax2.scatter(ts['proposed'], amp['proposed'], c=C_RED, marker='o', s=52, edgecolor='black', lw=0.6, zorder=6)
    ax2.scatter(ts['mixed'], amp['proposed'], c=C_GRN, marker='s', s=50, edgecolor='black', lw=0.6, zorder=6)
    ax2.text(ts['proposed'] + 1.0, 99.6, 'Selective (FP64)', fontsize=7.5, fontweight='bold', color=C_RED, ha='center', va='bottom')
    ax2.text(ts['mixed'] + 1.5, 95.2, 'Selective\n(Mixed)', fontsize=7.4, fontweight='bold', color=C_GRN, ha='center', va='top')
    ax2.annotate('', xy=(ts['proposed'] + 3.2, amp['proposed']), xytext=(ts['dense'] - 3.2, amp['dense']),
                 arrowprops=dict(arrowstyle='->', color=C_RED, lw=1.1))
    ax2.text((ts['proposed'] + ts['dense']) / 2 + 0.5, 95.6, '−29.3%', ha='center', va='top',
             fontsize=7.3, fontweight='bold', color=C_RED)

    ax2.set(xlim=(6, 144), ylim=(73, 103.5), xticks=[25, 50, 75, 100, 125], yticks=[75, 80, 85, 90, 95, 100],
            xlabel='GPU frame time (ms)', ylabel='40–80 px amplitude (%)')
    ax2.set_title('Star 6 amplitude vs. frame time', fontsize=9.4, fontweight='bold', pad=6)
    ax2.grid(True)
    return fig


# ---------------------------------------------------------------------------
# Fig 1: Monochrome flowchart + raw synthetic speckle + 2 error maps + 1D profile
# ---------------------------------------------------------------------------
def fig01():
    a = p.npz('sample_band30_4')
    hit = a['selected'].astype(bool)
    assert hit.sum() == 115
    err_aff = np.abs(a['e'] - a['et']) * 1e3
    err_sel = np.abs(a['out'] - a['et']) * 1e3
    syn_img = load_raw_image('syn31001')

    fig = plt.figure(figsize=(6.95, 5.95))
    ax_pipe = fig.add_axes([0.02, 0.805, 0.96, 0.180])
    ax_pipe.set_axis_off()

    block_box(ax_pipe, 0.015, 0.42, 0.165, 0.44, 'Affine IC–GN', 'All subsets', fs1=8.0, fs2=7.0)
    block_box(ax_pipe, 0.255, 0.42, 0.210, 0.44, 'Plane slope & 2D bias', r'$G_i, \lambda_i, w_i, p_i$', fs1=8.0, fs2=7.3)
    diamond_box(ax_pipe, 0.565, 0.64, 0.068, 0.24, r'$i\in\mathcal{S}$?', fs=7.8)
    block_box(ax_pipe, 0.695, 0.64, 0.215, 0.32, 'Grid update', r'$\hat{\varepsilon}_i = B_i + w_i p_i$', fs1=7.8, fs2=7.2)
    block_box(ax_pipe, 0.695, 0.12, 0.215, 0.36, 'Nested cubic fit', r'$\hat{\varepsilon}_i = B_i + w_i \delta_i$', lw=1.15, fs1=7.8, fs2=7.2, bold1=True)

    ortho_arrow(ax_pipe, [(0.180, 0.64), (0.255, 0.64)])
    ax_pipe.text(0.217, 0.70, r'$u,v,e,\sigma^2$', ha='center', va='bottom', fontsize=6.8, color='#222222', transform=ax_pipe.transAxes)
    ortho_arrow(ax_pipe, [(0.465, 0.64), (0.497, 0.64)])
    ax_pipe.text(0.481, 0.70, r'$a_i$', ha='center', va='bottom', fontsize=7.0, color='#222222', transform=ax_pipe.transAxes)
    ax_pipe.text(0.565, 0.34, r'$a_i>0,\ \leq\!\rho N$', ha='center', va='top', fontsize=6.6, color='#333333', transform=ax_pipe.transAxes)
    ortho_arrow(ax_pipe, [(0.633, 0.64), (0.654, 0.64), (0.654, 0.80), (0.695, 0.80)])
    ax_pipe.text(0.644, 0.84, 'No', ha='center', va='bottom', fontsize=7.0, color='#222222', transform=ax_pipe.transAxes)
    ortho_arrow(ax_pipe, [(0.633, 0.64), (0.654, 0.64), (0.654, 0.30), (0.695, 0.30)])
    ax_pipe.text(0.674, 0.34, 'Yes', ha='center', va='bottom', fontsize=7.0, color='#222222', transform=ax_pipe.transAxes)
    ortho_arrow(ax_pipe, [(0.097, 0.42), (0.097, 0.16), (0.695, 0.16)], lw=0.75, ls='--')
    ax_pipe.text(0.36, 0.09, 'Converged affine warp', ha='center', va='top', fontsize=6.9, color='#333333', transform=ax_pipe.transAxes)
    ortho_arrow(ax_pipe, [(0.910, 0.80), (0.942, 0.80), (0.942, 0.30), (0.910, 0.30)], head=False)
    ortho_arrow(ax_pipe, [(0.942, 0.55), (0.972, 0.55)])
    ax_pipe.text(0.985, 0.55, r'$\hat{\varepsilon}_i$', ha='center', va='center', fontsize=8.8, color=C_BLK, transform=ax_pipe.transAxes)

    # Middle row: (a) raw synthetic speckle image, (b) Affine error, (c) Selective error + vertical colorbar
    gs_mid = fig.add_gridspec(1, 3, left=0.075, right=0.895, top=0.755, bottom=0.495, wspace=0.14)
    xs_u, ys_u = np.unique(a['x']), np.unique(a['y'])
    sel_grid = p.field(a, hit.astype(float))

    ax0 = fig.add_subplot(gs_mid[0, 0])
    ax0.imshow(syn_img, cmap='gray', vmin=0, vmax=255, extent=[0, 360, 260, 0], aspect='equal')
    # Draw interior evaluation ROI box and 30° band centre line
    ax0.add_patch(Rectangle((35, 35), 290, 190, fill=False, edgecolor='#ffeb3b', lw=0.95, ls='--'))
    c30, s30 = np.cos(np.deg2rad(30.0)), np.sin(np.deg2rad(30.0))
    # Approximate band line through image centre (180, 130)
    y_line = np.array([35.0, 225.0])
    x_line = 180.0 - (y_line - 130.0) * s30 / c30
    ax0.plot(x_line, y_line, color='#ef5350', lw=1.0, ls=':')
    map_ticks_out(ax0)
    ax0.set_xticks([60, 180, 300])
    ax0.set_yticks([50, 130, 210])
    ax0.set_xlabel('X (px)')
    ax0.set_ylabel('Y (px)')
    panel_title(ax0, 'a', 'Synthetic speckle (seed 31001)', fs=8.3)

    ims, map_axes = [], []
    for j, (err_map, ttl, stat) in enumerate([
        (err_aff, 'Affine |Affine − Target|', 'RMSE = 3.23 mε'),
        (err_sel, 'Selective |Selective − Target|', 'RMSE = 1.70 mε\n17.7%'),
    ]):
        ax = fig.add_subplot(gs_mid[0, j + 1])
        map_axes.append(ax)
        im = ax.imshow(p.field(a, err_map), extent=p.lims(a), interpolation='nearest',
                       cmap='viridis', vmin=0, vmax=14, aspect='equal')
        ims.append(im)
        if j == 1:
            ax.contour(xs_u, ys_u, sel_grid, levels=[0.5], colors=['white'], linewidths=0.85, linestyles='--')
        map_ticks_out(ax)
        ax.set_xticks([60, 180, 300])
        ax.set_yticks([50, 130, 210])
        ax.set_xlabel('X (px)')
        ax.set_yticklabels([])
        ax.text(0.04, 0.94, stat, transform=ax.transAxes, ha='left', va='top',
                fontsize=6.9, color='white', fontweight='bold', linespacing=1.18)
        panel_title(ax, 'bc'[j], ttl, fs=8.3)

    fig.canvas.draw()
    pos_c = map_axes[-1].get_position()
    cax = fig.add_axes([pos_c.x1 + 0.014, pos_c.y0, 0.017, pos_c.height])
    cb = fig.colorbar(ims[0], cax=cax, orientation='vertical', ticks=[0, 4, 8, 12])
    cb.set_label('Absolute error (mε)', fontsize=8.2, labelpad=3.0)
    cb.ax.tick_params(direction='out', labelsize=7.6, length=2.2, width=0.7)
    cb.outline.set_linewidth(0.75)

    # Bottom row: 1D profile
    gs_bot = fig.add_gridspec(1, 1, left=0.075, right=0.970, top=0.398, bottom=0.080)
    t = p.df('band_profiles').query("seed==31001 and case=='band30' and noise==4").sort_values('x')
    ax = fig.add_subplot(gs_bot[0, 0])
    for key, mk in [('truth', None), ('A-V3', None), ('A', None), ('field', None), ('proposed', 'o')]:
        mline(ax, t.x, t[key] * 100, key, marker=mk, ms=2.8, markevery=2)
    ax.set(xlabel='Normal distance (px)', ylabel='Axial strain (%)',
           xlim=(-42, 42), ylim=(-0.35, 6.2), xticks=np.arange(-40, 41, 10), yticks=[0, 2, 4, 6])
    ax.legend(ncol=1, loc='upper right', fontsize=8.0)
    ax.grid(True)
    panel_title(ax, 'd', 'Profile across the 30° band')
    return fig


# ---------------------------------------------------------------------------
# Fig 2: Controlled synthetic suite (profile, noise levels σ=1 vs σ=4, budget, ranking)
# ---------------------------------------------------------------------------
def fig02():
    fig, axes = plt.subplots(2, 2, figsize=(6.95, 5.75))
    fig.subplots_adjust(left=0.095, right=0.975, top=0.885, bottom=0.090, hspace=0.45, wspace=0.30)

    # (a) 0° band mean profile with inset
    ax = axes[0, 0]
    t = p.df('band_profiles')
    z = t[t.case == 'band0'].groupby('center')[['x', 'truth', 'A-V3', 'A', 'Q-CD', 'field', 'proposed']].mean().sort_values('x')
    keys_a = ['truth', 'A-V3', 'A', 'Q-CD', 'field', 'proposed']
    for k in keys_a:
        mline(ax, z.x, z[k] * 100, k)
    ax.set(xlim=(-42, 48), xticks=[-40, -20, 0, 20, 40], ylim=(-0.35, 7.15), yticks=[0, 2, 4, 6],
           xlabel='Normal distance (px)', ylabel='Axial strain (%)')
    ax.grid(True)
    panel_title(ax, 'a', '0° band mean profile')

    axins = inset_axes(ax, width='34%', height='41%', loc='upper right', borderpad=0.50)
    for k in keys_a:
        mline(axins, z.x, z[k] * 100, k, lw=1.40 if k == 'proposed' else 1.05)
    axins.set(xlim=(-8.5, 8.5), ylim=(3.4, 6.85), xticks=[-6, 0, 6], yticks=[4, 5, 6])
    axins.tick_params(direction='in', labelsize=6.8, length=2.0, pad=1.8)
    axins.grid(True)

    fig.legend(handles=mhandles(keys_a), ncol=6, loc='upper center', bbox_to_anchor=(0.535, 0.990),
               frameon=True, edgecolor='#bbbbbb', fontsize=8.0, columnspacing=1.0)

    # (b) Noise-level comparison (σ=1 vs σ=4 grey levels from Table S2 / controlled.csv)
    ax = axes[0, 1]
    ctrl = p.df('controlled').query("scope=='common'")
    piv = ctrl.pivot_table(index=['case', 'noise'], columns='method', values='rmse')
    cases_b = ['uniform', 'band0', 'band30', 'spot', 'step']
    labels_b = ['Uniform', 'Band 0°', 'Band 30°', 'Spot', 'Step']
    xb = np.arange(len(cases_b))
    bw = 0.19
    specs_b = [
        ('A', 1.0, '#b0bec5', None, 'Affine (σ = 1)'),
        ('A', 4.0, '#607d8b', '///', 'Affine (σ = 4)'),
        ('proposed', 1.0, '#ef5350', None, 'Selective (σ = 1)'),
        ('proposed', 4.0, '#b71c1c', '///', 'Selective (σ = 4)'),
    ]
    for idx_s, (mkey, nlv, col, hat, lab) in enumerate(specs_b):
        vals = [piv.loc[(c, nlv), mkey] for c in cases_b]
        ax.bar(xb + (idx_s - 1.5) * bw, vals, width=bw * 0.90, color=col, hatch=hat,
               edgecolor='#222222', linewidth=0.45, label=lab, zorder=3)
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b, fontsize=7.8)
    ax.set(ylim=(0, 5950), yticks=[0, 1000, 2000, 3000, 4000, 5000], ylabel='Mean RMSE (με)')
    ax.tick_params(axis='x', top=False)
    ax.legend(loc='upper left', ncol=2, fontsize=6.7, handlelength=1.2, columnspacing=0.6)
    ax.grid(True, axis='y')
    panel_title(ax, 'b', 'Error across image noise levels')

    # (c) Budget convergence
    ax = axes[1, 0]
    bdata = p.df('budget_summary')
    for case, label, col, mk in [('band30', 'Band 30°', C_RED, 's'),
                                 ('band0', 'Band 0°', C_BLU, 'o'),
                                 ('spot', 'Spot', C_GRN, '^')]:
        q = bdata[(bdata.case == case) & (bdata.method == 'proposed')].sort_values('cap')
        dense = ctrl[(ctrl.case == case) & (ctrl.method == 'dense')].rmse.mean()
        ax.axhline(dense, color=col, lw=0.95, ls='--', alpha=0.85)
        ax.plot(q.cap, q.after, color=col, lw=1.55, marker=mk, ms=3.8, label=label, zorder=4)
    aff0 = ctrl[(ctrl.case == 'band0') & (ctrl.method == 'A')].rmse.mean()
    cub0 = ctrl[(ctrl.case == 'band0') & (ctrl.method == 'C-iter')].rmse.mean()
    ax.axhline(aff0, color=C_GRY, lw=0.95, ls=':', label='Affine (0°)')
    ax.axhline(cub0, color=C_AMB, lw=0.95, ls='-.', label='Cubic IC (0°)')
    ax.set(xlabel='Maximum fitted fraction (%)', ylabel='Mean RMSE (με)',
           xlim=(-0.6, 20.8), xticks=[0, 2, 5, 10, 15, 20],
           ylim=(850, 3650), yticks=[1000, 1500, 2000, 2500, 3000, 3500])
    ax.legend(loc='upper right', ncol=2, fontsize=7.0, handlelength=1.7, columnspacing=0.65, bbox_to_anchor=(0.99, 0.90))
    ax.text(0.4, 3585, 'Dense limits (dashed)', fontsize=7.1, color='#444444', ha='left', va='top')
    ax.grid(True)
    panel_title(ax, 'c', 'Error versus fit budget')

    # (d) Ranking comparison at 20% cap
    ax = axes[1, 1]
    rk = p.df('rank').query('cap==20').pivot_table(index='case', columns='method', values='rms')
    cases_d = ['band0', 'band30', 'spot', 'step']
    labels_d = ['Band 0°', 'Band 30°', 'Spot', 'Step']
    methods_d = [
        ('random_active', 'Random', '#b0bec5'),
        ('abs_pred', '|p|', '#6495c2'),
        ('hessian', 'Hessian', '#8e6aad'),
        ('proposed', 'Eq. (6)', C_RED),
        ('oracle', 'Oracle', '#263238'),
    ]
    x_pos = np.arange(len(cases_d))
    bw = 0.155
    for idx_m, (mkey, lab, col) in enumerate(methods_d):
        vals = [rk.loc[c, mkey] for c in cases_d]
        ax.bar(x_pos + (idx_m - 2.0) * bw, vals, width=bw * 0.92, color=col,
               edgecolor='#222222', linewidth=0.45, label=lab, zorder=3)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels_d, fontsize=8.0)
    ax.set(ylim=(0, 5050), yticks=[0, 1000, 2000, 3000, 4000, 5000], ylabel='Mean RMSE (με)')
    ax.tick_params(axis='x', top=False)
    ax.legend(loc='upper left', ncol=2, fontsize=7.1, handlelength=1.1, columnspacing=0.7)
    ax.grid(True, axis='y')
    panel_title(ax, 'd', 'Ranking comparison at 20% cap')
    return fig


# ---------------------------------------------------------------------------
# Fig 3: Band width & orientation at fixed 2% peak (768 pairs)
# ---------------------------------------------------------------------------
def fig03():
    data = p.df('width_summary')
    fig, axes = plt.subplots(2, 2, figsize=(6.95, 5.75))
    fig.subplots_adjust(left=0.102, right=0.980, top=0.875, bottom=0.145, wspace=0.28, hspace=0.45)

    for j, (key, ttl, ylim) in enumerate([
        ('Q-CD', 'RMSE gain over Q–CD', (-1220, 620)),
        ('field', 'RMSE gain over Grid', (-55, 305)),
    ]):
        ax = axes[0, j]
        ax.axhline(0, color=C_BLK, lw=0.9, zorder=1)
        for angle in [0, 30, 60, 75]:
            q = data.query("metric=='rmse' and method==@key and angle==@angle").sort_values('width')
            err = np.vstack([q.hi - q.difference, q.difference - q.lo])
            ax.errorbar(q.fwhm, -q.difference, yerr=err,
                        color=ANG_COLORS[angle], marker=ANG_MARKERS[angle], ls=ANG_STYLES[angle],
                        ms=4.0, capsize=2.0, lw=1.25, elinewidth=0.9, label=f'{angle}°', zorder=3)
        if j == 0:
            ax.text(58.5, 520, '↑ Selective better', ha='right', va='top', fontsize=7.5, color='#222222')
            ax.text(58.5, -1120, '↓ Q–CD better', ha='right', va='bottom', fontsize=7.5, color='#222222')
            ax.set_ylabel('RMSE reduction (με)')
        ax.set_ylim(*ylim)
        ax.grid(True)
        panel_title(ax, 'ab'[j], ttl)

    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center', ncol=4,
               bbox_to_anchor=(0.541, 0.990), frameon=True, edgecolor='#bbbbbb', fontsize=8.4, columnspacing=1.5)

    ax = axes[1, 0]
    methods_c = ['A', 'Q-CD', 'C-iter', 'field', 'proposed']
    mks_c = {'A': 's', 'Q-CD': '^', 'C-iter': 'v', 'field': 'D', 'proposed': 'o'}
    for key in methods_c:
        q = data.query("metric=='rmse' and method==@key and angle==0").sort_values('width')
        mline(ax, q.fwhm, q['mean'], key, marker=mks_c[key], ms=3.8 if key == 'proposed' else 3.2)
    ax.set(ylim=(380, 2220), yticks=[500, 1000, 1500, 2000],
           xlabel='Band FWHM (px)', ylabel='Mean RMSE (με)')
    ax.grid(True)
    panel_title(ax, 'c', 'Full-field RMSE at 0°')

    ax = axes[1, 1]
    ax.axhline(100, color=C_BLK, lw=0.75, alpha=0.75)
    for angle, ls, tag in [(0, '-', '0°'), (75, '--', '75°')]:
        for key, col, mk in [('proposed', C_RED, 'o'), ('Q-CD', C_PRP, 's')]:
            q = data.query("metric=='response' and method==@key and angle==@angle").sort_values('width')
            ax.plot(q.fwhm, q['mean'] * 100, color=col, ls=ls, marker=mk, ms=3.5,
                    lw=1.55 if key == 'proposed' else 1.25,
                    label=f'{METHOD_LABEL[key]} ({tag})', zorder=4 if key == 'proposed' else 3)

    w_raw = p.df('width')
    offsets = w_raw[['seed', 'offset']].drop_duplicates().sort_values('seed')['offset'].to_numpy()
    gx, gy = np.meshgrid(np.arange(30, 331, 10), np.arange(30, 231, 10))
    gx, gy = gx.ravel().astype(float), gy.ravel().astype(float)
    inter = (gx > gx.min()) & (gx < gx.max()) & (gy > gy.min()) & (gy < gy.max())
    Ls_test = np.array([3.0, 6.0, 11.0, 16.0, 24.0, 32.0])
    fwhm_test = 2.0 * np.arccosh(np.sqrt(2.0)) * Ls_test
    for angle in (0, 75):
        c_ang, s_ang = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        samp_resp = []
        for L_val in Ls_test:
            vals = []
            for off in offsets:
                d_val = (gx - 180.0) * c_ang + (gy - 130.0) * s_ang - off
                ds = d_val[inter & (np.abs(d_val) <= 5.0)]
                t_sum = np.sum(1.0 / np.cosh(ds / L_val) ** 2)
                cd_sum = np.sum((L_val / (20.0 * c_ang)) * (
                    np.tanh((ds + 10.0 * c_ang) / L_val) - np.tanh((ds - 10.0 * c_ang) / L_val)
                ))
                vals.append(cd_sum / t_sum * 100.0)
            samp_resp.append(np.mean(vals))
        ax.plot(fwhm_test, samp_resp, color=C_BLK, ls=':', lw=1.15, marker='^' if angle == 75 else 'o',
                ms=2.7, mfc='white', mec=C_BLK, mew=0.75, label=f'Sampled CD ({angle}°)', zorder=5)

    ax.set(ylim=(28, 105), yticks=[40, 60, 80, 100],
           xlabel='Band FWHM (px)', ylabel='Central response (%)')
    ax.legend(loc='lower right', fontsize=6.7, handlelength=2.0, labelspacing=0.25)
    ax.grid(True)
    panel_title(ax, 'd', 'Central peak response at 0° and 75°')

    for ax in axes.flat:
        ax.set_xticks([5, 10, 20, 30, 40, 50, 60])
        ax.set_xlim(2.5, 60.5)

    fig.legend(handles=mhandles(methods_c), ncol=5, loc='lower center',
               bbox_to_anchor=(0.541, 0.008), frameon=True, edgecolor='#bbbbbb', fontsize=8.0, columnspacing=1.0)
    return fig


# ---------------------------------------------------------------------------
# Fig 4 (NEW): DIC Challenge 1.0 Sample 14 & Sample 15 raw images + K250 profile & allocation
# ---------------------------------------------------------------------------
def fig04():
    fig, axes = plt.subplots(2, 2, figsize=(6.95, 5.75))
    fig.subplots_adjust(left=0.095, right=0.980, top=0.935, bottom=0.095, wspace=0.27, hspace=0.44)

    # (a) Raw Sample 14 Reference image (589 x 2048) with ROI and zoomed speckle inset
    ax = axes[0, 0]
    im14 = load_raw_image('sample14')
    if im14 is not None:
        ax.imshow(im14, cmap='gray', vmin=0, vmax=255, extent=[0, 2048, 589, 0], aspect='auto')
        ax.add_patch(Rectangle((50, 160), 1940, 260, fill=False, edgecolor='#ffeb3b', lw=1.0, ls='--'))
        axins = inset_axes(ax, width='28%', height='44%', loc='lower right', borderpad=0.35)
        axins.imshow(im14[240:304, 960:1024], cmap='gray', vmin=0, vmax=255)
        axins.set_xticks([]); axins.set_yticks([])
        for sp in axins.spines.values():
            sp.set_edgecolor('#ffeb3b'); sp.set_linewidth(0.9)
    else:
        draw_placeholder(ax, 2048, 589, 'Sample 14 Ref')
    map_ticks_out(ax)
    ax.set(xticks=[0, 500, 1000, 1500, 2000], yticks=[0, 200, 400, 589],
           xlabel='Column (px)', ylabel='Row (px)')
    panel_title(ax, 'a', 'Sample 14 reference image')

    # (b) Raw Sample 15 Reference image (1000 x 2000) with ROI, drop rows, and zoomed speckle inset
    ax = axes[0, 1]
    im15 = load_raw_image('sample15')
    if im15 is not None:
        ax.imshow(im15, cmap='gray', vmin=50, vmax=205, extent=[0, 2000, 1000, 0], aspect='auto')
        ax.add_patch(Rectangle((700, 50), 590, 890, fill=False, edgecolor='#ffeb3b', lw=1.0, ls='--'))
        for ydrop in (250, 500, 750):
            ax.plot([700, 1290], [ydrop, ydrop], color='#ef5350', lw=0.85, ls=':')
        axins = inset_axes(ax, width='26%', height='44%', loc='lower right', borderpad=0.35)
        axins.imshow(im15[460:524, 960:1024], cmap='gray', vmin=50, vmax=205)
        axins.set_xticks([]); axins.set_yticks([])
        for sp in axins.spines.values():
            sp.set_edgecolor('#ffeb3b'); sp.set_linewidth(0.9)
    else:
        draw_placeholder(ax, 2000, 1000, 'Sample 15 Ref')
    map_ticks_out(ax)
    ax.set(xticks=[0, 500, 1000, 1500, 2000], yticks=[0, 250, 500, 750, 1000],
           xlabel='Column (px)', ylabel='Row (px)')
    panel_title(ax, 'b', 'Sample 15 reference image')

    # (c) Sample 15 K250 profile at 20% cap
    ax = axes[1, 0]
    t = p.df('challenge_profiles').query("case=='Sample15_K250'").sort_values('row')
    for a0, b0 in [(230, 265), (480, 515), (730, 765)]:
        ax.axvspan(a0, b0, color='#eceff2', alpha=0.85, zorder=0)
    for key in ['truth', 'A-V3', 'A', 'field', 'proposed']:
        mline(ax, t.row, t[key] * 100.0, key, lw=1.60 if key == 'proposed' else 1.15)
    ax.set(xlim=(50, 940), xticks=[100, 300, 500, 700, 900], ylim=(-0.35, 7.15), yticks=[0, 1, 2, 3, 4, 5, 6],
           xlabel='Reference row (px)', ylabel='Axial strain (%)')
    ax.legend(loc='upper center', ncol=3, fontsize=6.4, handlelength=1.45, columnspacing=0.65, labelspacing=0.20)
    ax.grid(True)
    panel_title(ax, 'c', 'K250 profile at 20% cap')

    # (d) K250 rowwise fits at 2% cap comparing Strip vs Eq. (6)
    ax = axes[1, 1]
    r = p.df('k250_rows').query("cap==2 and domain=='grid'")
    r_old = r[r.method == 'strip'].sort_values('row')
    r_new = r[r.method == 'proposed'].sort_values('row')
    for a0, b0 in [(230, 265), (480, 515), (730, 765)]:
        ax.axvspan(a0, b0, color='#eceff2', alpha=0.85, zorder=0)
    ax.bar(r_old.row - 2.3, r_old.selected, width=4.4, color='#9575cd', edgecolor='#222222', linewidth=0.35, label='Strip', zorder=3)
    ax.bar(r_new.row + 2.3, r_new.selected, width=4.4, color=C_RED, edgecolor='#222222', linewidth=0.35, label='Eq. (6)', zorder=4)
    ax.set(xlim=(50, 940), xticks=[100, 300, 500, 700, 900], ylim=(0, 44), yticks=[0, 10, 20, 30, 40],
           xlabel='Reference row (px)', ylabel='Fits per row')
    ax.legend(loc='upper left', fontsize=7.4)
    ax.grid(True, axis='y')
    panel_title(ax, 'd', 'K250 fit allocation at 2% cap')
    return fig


# ---------------------------------------------------------------------------
# Fig 5: Raw Star 6 speckle strip + allocation + amplitude + GPU timing breakdown & scaling
# ---------------------------------------------------------------------------
def fig05():
    fig = plt.figure(figsize=(6.95, 6.90))
    gs = fig.add_gridspec(3, 2, left=0.145, right=0.980, top=0.945, bottom=0.075,
                          wspace=0.33, hspace=0.46, height_ratios=[0.52, 1.0, 1.05])

    # (a) Raw Star 6 reference image banner aligned with 10–300 px wavelength axis
    ax_img = fig.add_subplot(gs[0, :])
    im_s6 = load_raw_image('star6')
    if im_s6 is not None:
        # Map x-coordinate directly to wavelength 10 + 290*(col+1)/4000 so it aligns cleanly with panel (b)!
        ax_img.imshow(im_s6[:, ::2], cmap='gray', vmin=0, vmax=255, extent=[10.0, 300.0, 501.0, 0.0], aspect='auto')
        ax_img.add_patch(Rectangle((12.9, 40), 283.5, 420, fill=False, edgecolor='#ffeb3b', lw=0.85, ls='--'))
        ax_img.axvline(40.0, color='#ef5350', ls='--', lw=0.95)
        ax_img.axvline(80.0, color='#ef5350', ls='--', lw=0.95)
        ax_img.text(60.0, 82.0, '40–80 px', ha='center', va='top', fontsize=7.0,
                    fontweight='bold', color='#ffeb3b',
                    bbox=dict(boxstyle='square,pad=0.15', facecolor='#111111', edgecolor='none', alpha=0.65))
        axins = inset_axes(ax_img, width='11%', height='76%', loc='center right', borderpad=0.45)
        axins.imshow(im_s6[200:264, 650:714], cmap='gray', vmin=0, vmax=255)
        axins.set_xticks([]); axins.set_yticks([])
        for sp in axins.spines.values():
            sp.set_edgecolor('#ffeb3b'); sp.set_linewidth(0.9)
    else:
        draw_placeholder(ax_img, 300, 501, 'Star 6 Ref')
    map_ticks_out(ax_img)
    ax_img.set(xlim=(10, 300), xticks=[40, 80, 140, 200, 250, 300], yticks=[0, 250, 500],
               xlabel='Wavelength (px)', ylabel='Row (px)')
    panel_title(ax_img, 'a', 'Star 6 reference image (wavelength 10–300 px)')

    w = p.df('wave')
    w6 = w[w.case == 'Star6_deformed']

    # (b) Star 6 fit allocation
    ax = fig.add_subplot(gs[1, 0])
    ax.axvspan(10, 40, color='#eceff2', alpha=0.85, zorder=0)
    ax.axvline(40, color='#666666', ls='--', lw=0.7, zorder=1)
    ax.axvline(80, color='#666666', ls='--', lw=0.7, zorder=1)
    for key in ['curvature', 'previous', 'proposed']:
        v = w6[w6.method == key].sort_values('wavelength')
        mline(ax, v.wavelength, v.picked.rolling(7, min_periods=1, center=True).mean() / 43.0 * 100.0, key)
    ax.text(18.5, 50, '<40 px aliasing', ha='center', va='center', rotation=90, fontsize=6.8, color='#444444')
    ax.text(98, 94, '40–80 px:\n94.9% of nodes\n(66.6% of fits)', ha='left', va='top', fontsize=6.9, color=C_RED)
    ax.set(xlim=(10, 300), xticks=[40, 80, 140, 200, 250, 300], ylim=(-3, 106), yticks=[0, 25, 50, 75, 100],
           xlabel='Wavelength (px)', ylabel='Fitted nodes (%)')
    ax.legend(loc='center right', fontsize=7.4)
    ax.grid(True)
    panel_title(ax, 'b', 'Star 6 fit allocation')

    # (c) Star 6 amplitude recovery
    ax = fig.add_subplot(gs[1, 1])
    ax.axvline(80, color='#666666', ls='--', lw=0.7, zorder=1)
    ax.axhline(100, color=C_BLK, lw=0.7, alpha=0.7)
    for key in ['A', 'Q-CD', 'field', 'dense', 'C-iter', 'proposed']:
        v = w6[(w6.method == key) & w6.ratio.notna()].sort_values('wavelength')
        mline(ax, v.wavelength, 100.0 * v.ratio.rolling(5, min_periods=1, center=True).median(), key,
              lw=1.75 if key == 'proposed' else 1.20)
    ax.set(xlim=(40, 300), xticks=[40, 80, 120, 180, 240, 300], ylim=(48, 105), yticks=[50, 60, 70, 80, 90, 100],
           xlabel='Wavelength (px)', ylabel='Amplitude (%)')
    ax.legend(loc='lower right', ncol=2, fontsize=7.1, columnspacing=0.75, handlelength=1.75)
    ax.grid(True)
    panel_title(ax, 'c', 'Star 6 amplitude recovery')

    # (d) Stage-by-stage frame time on Star 6
    ax = fig.add_subplot(gs[2, 0])
    ts = p.df('time_Star6_deformed')
    med = ts.groupby('method')[['convert_ms', 'initial_ms', 'upload_ms', 'spline_ms',
                                'affine_ms', 'decision_ms', 'higher_ms', 'return_ms', 'total_ms']].median()
    order_c = [
        ('mixed', 'Selective (Mixed)'), ('A', 'Affine (FP64)'), ('field', 'Grid (FP64)'),
        ('proposed', 'Selective (FP64)'), ('dense', 'Dense (FP64)'), ('Q', 'Q31 (FP64)'),
        ('CPU', 'CPU 24-thr'), ('C-iter', 'Cubic IC (FP64)'),
    ]
    ypos = np.arange(len(order_c))
    host_vals, aff_vals, dec_vals, hi_vals, tot_vals = [], [], [], [], []
    for mkey, _ in order_c:
        row = med.loc[mkey]
        aff = row['spline_ms'] + row['affine_ms']
        dec = row['decision_ms']
        hi = row['higher_ms']
        tot = row['total_ms']
        host = max(0.0, tot - aff - dec - hi)
        host_vals.append(host); aff_vals.append(aff); dec_vals.append(dec); hi_vals.append(hi); tot_vals.append(tot)

    host_vals, aff_vals, dec_vals, hi_vals = map(np.array, (host_vals, aff_vals, dec_vals, hi_vals))
    bkw = dict(height=0.62, edgecolor='#222222', linewidth=0.45)
    ax.barh(ypos, host_vals, color='#cfd8dc', label='Host & transfer', **bkw)
    ax.barh(ypos, aff_vals, left=host_vals, color='#3b7bb5', label='Affine + spline', **bkw)
    ax.barh(ypos, dec_vals, left=host_vals + aff_vals, color=C_GRN, label='Score & sort', **bkw)
    ax.barh(ypos, hi_vals, left=host_vals + aff_vals + dec_vals, color=C_RED, label='Cubic / high-order', **bkw)
    for i, (mkey, _) in enumerate(order_c):
        ax.text(tot_vals[i] + 2.2, i, f'{tot_vals[i]:.1f} ms', va='center', ha='left', fontsize=7.3,
                fontweight='bold' if mkey in ('proposed', 'mixed') else 'normal', color=C_BLK)
    ax.set_yticks(ypos)
    ax.set_yticklabels([lab for _, lab in order_c], fontsize=7.6)
    ax.tick_params(axis='y', right=False)
    ax.invert_yaxis()
    ax.set(xlim=(0, 158), xticks=[0, 30, 60, 90, 120, 150], xlabel='Frame time (ms)')
    ax.grid(True, axis='x')
    ax.legend(loc='upper right', fontsize=6.7, handlelength=1.15)
    panel_title(ax, 'd', 'Star 6 frame-time breakdown')

    # (e) Wall time relative to Affine across five public images
    ax = fig.add_subplot(gs[2, 1])
    tsum = p.df('timing_summary')
    b_cases = ['Sample14_L5', 'Sample15_K250', 'Star4_deformed', 'Star6_deformed', 'CLOVER70']
    b_labels = ['L5', 'K250', 'Star 4', 'Star 6', 'CLOVER']
    y5 = np.arange(len(b_cases))
    ax.axvline(1.0, color=C_BLK, ls='--', lw=0.8)
    base_g0 = tsum[tsum.method == 'A'].set_index('case').loc[b_cases]['total_ms'].to_numpy()
    base_rep = tsum[tsum.method == 'A_repeat'].set_index('case')
    series_d = [
        ('mixed', 'Selective (Mixed)', C_GRN, '^', -0.24),
        ('proposed', 'Selective (FP64)', C_RED, 'o', -0.12),
        ('dense', 'Dense (FP64)', C_NVY, 'D', 0.0),
        ('CPU', 'CPU 24-thr', C_BLU, 's', 0.12),
        ('C-iter', 'Cubic IC (FP64)', C_AMB, 'v', 0.24),
    ]
    for mkey, lab, col, mk, off in series_d:
        vals, lo_e, hi_e = [], [], []
        for idx_c, cname in enumerate(b_cases):
            row = tsum[(tsum.method == mkey) & (tsum.case == cname)].iloc[0]
            ref = base_rep.loc[cname, 'total_ms'] if (row['group'] == 1 and cname in base_rep.index) else base_g0[idx_c]
            v = row['total_ms'] / ref
            vals.append(v)
            lo_e.append(max(0.0, v - row['total_ms_q1'] / ref))
            hi_e.append(max(0.0, row['total_ms_q3'] / ref - v))
        ax.errorbar(vals, y5 + off, xerr=[lo_e, hi_e], fmt=mk, color=col, ms=4.1,
                    markeredgecolor='#111111', markeredgewidth=0.35,
                    capsize=1.8, lw=1.0, ls='none', label=lab,
                    zorder=5 if mkey in ('proposed', 'mixed') else 3)
    ax.set_yticks(y5)
    ax.set_yticklabels(b_labels, fontsize=8.0)
    ax.tick_params(axis='y', right=False)
    ax.invert_yaxis()
    ax.set(xlim=(0.35, 4.45), xticks=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0],
           xlabel='Wall time relative to Affine')
    ax.grid(True, axis='x')
    ax.legend(loc='lower right', fontsize=6.7, handletextpad=0.25)
    panel_title(ax, 'e', 'Wall time across five public images')
    return fig


# ---------------------------------------------------------------------------
# Fig 6 (NEW): Sample 16 raw real-camera image + null translation + 420-pair hybrid (0°, 30°, 60°) + work
# ---------------------------------------------------------------------------
def fig06():
    fig, axes = plt.subplots(3, 2, figsize=(6.95, 6.85))
    fig.subplots_adjust(left=0.095, right=0.980, top=0.945, bottom=0.075, wspace=0.28, hspace=0.46)

    # (a) Raw Sample 16 real-camera speckle image (325 x 487) with 1025-node interior ROI box
    ax = axes[0, 0]
    im16 = load_raw_image('sample16')
    if im16 is not None:
        ax.imshow(im16, cmap='gray', vmin=0, vmax=255, extent=[0, 487, 325, 0], aspect='equal')
        ax.add_patch(Rectangle((40, 40), 400, 240, fill=False, edgecolor='#ffeb3b', lw=1.05, ls='--'))
    else:
        draw_placeholder(ax, 487, 325, 'Sample 16 Ref')
    map_ticks_out(ax)
    ax.set(xticks=[0, 120, 240, 360, 480], yticks=[0, 100, 200, 300],
           xlabel='X (px)', ylabel='Y (px)')
    panel_title(ax, 'a', 'Sample 16 translation-stage image')

    # (b) Sample 16 null translation-stage apparent strain RMSE (10 shifts)
    ax = axes[0, 1]
    st = p.df('stage').query("group=='stage' and scope=='interior' and smooth==0").sort_values('index')
    shifts = np.abs(st['expected_u'].to_numpy())
    for col_name, key, mk in [('A_rmse', 'A', 's'), ('V3_rmse', 'A-V3', 'v'),
                              ('previous_rmse', 'previous', '^'), ('proposed_rmse', 'proposed', 'o')]:
        mline(ax, shifts, st[col_name].to_numpy(), key, marker=mk, ms=3.4 if key == 'proposed' else 2.8)
    ax.set(xlim=(0.05, 1.05), xticks=[0.2, 0.4, 0.6, 0.8, 1.0], ylim=(60, 560), yticks=[100, 200, 300, 400, 500],
           xlabel='Commanded translation (px)', ylabel='Apparent RMSE (με)')
    ax.legend(loc='upper left', ncol=2, fontsize=6.9, columnspacing=0.6, handlelength=1.7)
    ax.grid(True)
    panel_title(ax, 'b', 'Null translation apparent strain')

    # (c,d,e) 420-pair hybrid real-speckle imposed bands at 0°, 30°, 60°
    t = p.df('measured_texture').query('region=="joint"')
    g = t.groupby(['angle', 'peak']).mean(numeric_only=True)
    mks = {'A-V3': 'v', 'A': 's', 'Q-CD': '^', 'field': 'D', 'proposed': 'o'}
    for ax, deg, letter in zip([axes[1, 0], axes[1, 1], axes[2, 0]], [0, 30, 60], 'cde'):
        q = g.loc[deg]
        for key in ['A-V3', 'A', 'Q-CD', 'field', 'proposed']:
            mline(ax, q.index * 100.0, q[key] / 1e3, key, marker=mks[key], ms=3.3 if key == 'proposed' else 2.6)
        ax.set(ylim=(0, 4.45), yticks=[0, 1, 2, 3, 4], ylabel='Mean RMSE (mε)')
        if letter == 'c':
            ax.legend(loc='upper left', ncol=2, fontsize=6.7, columnspacing=0.55, handlelength=1.6)
        panel_title(ax, letter, f'Band normal at {deg}°')

    # (f) Fitted node fraction across 0°, 30°, 60°
    ax = axes[2, 1]
    for deg, mk in [(0, 'o'), (30, 's'), (60, '^')]:
        q = g.loc[deg]
        ax.plot(q.index * 100.0, q.picked / q.total * 100.0, label=f'{deg}°',
                color=ANG_COLORS[deg], marker=mk, ms=3.6, lw=1.40)
    ax.set(ylim=(-0.8, 22), yticks=[0, 5, 10, 15, 20], ylabel='Fitted nodes (%)')
    ax.legend(loc='upper left', fontsize=7.4)
    panel_title(ax, 'f', 'Cubic fit fraction')

    for ax in [axes[1, 0], axes[1, 1], axes[2, 0], axes[2, 1]]:
        ax.set_xscale('log')
        ax.set_xticks([0.1, 0.25, 0.5, 1, 2, 4, 6])
        ax.set_xticklabels(['0.1', '0.25', '0.5', '1', '2', '4', '6'])
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.set_xlim(0.08, 7.6)
        ax.grid(True)
    axes[2, 0].set_xlabel('Imposed peak magnitude (%)')
    axes[2, 1].set_xlabel('Imposed peak magnitude (%)')
    return fig


# ---------------------------------------------------------------------------
# Fig 7: AA5086 raw dog-bone tensile specimen + ROI strain map + 1D slice + gauge + closure
# ---------------------------------------------------------------------------
def fig07():
    a = p.npz('aa120')
    fig = plt.figure(figsize=(6.95, 7.05))
    gs = fig.add_gridspec(3, 2, left=0.095, right=0.975, top=0.950, bottom=0.075,
                          wspace=0.33, hspace=0.48, height_ratios=[0.95, 0.92, 1.08])

    # (a) Raw AA5086 mac01 specimen photograph (frame 120), transposed so axial axis runs left->right
    ax = fig.add_subplot(gs[0, 0])
    im_mac = load_raw_image('mac01_120')
    if im_mac is not None:
        # Original (1728, 700); transpose -> (700, 1728) so x in [0, 1728] aligns with aa120 x in [490, 1260]
        im_t = im_mac.T
        ax.imshow(im_t, cmap='gray', vmin=0, vmax=185, extent=[0, 1728, 700, 0], aspect='auto')
        ax.add_patch(Rectangle((490, 220), 770, 200, fill=False, edgecolor='#ffeb3b', lw=1.0, ls='--'))
        # 10 mm scale bar: 31 px = 2.04 mm -> 10 mm = 152 px
        ax.plot([1380, 1532], [615, 615], color='white', lw=2.0)
        ax.text(1456, 585, '10 mm', ha='center', va='bottom', fontsize=7.0, color='white', fontweight='bold')
    else:
        draw_placeholder(ax, 1728, 700, 'AA5086 mac01')
    map_ticks_out(ax)
    ax.set(xticks=[0, 450, 900, 1350, 1728], yticks=[0, 250, 500, 700],
           xlabel='Axial position (px)', ylabel='Transverse position (px)')
    panel_title(ax, 'a', 'AA5086 mac01 specimen (frame 120)', fs=8.8)

    # (b) Selective axial strain field in ROI with right vertical colorbar
    ax = fig.add_subplot(gs[0, 1])
    use = (a['pick'] & a['ok']).astype(float)
    im = ax.imshow(p.field(a, np.where(a['ok'], a['selected'] * 100.0, np.nan)),
                   extent=p.lims(a), interpolation='none', aspect='auto',
                   vmin=-0.3, vmax=5.4, cmap='viridis')
    ax.contour(np.unique(a['x']), np.unique(a['y']), p.field(a, use),
               levels=[0.5], colors='white', linewidths=0.85, linestyles='-')
    ax.axhline(340, color='#ffeb3b', ls='--', lw=0.95)
    ax.text(515, 326, 'y = 340 px', color='#ffeb3b', fontsize=7.2, fontweight='bold')
    map_ticks_out(ax)
    ax.set(xticks=[500, 700, 900, 1100, 1250], yticks=[230, 320, 410],
           xlabel='Axial position (px)', ylabel='Transverse position (px)')
    panel_title(ax, 'b', 'Selective axial strain in ROI', fs=8.8)
    div = make_axes_locatable(ax)
    cax = div.append_axes('right', size='4.5%', pad=0.07)
    cb = fig.colorbar(im, cax=cax, orientation='vertical', ticks=[0, 1, 2, 3, 4, 5])
    cb.set_label('Strain (%)', fontsize=7.8, labelpad=2.2)
    cb.ax.tick_params(direction='out', labelsize=7.4, length=2.0, width=0.65)
    cb.outline.set_linewidth(0.70)

    # (c) Full-width 1D profile across the PLC band at y = 340 px
    ax = fig.add_subplot(gs[1, :])
    m = (a['y'] == 340) & a['ok']
    idx = np.argsort(a['x'][m])
    xp = a['x'][m][idx]
    picks = xp[a['pick'][m][idx].astype(bool)]
    ax.axvspan(picks.min() - 5, picks.max() + 5, color='#eceff2', alpha=0.85, zorder=0, label='Fitted zone')
    for key, mk in [('V3', None), ('A', None), ('proxy', None), ('selected', 'o')]:
        mline(ax, xp, a[key][m][idx] * 100.0, key, marker=mk, ms=2.6)
    ax.set(xlim=(660, 1160), xticks=[700, 800, 900, 1000, 1100], ylim=(-0.25, 5.75), yticks=[0, 1, 2, 3, 4, 5],
           xlabel='Axial position (px)', ylabel='Axial strain (%)')
    ax.legend(loc='upper right', ncol=2, fontsize=7.5, handlelength=1.8)
    ax.grid(True)
    panel_title(ax, 'c', 'PLC band profile at y = 340 px')

    # (d) Pooled RMS disagreement on affected 20 px gauges
    ax = fig.add_subplot(gs[2, 0])
    gs_df = p.df('gauge_summary').query("reference=='Q21' and scope=='affected'")
    specs_bar = [('V3', 'Plane', C_PLN), ('A', 'Affine', C_GRY), ('Grid', 'Grid', C_BLU), ('S', 'Selective', C_RED)]
    x_g = np.arange(2)
    bw = 0.18
    for idx_m, (mkey, lab, col) in enumerate(specs_bar):
        vals = [gs_df[gs_df.dataset == s][mkey].iloc[0] / 1e3 for s in ('1e-1mac01', '1e-1mac02')]
        bars = ax.bar(x_g + (idx_m - 1.5) * bw, vals, width=bw * 0.90, color=col,
                      edgecolor='#222222', linewidth=0.45, label=lab, zorder=3)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.08, f'{v:.2f}',
                    ha='center', va='bottom', fontsize=6.6,
                    fontweight='bold' if mkey == 'S' else 'normal', color=C_BLK)
    ax.set_xticks(x_g)
    ax.set_xticklabels(['mac01\n(32 pairs)', 'mac02\n(190 pairs)'], fontsize=8.0)
    ax.set(ylim=(0, 5.15), yticks=[0, 1, 2, 3, 4, 5], ylabel='Pooled gauge RMS vs. Q21 (mε)')
    ax.tick_params(axis='x', top=False)
    ax.legend(loc='upper right', ncol=2, fontsize=7.0, handlelength=1.1, columnspacing=0.6)
    ax.grid(True, axis='y')
    panel_title(ax, 'd', 'Affected 20 px gauge agreement')

    # (e) Three-frame temporal closure
    ax = fig.add_subplot(gs[2, 1])
    ax.plot([0.1, 30], [0.1, 30], color=C_BLK, ls='--', lw=0.85, zorder=1)
    for stem, label, col, mk in [('1e-1mac01', 'mac01', C_BLU, 'o'),
                                 ('1e-1mac02', 'mac02', C_AMB, 's'),
                                 ('1e-1mes01', 'mes01', C_RED, '^')]:
        tr = p.df(f'aa_{stem}_triples').query("scope=='expensive'")
        ax.scatter(tr.proxy_rms / 1e3, tr.selected_rms / 1e3, s=16, c=col, marker=mk,
                   alpha=0.78, edgecolor='#222222', linewidth=0.25, label=label, zorder=3)
    ax.set(xscale='log', yscale='log', xlim=(0.25, 22), ylim=(0.25, 22),
           xlabel='Grid RMS (mε)', ylabel='Selective RMS (mε)')
    ax.legend(loc='lower right', fontsize=7.4)
    ax.grid(True)
    panel_title(ax, 'e', 'Three-frame temporal closure')
    return fig


# ---------------------------------------------------------------------------
# Fig 8 (NEW): CLOVER four-hole PMMA specimen photo + 4 strain/diff maps + UFreckles RMS bars
# ---------------------------------------------------------------------------
def fig08():
    a = p.npz('clover70')
    m = a['ok'] & a['roi']
    fig = plt.figure(figsize=(6.95, 4.75))
    # Top row (a, b, c) and bottom row (d, e shared cbar, f) with aspect='equal' so holes stay circular
    gs_top = fig.add_gridspec(1, 3, left=0.075, right=0.935, top=0.940, bottom=0.555, wspace=0.34)
    gs_bot_l = fig.add_gridspec(1, 2, left=0.075, right=0.585, top=0.440, bottom=0.095, wspace=0.10)

    # (a) Raw telecentric photograph of the four-hole PMMA specimen (frame 0)
    ax = fig.add_subplot(gs_top[0, 0])
    im_clv = load_raw_image('clover0')
    if im_clv is not None:
        ax.imshow(im_clv[::4, ::4], cmap='gray', vmin=0, vmax=230, extent=[0, 6576, 4384, 0], aspect='equal')
        ax.add_patch(Rectangle((850, 250), 4900, 4000, fill=False, edgecolor='#ffeb3b', lw=0.95, ls='--'))
        ax.plot([4700, 5864], [3980, 3980], color='white', lw=1.9)
        ax.text(5282, 3810, '10 mm', ha='center', va='bottom', fontsize=6.6, color='white', fontweight='bold')
    else:
        draw_placeholder(ax, 6576, 4384, 'CLOVER PMMA')
    map_ticks_out(ax)
    ax.set(xticks=[1000, 3500, 6000], yticks=[500, 2200, 3900],
           xlabel='Column (px)', ylabel='Row (px)')
    panel_title(ax, 'a', 'CLOVER PMMA plate (frame 0)', fs=8.3)

    # (b) Affine slope & Strip fits, (c) Selective - Affine
    for col_idx, letter, ttl, val, cmap, lo, hi, ticks, cblab, mark_kind in [
        (1, 'b', 'Affine slope & Strip fits', a['A'] * 1000, 'viridis', -2, 16, [0, 6, 12, 16], 'Slope (mε)', 'old'),
        (2, 'c', 'Selective − Affine (0 fits)', (a['selected'] - a['A']) * 1000, 'RdBu_r', -1.5, 1.5, [-1.5, 0, 1.5], 'Diff. (mε)', 'w'),
    ]:
        ax = fig.add_subplot(gs_top[0, col_idx])
        ax.set_facecolor('#e3e8ea')
        im = ax.imshow(p.field(a, np.where(m, val, np.nan)).T,
                       extent=[845, 5755, 4255, 245], interpolation='none', cmap=cmap, vmin=lo, vmax=hi, aspect='equal')
        if mark_kind == 'old':
            mark = a['old'] & m
            ax.scatter(a['y'][mark], a['x'][mark], s=1.1, color='#ffffff', lw=0, alpha=0.9)
        elif mark_kind == 'w':
            mark = (a['w'] > 0) & m
            ax.scatter(a['y'][mark], a['x'][mark], s=1.1, color=C_BLK, lw=0, alpha=0.85)
        map_ticks_out(ax)
        ax.set_xticks([1500, 3500, 5500])
        ax.set_yticks([1000, 2200, 3400])
        ax.set_yticklabels([])
        ax.set_xlabel('Column (px)', fontsize=8.0, labelpad=2.0)
        panel_title(ax, letter, ttl, fs=8.3)
        div = make_axes_locatable(ax)
        cax = div.append_axes('right', size='5.8%', pad=0.05)
        cb = fig.colorbar(im, cax=cax, orientation='vertical', ticks=ticks)
        cb.ax.tick_params(direction='out', labelsize=7.0, pad=1.2, length=1.8, width=0.6)
        cb.outline.set_linewidth(0.65)
        cb.set_label(cblab, fontsize=7.2, labelpad=1.8)

    # (d) Affine - UFreckles & (e) Selective - UFreckles sharing one right colorbar
    im_e = None
    ax_e = None
    for j, (letter, ttl, val) in enumerate([
        ('d', 'Affine − UFreckles', (a['A'] - a['ref']) * 1000),
        ('e', 'Selective − UFreckles', (a['selected'] - a['ref']) * 1000),
    ]):
        ax = fig.add_subplot(gs_bot_l[0, j])
        ax.set_facecolor('#e3e8ea')
        im = ax.imshow(p.field(a, np.where(m, val, np.nan)).T,
                       extent=[845, 5755, 4255, 245], interpolation='none', cmap='RdBu_r', vmin=-1.5, vmax=1.5, aspect='equal')
        map_ticks_out(ax)
        ax.set_xticks([1500, 3500, 5500])
        ax.set_yticks([1000, 2200, 3400])
        ax.set_xlabel('Column (px)', fontsize=8.0, labelpad=2.0)
        if j == 0:
            ax.set_ylabel('Row (px)', fontsize=8.0)
        else:
            ax.set_yticklabels([])
            im_e = im
            ax_e = ax
        panel_title(ax, letter, ttl, fs=8.3)

    fig.canvas.draw()
    pos_e = ax_e.get_position()
    cax_de = fig.add_axes([pos_e.x1 + 0.010, pos_e.y0, 0.015, pos_e.height])
    cb = fig.colorbar(im_e, cax=cax_de, orientation='vertical', ticks=[-1.5, 0, 1.5])
    cb.ax.tick_params(direction='out', labelsize=7.0, pad=1.2, length=1.8, width=0.6)
    cb.outline.set_linewidth(0.65)
    cb.set_label('Diff. (mε)', fontsize=7.2, labelpad=1.8)

    # (f) Quantitative RMS difference vs UFreckles aligned to exact height of (d, e)
    ax = fig.add_axes([0.745, pos_e.y0, 0.235, pos_e.height])
    clv = p.df('clover').query('frame==70')
    regions = [('material', 'valid', 'Mat.\nall'), ('material', 'interior', 'Mat.\nint.'),
               ('rim', 'valid', 'Rim\nall'), ('rim', 'interior', 'Rim\nint.')]
    xr = np.arange(len(regions))
    bw = 0.19
    for idx_m, (col_name, lab, col) in enumerate([
        ('A_rms', 'Affine', C_GRY),
        ('previous_rms', 'Strip', C_STR),
        ('V3_rms', 'Plane', C_PLN),
        ('selected_rms', 'Selective', C_RED),
    ]):
        vals = [clv[(clv.area == ar) & (clv.scope == sc)][col_name].iloc[0] for ar, sc, _ in regions]
        ax.bar(xr + (idx_m - 1.5) * bw, vals, width=bw * 0.90, color=col,
               edgecolor='#222222', linewidth=0.40, label=lab, zorder=3)
    ax.set_xticks(xr)
    ax.set_xticklabels([lab for _, _, lab in regions], fontsize=7.2)
    ax.set(ylim=(0, 1080), yticks=[0, 250, 500, 750, 1000], ylabel='RMS vs. UFreckles (με)')
    ax.tick_params(axis='x', top=False)
    ax.legend(loc='upper right', ncol=2, fontsize=6.4, handlelength=1.0, columnspacing=0.45)
    ax.grid(True, axis='y')
    panel_title(ax, 'f', 'RMS difference vs. UFreckles', fs=8.3)
    return fig


# ---------------------------------------------------------------------------
# Supplementary Figure S1: Idealized linear spatial response
# ---------------------------------------------------------------------------
def figs1():
    t = p.df('ideal_response').query('period<=150')
    fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.75), sharey=True)
    fig.subplots_adjust(left=0.088, right=0.980, top=0.77, bottom=0.18, wspace=0.20)
    styles = [('affine', C_GRY, '--'), ('plane', C_PLN, ':'), ('field', C_BLU, (0, (5.5, 2.0))), ('cubic', C_BLK, '-.')]
    for ax, angle, letter in zip(axes, [0, 60], 'ab'):
        q = t[t.theta == angle].sort_values('period')
        ax.axvspan(20, 40, color='#eceff2', alpha=0.85, zorder=0)
        ax.axhline(1.0, color='#777777', lw=0.65, ls=':')
        for col, color, ls in styles:
            ax.plot(q.period, q[col], color=color, ls=ls, lw=1.30)
        ax.set(xlim=(20, 150), xticks=[20, 40, 60, 80, 100, 125, 150], ylim=(-0.10, 1.12),
               yticks=[0, 0.25, 0.5, 0.75, 1.0], xlabel='Wavelength (px)')
        ax.grid(True)
        panel_title(ax, letter, f'Wave normal at {angle}°')
    axes[0].set_ylabel('Signed response')
    h = [Line2D([0], [0], color=c, ls=ls, lw=1.35) for _, c, ls in styles]
    fig.legend(h, ['Affine', 'Plane', 'Affine + prediction', 'Cubic projection'],
               ncol=4, bbox_to_anchor=(0.534, 0.995), loc='upper center', frameon=True, edgecolor='#bbbbbb', fontsize=8.1)
    return fig


def build(lang, names):
    folder = DEST / LANG[lang]
    art = folder / 'Figures'
    preview = TMP / lang / 'view'
    for d in (art, preview):
        d.mkdir(exist_ok=True, parents=True)

    funcs = {
        'Fig01': fig01,
        'Fig02': fig02,
        'Fig03': fig03,
        'Fig04': fig04,
        'Fig05': fig05,
        'Fig06': fig06,
        'Fig07': fig07,
        'Fig08': fig08,
        'FigS1': figs1,
        'abstract': graphical_abstract,
    }
    with p.mpl.rc_context(style_rc(lang)):
        for tag, fun in funcs.items():
            if names and tag not in names:
                continue
            fig = fun()
            if lang == 'zh':
                translate_fig(fig)
            if tag == 'abstract':
                pdf_path = folder / ('图文摘要.pdf' if lang == 'zh' else 'Graphical_abstract.pdf')
                fig.savefig(pdf_path, dpi=600, bbox_inches='tight', pad_inches=0.04,
                            metadata={'Creator': 'Matplotlib', 'Title': 'Graphical abstract', 'CreationDate': None})
                with fitz.open(pdf_path) as doc:
                    doc[0].get_pixmap(dpi=600, alpha=False).save(preview / 'abstract.png')
                    if lang == 'zh':
                        doc[0].get_pixmap(dpi=600, alpha=False).save(art / '图文摘要.png')
            else:
                pdf_path = art / (tag + '.pdf')
                fig.savefig(pdf_path, dpi=600, bbox_inches='tight', pad_inches=0.04,
                            metadata={'Creator': 'Matplotlib', 'Title': tag, 'CreationDate': None})
                with fitz.open(pdf_path) as doc:
                    doc[0].get_pixmap(dpi=600, alpha=False).save(art / (tag + '.png'))
                    doc[0].get_pixmap(dpi=220, alpha=False).save(preview / (tag + '.png'))
            plt.close(fig)
            print(lang, tag, flush=True)


if __name__ == '__main__':
    args = sys.argv[1:]
    if '--require-raw' in args:
        REQUIRE_RAW = True
        args = [a for a in args if a != '--require-raw']
    langs = [l for l in ('en', 'zh') if f'--{l}' in args] or ['en', 'zh']
    names = [a for a in args if not a.startswith('--')]
    for l in langs:
        build(l, names)
