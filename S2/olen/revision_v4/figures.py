"""复用原图数据，调整图内文字和图 6、图 7 的坐标范围。"""
from unittest.mock import patch

from ..common import CACHE
from ..revision_v2 import figures

TEMP = CACHE / 'revision_v4'
TAGS = ('Fig02', 'Fig03', 'Fig05', 'Fig06', 'Fig07', 'Fig08')
LABELS = {
    'Dense limits (dashed)': ('Dense (dashed)', '全场拟合结果（虚线）'),
    'Central response (%)': ('Central response (%)', '中心响应 (%)'),
    'Star 6 amplitude recovery': ('Star 6 amplitude recovery', 'Star 6 幅值恢复率'),
    'Amplitude (%)': ('Amplitude (%)', '幅值恢复率 (%)'),
    'Null translation apparent strain': ('Apparent strain in rigid translation', '刚体平移下的表观应变'),
    'Central peak response at 0° and 75°': ('Central response by band orientation', '不同法向角下的中心响应'),
    '<40 px aliasing': ('Below 40 px', '波长小于 40 px'),
    '40–80 px:\n94.9% of nodes\n(66.6% of fits)': ('40–80 px\n94.9% of nodes\n(66.6% of fits)', '40～80 px\n94.9% 的测点入选\n占全部拟合点的 66.6%'),
    'Affine slope & Strip fits': ('Strip selection on the affine field', '仿射斜率场上的条带筛选点'),
}


def relabel(draw):
    def draw_with_labels():
        fig = draw()
        # 三个方向共用一个量程，显示最高点 6.05 mε。闭合图的两个坐标轴共用对数尺度。
        if draw.__name__ == 'fig06':
            for axis in fig.axes[2:5]:
                axis.set(ylim=(0, 6.45), yticks=[0, 2, 4, 6])
        if draw.__name__ == 'fig07':
            fig.axes[-1].set(xlim=(0.1, 30), ylim=(0.1, 30))
        for item in fig.findobj(figures.Text):
            text = item.get_text()
            for label, (new, _) in LABELS.items():
                if label in text:
                    item.set_text(text.replace(label, new))
        return fig
    return draw_with_labels


if __name__ == '__main__':
    names = {tag.lower(): relabel(getattr(figures, tag.lower())) for tag in TAGS}
    with patch.multiple(figures, DEST=TEMP, TMP=TEMP, LANG={'zh': 'zh', 'en': 'en'}, REQUIRE_RAW=True, **names), \
            patch.dict(figures.ZH_MAP, {en: zh for en, zh in LABELS.values()}):
        for lang in ('en', 'zh'):
            figures.build(lang, TAGS)
