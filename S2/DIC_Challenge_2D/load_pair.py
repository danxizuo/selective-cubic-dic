"""读取本数据包的配对图像与一维参考值。依赖 numpy、Pillow。"""
from pathlib import Path
import csv
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent


def load_pair(case_id="Sample14_L5"):
    """返回参考图、目标图、参考剖面（若有）和配对表中的记录。数组用 [y, x] 索引。"""
    with (ROOT / "pairs.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = {row["case_id"]: row for row in csv.DictReader(f)}
    row = rows[case_id]

    def read_image(key):
        with Image.open(ROOT / row[key]) as im:
            if im.mode == "P":
                im = im.convert("L")
            return np.asarray(im, dtype=np.float32)

    ref, target = read_image("reference"), read_image("target")
    if case_id.startswith("Sample14_"):
        # 仅取共同覆盖区域。保留原图左上角坐标与像素间距。
        target = np.ascontiguousarray(target[:, :ref.shape[1]])
    if ref.shape != target.shape:
        raise ValueError("图像尺寸不一致，请核对原始文件")
    profile = None
    if row["profile"]:
        profile = np.genfromtxt(ROOT / row["profile"], delimiter=",", names=True,
                                encoding="utf-8-sig", dtype=float)
    return ref, target, profile, row


if __name__ == "__main__":
    for name in ("Sample14_L5", "Sample15_K250", "Star4_deformed", "Star4_noise"):
        f, g, curve, info = load_pair(name)
        print(name, "height, width =", f.shape, "component =", info["component"])
        if curve is not None:
            print("  ", curve.dtype.names, "valid =", int(curve["valid"].sum()))
