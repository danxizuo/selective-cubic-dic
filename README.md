# Selective cubic residual fitting for axial strain measurement in GPU-accelerated digital image correlation

Xizuo Dan, Mingwei Wang and Yonghong Wang

[Download Supplementary material S2 (v1.0.0, 24.9 MB)](https://github.com/danxizuo/selective-cubic-dic/releases/download/v1.0.0/Supplementary_material_S2.zip) · [Version record](https://github.com/danxizuo/selective-cubic-dic/releases/tag/v1.0.0) · [Reproduction instructions](S2/README.md)

This repository contains the measurements and code for estimating axial strain from digital image correlation. The method uses the affine solution to select a subset of measurement points for a cubic fit to the image residual.

## Data files

The [per-image results and timing trials](S2/runs/olen/) cover synthetic deformation bands, DIC Challenge and BUAA images, rigid translations and tensile tests on AA5086 aluminium and a perforated PMMA plate. The [evaluation plan](S2/olen/protocol.md) identifies the data used during development. The [earlier measurements](S2/runs/v2/) are included for comparison.

The [C++ and CUDA source files](S2/olen/) implement the CPU and GPU calculations. The [reproduction instructions](S2/README.md#numerical-records) identify the input files for each table and figure.

## Check the results

Run the following commands in the extracted S2 archive or in the `S2` directory of a fresh clone. The recorded results can be checked on a CPU. The reported calculations used 64-bit Python 3.14.

```shell
python -m pip install -r requirements_olen.txt
python -m olen.check_results --manifest
python -m olen.revision_v2.verify_examples --analytic
python -m olen.tables
python -m olen.submission_v4.rebuild
```

These commands verify the file digests, recompute the principal statistics and rebuild 15 tables, Figs. 1–3 and Fig. S1. The tables are written to `tmp/olen/submission_v4/tables.json`. The figure files are written to `output/OLEN_submission_v4/Figures/`.

Figures 4–8 use original images from the [data providers](S2/README.md#input-sources-and-attribution). The [full instructions](S2/README.md) describe how to obtain those images and repeat the measurements. Use a separate working copy when repeating the timing trials, as they replace the recorded times.

## Citation

Dan X, Wang M, Wang Y. Code and numerical data for selective cubic residual fitting for axial strain measurement in GPU-accelerated digital image correlation. Version 1.0.0. GitHub, 2026. [https://github.com/danxizuo/selective-cubic-dic/releases/tag/v1.0.0](https://github.com/danxizuo/selective-cubic-dic/releases/tag/v1.0.0).

This work was supported by the National Natural Science Foundation of China under grant 52375536.
