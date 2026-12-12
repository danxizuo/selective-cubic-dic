# Selective cubic residual fitting for axial strain measurement in GPU-accelerated digital image correlation

Xizuo Dan, Mingwei Wang and Yonghong Wang

[Source code](src/) · [Numerical results](results/) · [Tables 1–6 and S1–S9](results/tables.md) · [Download v1.1.0](https://github.com/danxizuo/selective-cubic-dic/archive/refs/tags/v1.1.0.zip)

## Run the 0° band test

The example generates 64 image pairs, runs Grid, Selective and Dense, and prints the mean strain errors in Table 1. It uses a 31 × 31 px subset, 10 px grid spacing and a 20% fit limit.

Run these commands from the repository root in a Visual Studio 2022 x64 developer prompt. The tested system used Windows, Python 3.14, CUDA 11.8 and an RTX 4080. For a different GPU, set `CUDA_ARCH` to its CUDA architecture before building.

```bat
python -m pip install numpy==2.4.3 scipy==1.18.1
src\build.cmd
python src\example.py
```

Create a [Tracker](src/tracker.py) with the reference image and grid. Pass the target image and initial displacements to `frame()`. Use `result['out']` for axial strain and `result['selected']` for the cubic fit mask.

## Results

[synthetic.csv](results/synthetic.csv) contains the errors for the 640 synthetic pairs in Table 1. [band_width.csv](results/band_width.csv) covers the 768 fixed-peak pairs in Fig. 3. [translations.csv](results/translations.csv) covers the 420 imposed bands in Fig. 6. Strain RMSE is in microstrain. Peak strains and central responses are dimensionless.

[star6.csv](results/star6.csv) gives the fit count and amplitude ratios by column. Ratios are blank below 40 px. [timing.csv](results/timing.csv) gives the 30 trials per method and test condition in milliseconds. Frame time includes initialization and transfers.
