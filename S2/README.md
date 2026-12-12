# Supplementary material S2

Selective cubic residual fitting for axial strain measurement in GPU-accelerated digital image correlation

Xizuo Dan, Mingwei Wang and Yonghong Wang. Correspondence to danxizuo@ahu.edu.cn.

## Check the recorded results

Extract the archive into an empty directory. Use that directory as the working directory for every command below. Keep an unmodified copy of the ZIP. Regenerating the files replaces the working copies of the tables and timing records.

The archived numerical records are sufficient to verify the results, rebuild the six main tables and nine supplementary tables, and draw Figs. 1–3 and S1. This step runs on a CPU. The reported environment used 64-bit CPython 3.14.0. Package versions are listed in requirements_olen.txt.

Run the file check on the freshly extracted archive. The last command writes the tables to tmp/olen/submission_v4/tables.json, the figures to output/OLEN_submission_v4/Figures and a comparison of the 0° band profile with Star 6 timings to tmp/olen/submission_v4/Graphical_abstract.pdf. Times New Roman was used for the figures.

```text
python -m pip install -r requirements_olen.txt
python -m olen.check_results --manifest
python -m olen.revision_v2.verify_examples --analytic
python -m olen.tables
python -m olen.submission_v4.rebuild
```

The first check verifies the SHA-256 digests of all supplied files, reads the original analysis plan and recalculates key statistics, including the 32-texture bootstrap, point counts, gauge and closure comparisons and median timings. Run Python with assertions enabled. The analytic checks cover Eqs. (8) and (S6), the sampled-grid reference in Fig. 3d and the Star 6 statistics.

Figs. 4–8 include photographs or speckle images obtained from the providers listed below. To draw all nine figures, obtain those inputs, then repeat the last step with the image option. This step stops if a required input is missing.

```text
python -m olen.datasets public profiles buaa real
python -m olen.submission_v4.rebuild --with-images
```

The calculation routines in olen/revision_v2 are reused by the current scripts. For the table numbers, headings and notes in the paper, use tmp/olen/submission_v4/tables.json. The intermediate file tmp/olen/tables.json includes additional comparisons with earlier identifiers.

## Recompute the image measurements

The CUDA and multithreaded CPU calculations share a C++ implementation. The tested system used Windows 11 x64, Visual Studio 2022 Professional, CUDA Toolkit 11.8 and an RTX 4080 with compute capability 8.9. Source and build commands are included. Adapt the compiler setup paths and target architecture if required. An x64 Visual Studio developer shell supplies the compiler environment. The two CUDA build scripts target sm_89. The OpenMP path uses AVX2. The selected radii are compile-time parameters and the grid step is a runtime argument.

Use a fresh extraction to keep cached calculations separate from another configuration. These commands build the current solver, the helper for input preparation and the earlier implementation needed for the development controls. The last command also runs a small, independent example that uses a different interpolant. Only the shared libraries built from engine.cu and strain_gpu.cu are used for the reported comparisons.

```text
.\olen\compile.cmd
.\olen\prepare.cmd
.\build_gpu.cmd
```

The next commands fetch and check the third-party inputs, generate the controlled speckles and run the image calculations. The downloader reuses existing verified inputs. Allow several GB for the original public files, generated images and intermediate arrays. The initial image generation uses six processes.

```text
python -m olen.datasets public profiles buaa real
python -m olen.scenes
python -m olen.collect primary sweep scale public
python -m olen.width
python -m olen.scores
python -m olen.allocation
python -m olen.aar
python -m olen.nulls
python -m olen.measured_texture
python -m olen.physical
python -m olen.gauge
python -m olen.verification
python -m olen.transfer
python -m olen.illustration_data
python -m olen.report_data
python -m olen.tables
python -m olen.submission_v4.rebuild --with-images
python -m olen.check_results
```

For a controlled-image calculation without external downloads, run olen.scenes and then olen.collect primary. Files named scene_*.npz and fits_*.npz are generated under tmp/olen. The collector checks the frozen source digests, tests the CUDA decision against a NumPy implementation and records independent convergence codes. The complete table workflow also reads results from the other data sources. The assessment uses the default double-precision calculation. The mixed variant changes image storage, image gradients, interpolation and spline preparation. Reductions and matrix solutions remain in double precision.

To repeat the timing measurements, run the following commands separately, with the machine free of competing GPU jobs. The first command replaces time_*.csv, environment.json and resources.csv. The archive contains the original timing trials for comparisons across machines. Numerical tolerances in the verification script describe the reported setup. A different device, compiler or OpenCV version can affect convergence near a cutoff.

```text
python -m olen.latency
python -m olen.report_data timings
python -m olen.tables
python -m olen.submission_v4.rebuild --tables-only
```

The profiling example is python -m olen.profile_once. It requires the compiled libraries and input images. The occupancy limits are derived from CUDA resource queries. No hardware-counter measurement is included.

## Input sources and attribution

Obtain the original images directly from the providers. The archive contains code and derived data. Fig. 7a transposes and annotates frame 120 of mac01. Fig. 8a downsamples frame 0 of CLOVER and overlays the measurement region and scale. The released numerical measurements, error summaries and plots were calculated from these images. Image crops, transpositions, imposed digital displacements and reference conventions are described in Supplementary material S1, Sections S3, S5 and S6.

- [DIC Challenge](https://idics.org/challenge/) by iDICs and the Society for Experimental Mechanics. Cite [Reu et al., 2018](https://doi.org/10.1007/s11340-017-0349-0) and [Reu et al., 2022](https://doi.org/10.1007/s11340-021-00806-6). If the host requires an interactive download, obtain the files listed in olen/datasets.py from [version 1.0](https://drive.google.com/drive/folders/1tNUKPJ7UJOm23JhERtkrIy5gSBiwV3Dj) and [version 2.0](https://drive.google.com/drive/folders/1ASWZZZjV1SPnjiFncb5ofOtfrrRfFhSw). Place each workbook or unopened ZIP in external/idics under its listed name and repeat the downloader. The selected cases are defined in olen/collect.py. Star 2 checks a duplicate only. Sample 16 is read from external/Sample16.zip.
- [ZHAOJH-BUAA DIC benchmark](https://github.com/ZHAOJH-BUAA/dic-benchmark-dataset/tree/0cda5a3dadeeb4e19a8a709f4768dece555842b6). The pinned revision identifies the distribution in external/buaa.zip. Group 6 duplicates the Star 2 pair. The disputed extension label is kept separate.
- [Reyne and Manach, AA5086 tensile tests, 2018](https://doi.org/10.5281/zenodo.1312836), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Files are read from external/1312836. The original images are registered in consecutive and skip-one pairs. The archive reports new displacements, axial estimates and agreement statistics.
- [Réthoré and Seghir, CLOVER PMMA experiment, 2023](https://doi.org/10.5281/zenodo.7564984), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Files are read from external/7564984. We differentiate the authors' [UFreckles](https://doi.org/10.5281/zenodo.1433776) displacement solution on the supplied triangles and resample it on the measurement grid.

## Numerical records

The main output directory is runs/olen. CSV files use UTF-8. Image coordinates and displacements are in pixels. Strain errors and disagreements in result columns are in microstrain, with squared quantities in squared microstrain. In the pointwise NPZ files and precision and QR comparisons, axial slopes and their differences are dimensionless unless the field name gives a unit. Time columns are in milliseconds. Empty cells indicate an unavailable comparison, including zero eligible points.

Figure 1 uses sample_band30_4.npz, synthetic texture 31001 and band_profiles.csv. Table 1 and Fig. 2 draw on controlled.csv, controlled_selection.csv, budget_summary.csv, rank.csv and band_profiles.csv. Select scope common in controlled.csv. The error is calculated on 551 interior points per image pair, while the work fraction counts 651 requested points per grid.

Figure 3 uses width.csv and width_summary.csv. The imposed axial peak is 2% above the common affine background. The difference column is Selective minus the comparator. The two upper panels reverse this sign and the interval endpoints to show the reduction in RMSE. Panel (d) evaluates the analytic centred-difference reference curves on the actual sampled interior grid nodes within 5 px of the band centre line across the 16 texture offsets recorded in width.csv. The fixed-peak fields and width parameters are specified in olen/width_plan.md.

Tables 2–4 draw on wide.csv, aar.csv, scale.csv and ablation.csv. Table 5 and Fig. 4 use public.csv, challenge_profiles.csv and k250_rows.csv (plus raw Sample 14 and Sample 15 reference images when downloaded).

Table 6 and Fig. 5 use wave.csv for the columnwise fit allocation and median harmonic response of the 55 Star 6 columns with wavelengths from 40 up to 80 px, time_Star6_deformed.csv for the stage-by-stage median frame times on all 392 columns (16,856 nodes), and timing_summary.csv for wall-time scaling across L5, K250, Star 4, Star 6 and CLOVER 70 (plus the raw Star 6 reference image when downloaded). Selective and Dense use the same binary64 implementation. The fractional time reduction is one minus the ratio of their median frame times. The paired differences are a separate statistic in timing_contrasts.csv.

Figure 6 uses stage.csv and measured_texture.csv (plus the raw Sample 16 translation-stage image when downloaded). Figure 7 uses aa120.npz, gauge_summary.csv and the three aa_*_triples.csv files (plus AA5086 mac01 frame 120 when downloaded). Figure 8 uses clover70.npz and clover.csv (plus CLOVER frame 0 when downloaded). Supplementary Fig. S1 uses ideal_response.csv.

Table S1 uses precision.csv. Tables S2–S4 use controlled.csv, rank.csv and stage.csv. Tables S5–S7 use the AA5086 gauge and three-frame records and clover.csv. Tables S8 and S9 use the 30 randomized rounds following five warm-up runs in each time_*.csv file. Additional controls, paired confidence intervals, failure counts, resource use and stage times are retained in the data files.

To additionally recompute the 64 axis-aligned controlled pairs and Star 6 on a CUDA device after compiling the calculation libraries and obtaining the public and controlled images, run python -m olen.revision_v2.verify_examples.

A denotes Affine, A-V3 or V3 denotes Plane, Q-CD denotes the quadratic displacement difference, C-iter denotes iterative cubic registration, field or proxy denotes Grid, proposed or selected denotes Selective, and dense denotes Dense. In the older development tables legacy and cluster denote Curvature and Strip. In the newer files the corresponding labels are curvature and previous. A selected flag in a point array records whether an image fit was made. Consult the field definitions in the producing script for that array.

The pre-evaluation plan is olen/protocol.md. The local record in runs/olen/locked.json identifies the original sources. After testing, two input and roundoff guards were added to the host code. The original files are under olen/locked_src and the changes are documented in runs/olen/guards.json. The algorithm, thresholds and evaluation split are unchanged. The remaining scripts make the derived comparisons and figures. The archive contains source code and numerical data only. No compiled program or raw third-party image is required for the recorded-result workflow.
