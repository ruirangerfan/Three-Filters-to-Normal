---
venue: RAL
year: 2021
repo: ruirangerfan__Three-Filters-to-Normal
url: https://github.com/ruirangerfan/Three-Filters-to-Normal
commit: 841dda9
paper: "Three-Filters-to-Normal: An Accurate and Ultrafast Surface Normal Estimator"
languages: C++, MATLAB, CUDA
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.sh, docker/tftn_eval.cpp, docker/octave/run_demo_octave.m, docker/octave/nanmedian.m, docker/octave/nanmean.m
base_image: ubuntu:22.04
gpu_required: "no"
data: bundled (2 frames, 640x480 depth + ground-truth normals)
demo: C++ library (all 10 gradient/mean/median variants) and MATLAB demo.m under Octave on the 2 bundled frames; e_A, e_P and single-thread runtime vs ground truth
run_command: docker build -t osrr/ruirangerfan__three-filters-to-normal:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/ruirangerfan__three-filters-to-normal:demo
result: partial
result_detail: "bundled torusknot/android frames: C++ FD-Mean/FD-Median e_A 3.48/2.82 and 2.40/1.95 deg, Octave demo.m 3.48/2.84 and 2.40/1.87 deg; median beats mean (8-neighbour variant only) and FD beats Sobel/Scharr/Prewitt as in paper; 1.5/3.6 ms per frame single thread (paper 3.7/11.0 ms); 3F2N easy/medium/hard datasets not run (Google Drive folder 404)"
fixes: own C++ driver (example/demo.cpp does not compile and opens imshow windows); build only target tftn_static; Octave runner moving demo.m local functions first and dropping plots; nanmedian/nanmean shims for Octave
image_size: 1.45 GB
build_minutes: 4
work_minutes: 35
date: "2026-12-18"
---

## Summary

3F2N estimates surface normals from a depth image with three filters: an image-gradient kernel on the inverse depth
gives nx, ny; nz is estimated from the 8 neighbours and combined by a mean or median filter. The repo has MATLAB,
C++ (AVX2) and CUDA code plus two bundled 640x480 frames with ground-truth normals. The Docker image builds the C++
library, evaluates every filter variant on both frames with a small headless driver, and runs the MATLAB reference
`demo.m` under GNU Octave. C++ and Octave agree closely (FD-Mean e_A 3.476 vs 3.477 deg on torusknot) and the
paper's qualitative findings hold (median < mean error by 0.45-0.66 deg; FD best gradient filter). The paper's
benchmark datasets (3F2N easy/medium/hard) could not be fetched: the Google Drive folder returns 404. CPU only;
the CUDA code was not built (host GPU unavailable).

## Repository

- `matlab_code/demo.m` + `torusknot/` frame; `c_code/` (library `include/tftn/tftn.cpp`, `data/android/` frame,
  non-building `example/demo.cpp`, EXR-based `CmakeExample/`); `cuda_code/` (CUDA texture-reference code).
- HEAD 841dda9 ("make complie dont depend on python"). No Dockerfile, no ROS, no neural networks.

## Steps

1. Read README, CMakeLists, `tftn.h/.cpp`, `demo.m`, paper. `c_code/CMakeLists.txt` builds only libraries
   (`tftn_static`, `tftn_dynamic`, OpenEXR readers); `example/demo.cpp` is not built and uses undeclared
   `range_image`, `result`, `output`, then `cv::imshow`/`waitKey` (not headless). Bundled depth background is
   Z = 1 (not 0 as the example assumes).
2. Wrote `docker/tftn_eval.cpp`: loads `params.txt`, depth `.bin`, 16-bit GT PNG; builds (X, Y, Z) like `demo.m`
   (cx, cy shifted to 0-based as in the example); runs `TFTN()` for FD-Mean/Median (`R_*_4_8`), 4-neighbour
   variants, Sobel/Scharr/Prewitt mean/median; metric identical to `demo.m` `evaluation()` (angle folded to [0, 90],
   background and 1-px border masked); timing = mean of 50 runs after warm-up, single thread.
3. `demo.m` under Octave: its local functions are at the end of the script (Octave needs them before use) and it
   calls `nanmedian`/`nanmean` (not in Octave core). `docker/octave/run_demo_octave.m` reads demo.m, writes a temp
   script with functions first, `clear all`/`clc`/Visualization removed, dataset and filter substituted; shims
   `nanmedian.m`/`nanmean.m` added. Upstream files untouched.
4. `Dockerfile` (ubuntu:22.04, apt OpenCV 4.5.4, Octave 6.4): `cmake --build --target tftn_static -j3` (only
   `-Wregister` warnings from `sse_mathfun.h`), link driver, non-root user. Built first time (~4 min, mostly apt).
   All containers run with `--cpus=3`, builds with `-j3`, `-e NVIDIA_VISIBLE_DEVICES=void`.
5. Tried to list the paper's dataset folder (Google Drive `1TLj033oV0aplLE6xcQaSRcZpggDVTCHY`) with gdown
   (no account): `DownloadError ... (status code 404)`. Benchmark not run.

## Result

```
[eval] dataset /tftn_data/torusknot: fx=1400 fy=1380 cx=350 cy=200, foreground pixels 83092
[eval] method            eA(deg)     eP10     eP20     eP30      t(ms)  invalid
[eval] FD-Mean (4_8)       3.476   0.9200   0.9644   0.9825      1.506        0
[eval] FD-Median (4_8)     2.819   0.9397   0.9769   0.9903      3.579        0
[eval] FD-Mean (4)         3.214   0.9297   0.9651   0.9844      0.885        0
[eval] FD-Median (4)       3.220   0.9302   0.9677   0.9838      1.663        0
[eval] Sobel-Mean          3.697   0.9114   0.9622   0.9813      1.447        0
[eval] Sobel-Median        3.006   0.9310   0.9759   0.9913      3.524        0
[eval] Scharr-Mean         3.666   0.9127   0.9621   0.9814      1.446        0
[eval] Scharr-Median       2.994   0.9318   0.9752   0.9909      3.567        0
[eval] Prewitt-Mean        3.757   0.9092   0.9612   0.9811      1.430        0
[eval] Prewitt-Median      3.062   0.9293   0.9751   0.9914      3.533        0
[eval] dataset /tftn_data/android: fx=1400 fy=1380 cx=320 cy=260, foreground pixels 72539
[eval] FD-Mean (4_8)       2.399   0.9544   0.9757   0.9845      1.371        0
[eval] FD-Median (4_8)     1.948   0.9714   0.9813   0.9888      2.892        0
[eval] FD-Mean (4)         2.143   0.9569   0.9726   0.9826      0.845        0
[eval] FD-Median (4)       2.335   0.9586   0.9742   0.9843      1.363       78
[eval] Sobel-Mean          2.690   0.9487   0.9709   0.9804      1.353        0
[eval] Sobel-Median        2.053   0.9680   0.9800   0.9879      2.881        0
[eval] Scharr-Mean         2.660   0.9488   0.9712   0.9809      1.387        0
[eval] Scharr-Median       2.067   0.9677   0.9798   0.9881      2.884        0
[eval] Prewitt-Mean        2.736   0.9471   0.9703   0.9797      1.397        0
[eval] Prewitt-Median      2.058   0.9676   0.9801   0.9878      2.907        0
[demo] MATLAB reference matlab_code/demo.m under GNU Octave
[octave] torusknot  FD-median eA = 2.842 deg  eP(30,25,20,15,10,5) = [0.9877 0.982 0.974 0.9608 0.9411 0.8988]
[octave] torusknot  FD-mean   eA = 3.477 deg  eP(30,25,20,15,10,5) = [0.9825 0.9758 0.9644 0.9467 0.92 0.8748]
[octave] android    FD-median eA = 1.873 deg  eP(30,25,20,15,10,5) = [0.9874 0.9837 0.9809 0.9778 0.9701 0.9553]
[octave] android    FD-mean   eA = 2.398 deg  eP(30,25,20,15,10,5) = [0.9845 0.9812 0.9757 0.9665 0.9545 0.919]
[demo] RESULT: PASS
```

Comparison with the paper:
- Median vs mean: paper says FD-Median is 0.5-1.0 deg better than FD-Mean; here 0.66 (torusknot) and 0.45
  (android) deg.
- FD vs Sobel/Scharr/Prewitt: FD has the lowest e_A for both mean and median on both frames (paper Fig. 2).
- Single-thread CPU runtime (paper Table I, i7-8700K): FD-Mean 3.722 ms, FD-Median 10.973 ms; here 1.5 / 3.6 ms
  (torusknot), 1.4 / 2.9 ms (android) on this host. Mean is 2.1-2.4x faster than median (paper Table I ratio 2.9).
- Absolute e_A on these single frames (1.9-3.5 deg) lies between the paper's easy (FD-Mean 2.14 / FD-Median 1.66)
  and medium (6.66 / 5.69) dataset averages (Table III); not directly comparable.
- C++ and the MATLAB reference agree to 0.001 deg for the mean filter; the median differs by 0.02-0.08 deg
  (the SIMD C++ median and MATLAB's nanmedian handle invalid/outlier nz candidates differently).

Normal-map and error-map PNGs are written to `$TFTN_OUTPUT_DIR` when set (checked: 10 PNGs).

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/ruirangerfan__Three-Filters-to-Normal.git
cd ruirangerfan__Three-Filters-to-Normal
docker build -t osrr/ruirangerfan__three-filters-to-normal:demo .
mkdir -p out && chmod 777 out
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -v "$PWD/out:/out" -e TFTN_OUTPUT_DIR=/out \
    osrr/ruirangerfan__three-filters-to-normal:demo
```

## Limitations / notes

- Only the two bundled frames were evaluated; the paper's 3F2N easy/medium/hard datasets (Google Drive folder
  linked in the README) returned 404, and DIODE/ScanNet were not used. Hence `partial`.
- CUDA implementation not built or run (host GPU failed; no CPU path for `cuda_code`). The C++ and MATLAB paths are
  the CPU versions.
- Upstream CMake uses `-march=native -mfma`; the image is tuned to the build host and needs AVX2/FMA.
- `R_MEDIAN_4` leaves 78 non-finite normals on the android frame (counted as invalid, excluded from e_A).
- Not modified: any tracked file. `example/demo.cpp` stays broken upstream (undeclared variables); could be
  mentioned in a PR.

## Reviewer note (2026-12-18)
Verified against the run log: FD-Mean/FD-Median (4_8) e_A 3.476/2.819 (torusknot) and 2.399/1.948 (android); the Octave lines give 2.842/3.477 and 1.873/2.398; the run ends with `[demo] RESULT: PASS`. Upstream `c_code/example/demo.cpp` uses `range_image`, `result` and `output` (lines 44-53) without declaring them, and CMakeLists.txt:41 sets `-march=native`. Qualification of the summary: "median beats mean" holds for the 8-neighbour (4_8) variant only; with the 4-neighbour variant median is equal or worse (torusknot 3.220 vs 3.214, android 2.335 vs 2.143, with 78 non-finite normals for R_MEDIAN_4). Partial stands: only the 2 bundled frames were evaluated; the paper's 3F2N datasets were not.
