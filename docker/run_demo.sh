#!/bin/bash
# Headless 3F2N demo: C++ (all filter variants, accuracy + single-thread runtime)
# and the MATLAB reference demo.m under Octave, on the two bundled frames.
set -u
DATA=${TFTN_DATA:-/tftn_data}
REPO=${TFTN_REPO:-/tftn}
LOG=$(mktemp -d)/demo.log

echo "[demo] C++ 3F2N (c_code/include/tftn) on bundled frames"
tftn_eval "$DATA/torusknot" "$DATA/android" | tee "$LOG"
cpp_status=${PIPESTATUS[0]}

echo "[demo] MATLAB reference matlab_code/demo.m under GNU Octave"
octave-cli --no-gui --quiet "$REPO/docker/octave/run_demo_octave.m" \
    "$REPO/matlab_code/demo.m" "$DATA" torusknot android | tee -a "$LOG"
oct_status=${PIPESTATUS[0]}

# PASS if both ran, every e_A is finite and FD-Median (8-neighbour) e_A is below 5 deg
# on both frames in C++ and Octave.
check=$(awk '
  /^\[eval\] dataset/ {n_ds++}
  /^\[eval\] FD-Median \(4_8\)/ {n_cpp++; if ($4+0 >= 5 || $4 == "nan") bad++}
  /^\[eval\]/ && $2 != "dataset" && $2 != "method" && ($0 ~ /nan/) {bad++}
  /^\[octave\].*FD-median/ {n_oct++; if ($6+0 >= 5 || $6 == "NaN") bad++}
  END {print (n_ds == 2 && n_cpp == 2 && n_oct == 2 && bad == 0) ? "ok" : "bad"}' "$LOG")

if [ "$cpp_status" -eq 0 ] && [ "$oct_status" -eq 0 ] && [ "$check" = ok ]; then
  echo "[demo] RESULT: PASS"
  exit 0
fi
echo "[demo] RESULT: FAIL (cpp=$cpp_status octave=$oct_status check=$check)"
exit 1
