# Three-Filters-to-Normal (3F2N, RA-L 2021) - CPU replication image.
#
# Builds the C++ library (c_code, upstream CMakeLists, target tftn_static, AVX2/FMA),
# a small headless evaluation driver (docker/tftn_eval.cpp) and installs GNU Octave
# to run the MATLAB reference (matlab_code/demo.m) headlessly.
#
# Build:  docker build -t osrr/ruirangerfan__three-filters-to-normal:demo .
# Run:    docker run --rm osrr/ruirangerfan__three-filters-to-normal:demo
#         (add -e NVIDIA_VISIBLE_DEVICES=void on hosts whose default runtime is nvidia;
#          add -v "$PWD/out:/out" -e TFTN_OUTPUT_DIR=/out to keep the normal maps as PNG)
#
# The default command (docker/run_demo.sh) evaluates the bundled frames
# (matlab_code/torusknot and c_code/data/android, 640x480 depth + ground-truth normals)
# and prints "[demo] RESULT: PASS|FAIL". The CUDA code (cuda_code) is not built.
# Note: upstream compiles with -march=native, so the image targets the build host's CPU
# (AVX2 + FMA required).

FROM ubuntu:22.04

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake libopencv-dev libeigen3-dev octave octave-image \
    && rm -rf /var/lib/apt/lists/*

COPY . /tftn
WORKDIR /tftn

RUN cmake -S c_code -B /opt/tftn_build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /opt/tftn_build --target tftn_static -j3 \
    && g++ -std=c++17 -O3 -march=native -mfma -I c_code/include \
        $(pkg-config --cflags opencv4) docker/tftn_eval.cpp /opt/tftn_build/libtftn.a \
        $(pkg-config --libs opencv4) -o /usr/local/bin/tftn_eval \
    && mkdir -p /tftn_data \
    && ln -s /tftn/matlab_code/torusknot /tftn_data/torusknot \
    && ln -s /tftn/c_code/data/android /tftn_data/android \
    && chmod 755 docker/run_demo.sh \
    && useradd -m -u 1000 tftn

USER tftn
CMD ["/tftn/docker/run_demo.sh"]
