// Headless evaluation of the 3F2N C++ implementation (c_code/include/tftn).
//
// For every dataset directory given on the command line (layout as in the
// repo: params.txt, depth/000001.bin, normal/000001.png) this program
//   1. loads the 640x480 float depth image and the 16-bit ground-truth normals,
//   2. builds the organised point cloud (X, Y, Z) exactly like matlab_code/demo.m,
//   3. runs TFTN() with every gradient / third-filter combination of the paper
//      (FD, Sobel, Scharr, Prewitt x mean / median, plus the 4-neighbour variants),
//   4. reports the average angular error e_A (degrees), e_P (share of pixels
//      with error < 10/20/30 deg) and the single-thread runtime (ms per frame),
//   5. writes the FD-Median normal map as a 16-bit PNG to $TFTN_OUTPUT_DIR
//      (if that variable is set).
//
// Usage: tftn_eval <dataset_dir> [<dataset_dir> ...]

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "tftn/tftn.h"

namespace {

constexpr int kWidth = 640;
constexpr int kHeight = 480;
constexpr int kRuns = 50;

struct Method {
  const char *name;
  TFTN_METHOD id;
};

const std::vector<Method> kMethods = {
    {"FD-Mean (4_8)", R_MEANS_4_8},
    {"FD-Median (4_8)", R_MEDIAN_STABLE_4_8},
    {"FD-Mean (4)", R_MEANS_4},
    {"FD-Median (4)", R_MEDIAN_4},
    {"Sobel-Mean", R_MEANS_SOBEL},
    {"Sobel-Median", R_MEDIAN_SOBEL},
    {"Scharr-Mean", R_MEANS_SCHARR},
    {"Scharr-Median", R_MEDIAN_SCHARR},
    {"Prewitt-Mean", R_MEANS_PREWITT},
    {"Prewitt-Median", R_MEDIAN_PREWITT},
};

bool LoadDepth(const std::string &path, cv::Mat &depth) {
  depth.create(kHeight, kWidth, CV_32FC1);
  std::ifstream fs(path, std::ios::binary);
  if (!fs) return false;
  fs.read(reinterpret_cast<char *>(depth.data),
          static_cast<std::streamsize>(sizeof(float)) * kWidth * kHeight);
  return static_cast<bool>(fs);
}

struct Score {
  double ea = 0;
  double ep10 = 0, ep20 = 0, ep30 = 0;
  long valid = 0, skipped = 0;
};

// Same metric as evaluation() in matlab_code/demo.m: angle between unit
// vectors, folded into [0, 90] deg, background (Z == 1) and 1-pixel border
// excluded, NaN errors dropped.
Score Evaluate(const cv::Mat &est, const cv::Mat &gt, const cv::Mat &depth) {
  Score s;
  long n10 = 0, n20 = 0, n30 = 0;
  for (int v = 1; v < kHeight - 1; ++v) {
    for (int u = 1; u < kWidth - 1; ++u) {
      if (depth.at<float>(v, u) == 1.0f) continue;
      cv::Vec3f n = est.at<cv::Vec3f>(v, u);
      const double norm = cv::norm(n);
      const cv::Vec3d g = gt.at<cv::Vec3d>(v, u);
      if (!(norm > 0) || !std::isfinite(norm)) {
        ++s.skipped;
        continue;
      }
      double c = (n[0] * g[0] + n[1] * g[1] + n[2] * g[2]) / norm;
      c = std::max(-1.0, std::min(1.0, c));
      double a = std::acos(c);
      if (a > M_PI / 2) a = M_PI - a;
      a *= 180.0 / M_PI;
      s.ea += a;
      ++s.valid;
      if (a <= 10) ++n10;
      if (a <= 20) ++n20;
      if (a <= 30) ++n30;
    }
  }
  if (s.valid > 0) {
    s.ea /= static_cast<double>(s.valid);
    s.ep10 = static_cast<double>(n10) / s.valid;
    s.ep20 = static_cast<double>(n20) / s.valid;
    s.ep30 = static_cast<double>(n30) / s.valid;
  }
  return s;
}

void WriteNormalPng(const cv::Mat &est, const std::string &path) {
  cv::Mat out(est.rows, est.cols, CV_16UC3);
  for (int v = 0; v < est.rows; ++v) {
    for (int u = 0; u < est.cols; ++u) {
      cv::Vec3f n = est.at<cv::Vec3f>(v, u);
      const float norm = static_cast<float>(cv::norm(n));
      if (norm > 0 && std::isfinite(norm)) n /= norm;
      if (n[2] < 0) n = -n;
      out.at<cv::Vec3w>(v, u) = cv::Vec3w(
          cv::saturate_cast<ushort>((n[2] + 1) * 32767.5),
          cv::saturate_cast<ushort>((n[1] + 1) * 32767.5),
          cv::saturate_cast<ushort>((n[0] + 1) * 32767.5));
    }
  }
  cv::imwrite(path, out);
}

bool RunDataset(const std::string &dir, const char *out_dir) {
  double fx, fy, cx, cy;
  int nfrm;
  FILE *f = std::fopen((dir + "/params.txt").c_str(), "r");
  if (f == nullptr || std::fscanf(f, "%lf %lf %lf %lf %d", &fx, &fy, &cx, &cy, &nfrm) != 5) {
    std::cerr << "[eval] cannot read " << dir << "/params.txt" << std::endl;
    if (f != nullptr) std::fclose(f);
    return false;
  }
  std::fclose(f);
  // demo.m uses 1-based pixel coordinates (u - cx); shift to 0-based like c_code/example/demo.cpp.
  cv::Matx33d K(fx, 0, cx - 1, 0, fy, cy - 1, 0, 0, 1);

  cv::Mat depth;
  if (!LoadDepth(dir + "/depth/000001.bin", depth)) {
    std::cerr << "[eval] cannot read depth in " << dir << std::endl;
    return false;
  }
  cv::Mat gt16 = cv::imread(dir + "/normal/000001.png", cv::IMREAD_UNCHANGED);
  if (gt16.empty() || gt16.type() != CV_16UC3) {
    std::cerr << "[eval] cannot read 16-bit ground truth in " << dir << std::endl;
    return false;
  }
  cv::Mat gt(kHeight, kWidth, CV_64FC3);
  for (int v = 0; v < kHeight; ++v) {
    for (int u = 0; u < kWidth; ++u) {
      const cv::Vec3w p = gt16.at<cv::Vec3w>(v, u);  // BGR
      cv::Vec3d n(p[2] / 65535.0 * 2 - 1, p[1] / 65535.0 * 2 - 1, p[0] / 65535.0 * 2 - 1);
      gt.at<cv::Vec3d>(v, u) = n / cv::norm(n);
    }
  }

  cv::Mat range(kHeight, kWidth, CV_32FC3);
  long fg = 0;
  for (int v = 0; v < kHeight; ++v) {
    for (int u = 0; u < kWidth; ++u) {
      const float z = depth.at<float>(v, u);
      if (z != 1.0f) ++fg;
      range.at<cv::Vec3f>(v, u) = cv::Vec3f(static_cast<float>((u - K(0, 2)) * z / fx),
                                            static_cast<float>((v - K(1, 2)) * z / fy), z);
    }
  }
  std::printf("[eval] dataset %s: fx=%.0f fy=%.0f cx=%.0f cy=%.0f, foreground pixels %ld\n",
              dir.c_str(), fx, fy, cx, cy, fg);
  std::printf("[eval] %-16s %8s %8s %8s %8s %10s %8s\n", "method", "eA(deg)", "eP10", "eP20",
              "eP30", "t(ms)", "invalid");

  for (const Method &m : kMethods) {
    cv::Mat result;
    TFTN(range, K, m.id, &result);  // warm-up
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < kRuns; ++r) TFTN(range, K, m.id, &result);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / kRuns;
    const Score s = Evaluate(result, gt, depth);
    std::printf("[eval] %-16s %8.3f %8.4f %8.4f %8.4f %10.3f %8ld\n", m.name, s.ea, s.ep10, s.ep20,
                s.ep30, ms, s.skipped);
    if (out_dir != nullptr && m.id == R_MEDIAN_STABLE_4_8) {
      std::string base = dir;
      while (!base.empty() && base.back() == '/') base.pop_back();
      base = base.substr(base.find_last_of('/') + 1);
      WriteNormalPng(result, std::string(out_dir) + "/" + base + "_fd_median_normal.png");
    }
  }
  return true;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    std::cerr << "usage: " << argv[0] << " <dataset_dir> [<dataset_dir> ...]" << std::endl;
    return 2;
  }
  const char *out_dir = std::getenv("TFTN_OUTPUT_DIR");
  bool ok = true;
  for (int i = 1; i < argc; ++i) ok = RunDataset(argv[i], out_dir) && ok;
  return ok ? 0 : 1;
}
