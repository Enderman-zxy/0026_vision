#include "ExitTagRecognizer.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include "Tag36h11Codes.h"
#include "maix_log.hpp"

namespace {

// 候选四边形几何门限（320x240 尺度）
constexpr double kMinAreaPx = 110.0;   // 允许远至 ~11x11px 的 TAG36H11 被检出
constexpr float kMinEdgePx = 9.0f;
constexpr float kAspectMin = 0.42f;    // 允许大角度斜视（约 +-55deg）
constexpr float kAspectMax = 1.0f / kAspectMin;
constexpr int kMaxCandidatesPerPass = 24;

// TAG36H11 最小汉明距离 h=11；常规最大容错 3 bit（随机误接受率 < 0.03%），
// 在边框干净且对比度明确、次优间隔 >= 3 时允许 4 bit 容错以挽救模糊/强光帧。
constexpr int kMaxHammingStandard = 3;
constexpr int kMaxHammingStrict = 4;

inline float sampleBilinear(const cv::Mat& gray, const cv::Point2f& p) {
  if (gray.empty() || gray.cols < 2 || gray.rows < 2 ||
      !std::isfinite(p.x) || !std::isfinite(p.y)) {
    return 0.0f;
  }
  const float x = std::clamp(p.x, 0.0f, static_cast<float>(gray.cols - 1) - 1e-3f);
  const float y = std::clamp(p.y, 0.0f, static_cast<float>(gray.rows - 1) - 1e-3f);
  const int x0 = static_cast<int>(x);
  const int y0 = static_cast<int>(y);
  const int x1 = std::min(x0 + 1, gray.cols - 1);
  const int y1 = std::min(y0 + 1, gray.rows - 1);
  const float fx = x - static_cast<float>(x0);
  const float fy = y - static_cast<float>(y0);
  const uchar* r0 = gray.ptr<uchar>(y0);
  const uchar* r1 = gray.ptr<uchar>(y1);
  return (r0[x0] * (1.0f - fx) + r0[x1] * fx) * (1.0f - fy) +
         (r1[x0] * (1.0f - fx) + r1[x1] * fx) * fy;
}

inline bool insideImg(const cv::Mat& img, const cv::Point2f& p, float m = 0.5f) {
  return p.x >= m && p.y >= m &&
         p.x <= static_cast<float>(img.cols - 1) - m &&
         p.y <= static_cast<float>(img.rows - 1) - m;
}

bool orderQuadClockwise(const std::vector<cv::Point2f>& quad,
                        std::vector<cv::Point2f>& out) {
  if (quad.size() != 4) return false;
  out.assign(4, cv::Point2f(0.f, 0.f));
  cv::Point2f center(0.f, 0.f);
  for (const auto& p : quad) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y)) return false;
    center += p;
  }
  center *= 0.25f;

  std::vector<std::pair<double, cv::Point2f>> ap;
  ap.reserve(4);
  for (const auto& p : quad) {
    ap.push_back({std::atan2(p.y - center.y, p.x - center.x), p});
  }
  std::sort(ap.begin(), ap.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });

  for (int i = 0; i < 4; ++i) {
    const cv::Point2f& a = ap[i].second;
    const cv::Point2f& b = ap[(i + 1) % 4].second;
    const cv::Point2f& c = ap[(i + 2) % 4].second;
    const float cross = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
    if (cross <= 1e-2f) return false;
  }

  int start = 0;
  float best = 1e30f;
  for (int i = 0; i < 4; ++i) {
    float sum = ap[i].second.x + ap[i].second.y;
    if (sum < best) {
      best = sum;
      start = i;
    }
  }
  for (int i = 0; i < 4; ++i) out[i] = ap[(start + i) % 4].second;
  return true;
}

// 36 位 6x6 位图顺时针旋转 90 度（MSB bit35 = (0,0), LSB bit0 = (5,5)）
uint64_t rotateCode90cw(uint64_t code) {
  uint64_t out = 0;
  for (int r = 0; r < 6; ++r) {
    for (int c = 0; c < 6; ++c) {
      int old_r = 5 - c;
      int old_c = r;
      int bit = static_cast<int>((code >> (35 - (old_r * 6 + old_c))) & 1ULL);
      out = (out << 1) | static_cast<uint64_t>(bit);
    }
  }
  return out;
}

// AprilTag-2 风格分块极值自适应反相二值化（暗像素 -> 255，亮像素 -> 0）
// 在 3x3 轻度平滑图上执行，并采用略偏暗阈值（dark_bias_pct < 50），
// 彻底杜绝平坦高斯噪声区域的 50% 椒盐渗流，使 findContours 提速 10 倍以上并防止噪声粘连黑边！
void tileAdaptiveThresholdInv(const cv::Mat& gray, int tile_sz,
                              int min_diff, int dark_bias_pct, cv::Mat& dst) {
  const int w = gray.cols;
  const int h = gray.rows;
  const int tw = std::max(1, (w + tile_sz - 1) / tile_sz);
  const int th = std::max(1, (h + tile_sz - 1) / tile_sz);

  cv::Mat t_min(th, tw, CV_8U);
  cv::Mat t_max(th, tw, CV_8U);

  for (int ty = 0; ty < th; ++ty) {
    const int y0 = ty * tile_sz;
    const int y1 = std::min(h, y0 + tile_sz);
    uchar* min_row = t_min.ptr<uchar>(ty);
    uchar* max_row = t_max.ptr<uchar>(ty);
    for (int tx = 0; tx < tw; ++tx) {
      const int x0 = tx * tile_sz;
      const int x1 = std::min(w, x0 + tile_sz);
      uchar mn = 255, mx = 0;
      for (int y = y0; y < y1; ++y) {
        const uchar* src = gray.ptr<uchar>(y);
        for (int x = x0; x < x1; ++x) {
          uchar v = src[x];
          if (v < mn) mn = v;
          if (v > mx) mx = v;
        }
      }
      min_row[tx] = mn;
      max_row[tx] = mx;
    }
  }

  // 3x3 邻域极值扩散（确保标签边界处的黑白两色落入同一阈值窗口）
  cv::Mat k3 = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
  cv::Mat d_min, d_max;
  cv::erode(t_min, d_min, k3);
  cv::dilate(t_max, d_max, k3);

  dst.create(h, w, CV_8U);
  for (int ty = 0; ty < th; ++ty) {
    const int y0 = ty * tile_sz;
    const int y1 = std::min(h, y0 + tile_sz);
    const uchar* min_row = d_min.ptr<uchar>(ty);
    const uchar* max_row = d_max.ptr<uchar>(ty);
    for (int tx = 0; tx < tw; ++tx) {
      const int x0 = tx * tile_sz;
      const int x1 = std::min(w, x0 + tile_sz);
      const int mn = min_row[tx];
      const int mx = max_row[tx];
      if (mx - mn < min_diff) {
        for (int y = y0; y < y1; ++y) {
          uchar* out_r = dst.ptr<uchar>(y);
          for (int x = x0; x < x1; ++x) out_r[x] = 0;
        }
      } else {
        const uchar thr = static_cast<uchar>(mn + ((mx - mn) * dark_bias_pct) / 100);
        for (int y = y0; y < y1; ++y) {
          const uchar* src = gray.ptr<uchar>(y);
          uchar* out_r = dst.ptr<uchar>(y);
          for (int x = x0; x < x1; ++x) {
            out_r[x] = (src[x] <= thr) ? 255 : 0;
          }
        }
      }
    }
  }
}

bool intersectLines(const cv::Point2f& p1, const cv::Point2f& d1,
                    const cv::Point2f& p2, const cv::Point2f& d2,
                    cv::Point2f& out) {
  const float denom = d1.x * d2.y - d1.y * d2.x;
  if (std::fabs(denom) < 1e-5f) return false;
  const cv::Point2f dp = p2 - p1;
  const float t = (dp.x * d2.y - dp.y * d2.x) / denom;
  out = p1 + d1 * t;
  return std::isfinite(out.x) && std::isfinite(out.y);
}

bool fitLine2D(const std::vector<cv::Point2f>& pts, cv::Point2f& p0, cv::Point2f& dir) {
  if (pts.size() < 2) return false;
  cv::Point2f mean(0.f, 0.f);
  for (const auto& p : pts) mean += p;
  mean *= (1.0f / static_cast<float>(pts.size()));
  double sxx = 0.0, sxy = 0.0, syy = 0.0;
  for (const auto& p : pts) {
    double dx = p.x - mean.x, dy = p.y - mean.y;
    sxx += dx * dx;
    sxy += dx * dy;
    syy += dy * dy;
  }
  double theta = 0.5 * std::atan2(2.0 * sxy, sxx - syy);
  p0 = mean;
  dir = cv::Point2f(static_cast<float>(std::cos(theta)),
                    static_cast<float>(std::sin(theta)));
  return true;
}

// 精修 AprilTag 四条外边（内黑 -> 外白最陡梯度），让 8x8 采样网格精准落在每格正中
void refineTagQuadEdges(const cv::Mat& gray, std::vector<cv::Point2f>& quad) {
  if (quad.size() != 4 || gray.empty()) return;
  cv::Point2f center(0.f, 0.f);
  for (const auto& p : quad) center += p;
  center *= 0.25f;

  cv::Point2f lp[4], ld[4];
  bool ok[4] = {false, false, false, false};
  const float ts[6] = {0.15f, 0.29f, 0.43f, 0.57f, 0.71f, 0.85f};

  for (int e = 0; e < 4; ++e) {
    const cv::Point2f& a = quad[e];
    const cv::Point2f& b = quad[(e + 1) % 4];
    cv::Point2f ev = b - a;
    float elen = static_cast<float>(cv::norm(ev));
    if (elen < 10.0f) continue;

    cv::Point2f tang = ev * (1.0f / elen);
    cv::Point2f out_n(-tang.y, tang.x);
    cv::Point2f mid = (a + b) * 0.5f;
    if (out_n.dot(mid - center) < 0.0f) out_n = -out_n;

    const int hs = std::clamp(static_cast<int>(std::lround(elen * 0.05f)), 2, 4);
    const int plen = 2 * hs + 3;
    std::vector<cv::Point2f> pts;
    pts.reserve(6);

    for (float t : ts) {
      cv::Point2f base = a + ev * t;
      if (!insideImg(gray, base + out_n * static_cast<float>(hs + 1), 1.0f) ||
          !insideImg(gray, base - out_n * static_cast<float>(hs + 1), 1.0f)) {
        continue;
      }
      float prof[16];
      for (int k = 0; k < plen; ++k) {
        float s = static_cast<float>(k - (hs + 1));
        prof[k] = sampleBilinear(gray, base + out_n * s);
      }
      // 标签外边为“内黑 -> 外白”：grad = prof[k+1] - prof[k-1] > 0
      int best_k = -1;
      float best_g = 4.0f;
      for (int k = 1; k < plen - 1; ++k) {
        float g = prof[k + 1] - prof[k - 1];
        if (g > best_g) {
          best_g = g;
          best_k = k;
        }
      }
      if (best_k < 0) continue;
      float sub = 0.0f;
      if (best_k >= 2 && best_k <= plen - 3) {
        float gm = prof[best_k] - prof[best_k - 2];
        float g0 = best_g;
        float gp = prof[best_k + 2] - prof[best_k];
        float denom = gm - 2.0f * g0 + gp;
        if (std::fabs(denom) > 1e-3f) {
          sub = std::clamp(0.5f * (gm - gp) / denom, -0.5f, 0.5f);
        }
      }
      float s_best = static_cast<float>(best_k - (hs + 1)) + sub;
      pts.push_back(base + out_n * s_best);
    }

    if (pts.size() >= 3 && fitLine2D(pts, lp[e], ld[e]) &&
        std::fabs(ld[e].dot(tang)) >= 0.97f) {
      ok[e] = true;
    } else {
      lp[e] = mid;
      ld[e] = tang;
    }
  }

  std::vector<cv::Point2f> refined(4);
  for (int i = 0; i < 4; ++i) {
    int pe = (i + 3) % 4;
    int ne = i;
    cv::Point2f inter;
    if ((ok[pe] || ok[ne]) &&
        intersectLines(lp[pe], ld[pe], lp[ne], ld[ne], inter) &&
        cv::norm(inter - quad[i]) <= 3.5) {
      refined[i] = inter;
    } else {
      refined[i] = quad[i];
    }
  }
  std::vector<cv::Point2f> ordered;
  if (orderQuadClockwise(refined, ordered)) {
    quad = std::move(ordered);
  }
}

// 3 参数线性灰度平面模型 I(u, v) = a*u + b*v + c（直接抗阴影与方向性眩光渐变）
struct GrayPlane {
  double a = 0.0, b = 0.0, c = 128.0;
  double A[3][3] = {};
  double B[3] = {};
  int count = 0;

  void add(double u, double v, double val) {
    A[0][0] += u * u;
    A[0][1] += u * v;
    A[0][2] += u;
    A[1][1] += v * v;
    A[1][2] += v;
    A[2][2] += 1.0;
    B[0] += u * val;
    B[1] += v * val;
    B[2] += val;
    ++count;
  }

  bool solve() {
    if (count < 3) return false;
    A[1][0] = A[0][1];
    A[2][0] = A[0][2];
    A[2][1] = A[1][2];
    // 轻微正则防病态
    double a00 = A[0][0] + 1e-4, a01 = A[0][1], a02 = A[0][2];
    double a10 = A[1][0], a11 = A[1][1] + 1e-4, a12 = A[1][2];
    double a20 = A[2][0], a21 = A[2][1], a22 = A[2][2];

    double det = a00 * (a11 * a22 - a12 * a21) -
                 a01 * (a10 * a22 - a12 * a20) +
                 a02 * (a10 * a21 - a11 * a20);
    if (std::fabs(det) < 1e-8) {
      a = b = 0.0;
      c = B[2] / std::max(1, count);
      return true;
    }
    double inv_det = 1.0 / det;
    a = (B[0] * (a11 * a22 - a12 * a21) -
         a01 * (B[1] * a22 - a12 * B[2]) +
         a02 * (B[1] * a21 - a11 * B[2])) * inv_det;
    b = (a00 * (B[1] * a22 - a12 * B[2]) -
         B[0] * (a10 * a22 - a12 * a20) +
         a02 * (a10 * B[2] - B[1] * a20)) * inv_det;
    c = (a00 * (a11 * B[2] - B[1] * a21) -
         a01 * (a10 * B[2] - B[1] * a20) +
         B[0] * (a10 * a21 - a11 * a20)) * inv_det;
    return std::isfinite(a) && std::isfinite(b) && std::isfinite(c);
  }

  float eval(double u, double v) const {
    return static_cast<float>(a * u + b * v + c);
  }
};

// 统计 8x8 外圈 28 个唯一黑边格中的异常白格数量（修复旧版 4 个角格重复计数 bug）
int countBadBorderCells(const uint8_t grid[8][8]) {
  int bad = 0;
  for (int c = 0; c < 8; ++c) {
    bad += grid[0][c];
    bad += grid[7][c];
  }
  for (int r = 1; r < 7; ++r) {
    bad += grid[r][0];
    bad += grid[r][7];
  }
  return bad;
}

uint64_t packInner6x6(const uint8_t grid[8][8]) {
  uint64_t bits = 0;
  for (int r = 0; r < 6; ++r) {
    for (int c = 0; c < 6; ++c) {
      bits = (bits << 1) | static_cast<uint64_t>(grid[r + 1][c + 1] & 1U);
    }
  }
  return bits;
}

}  // namespace

ExitTagRecognizer::ExitTagRecognizer(float cx, float cy) : cx_(cx), cy_(cy) {
  // 预展开全部 587 个 TAG36H11 码字的 4 个 90° 旋转方向（2348 项，常驻 L1 缓存）
  codebook_.reserve(tag36h11_data::kNumCodes * 4);
  for (int id = 0; id < tag36h11_data::kNumCodes; ++id) {
    uint64_t cur = tag36h11_data::kCodes[id];
    for (int rot = 0; rot < 4; ++rot) {
      codebook_.push_back({cur, static_cast<uint16_t>(id), static_cast<uint8_t>(rot)});
      cur = rotateCode90cw(cur);
    }
  }
}

void ExitTagRecognizer::lookupTag36h11(uint64_t obs_bits, int& best_id,
                                       int& best_rot, int& best_hamming,
                                       int& second_hamming) const {
  best_id = -1;
  best_rot = 0;
  best_hamming = 99;
  second_hamming = 99;

  for (const auto& entry : codebook_) {
    const int d = __builtin_popcountll(obs_bits ^ entry.code);
    if (d < best_hamming) {
      if (entry.id != best_id) {
        second_hamming = best_hamming;
      }
      best_hamming = d;
      best_id = entry.id;
      best_rot = entry.rot;
      if (d == 0) {
        // TAG36H11 任意两码最小距离为 11，命中 0 误差时直接早退
        second_hamming = 11;
        return;
      }
    } else if (entry.id != best_id && d < second_hamming) {
      second_hamming = d;
    }
  }
}

bool ExitTagRecognizer::tryBinary(const cv::Mat& gray_algo,
                                  const cv::Mat* gray_hd,
                                  const cv::Mat& binary,
                                  const cv::Point2f& algo_offset,
                                  int full_w, int full_h,
                                  float zero_x, float zero_y,
                                  ExitTagResult& result) const {
  std::vector<std::vector<cv::Point>> contours;
  std::vector<cv::Vec4i> hierarchy;
  // 使用 RETR_CCOMP：即使标签贴在暗墙/阴影框内部，白静区成为暗墙的孔，
  // 标签黑边作为孔内岛屿仍被归类为顶层外轮廓 (hierarchy[i][3] < 0)，不会被丢弃！
  cv::findContours(binary, contours, hierarchy, cv::RETR_CCOMP,
                   cv::CHAIN_APPROX_SIMPLE);

  struct Candidate {
    double area;
    std::vector<cv::Point2f> quad;
  };
  std::vector<Candidate> candidates;
  candidates.reserve(16);

  const double max_area =
      0.65 * static_cast<double>(std::max(1, full_w)) * std::max(1, full_h);

  for (size_t i = 0; i < contours.size(); ++i) {
    if (!hierarchy.empty() && hierarchy[i][3] >= 0) continue;
    const auto& contour = contours[i];
    if (contour.size() < 4 || contour.size() > 1800) continue;
    const double area = cv::contourArea(contour);
    if (area < kMinAreaPx || area > max_area) continue;

    const double peri = cv::arcLength(contour, true);
    if (peri < 36.0) continue;

    std::vector<cv::Point> poly;
    bool got_quad = false;
    const double eps_list[2] = {0.025, 0.045};
    for (double er : eps_list) {
      cv::approxPolyDP(contour, poly, peri * er, true);
      if (poly.size() == 4) {
        got_quad = true;
        break;
      }
    }
    if (!got_quad) {
      // 轻度角点模糊或 1~2px 眩光缺口时通过凸包恢复四边形
      std::vector<cv::Point> hull;
      cv::convexHull(contour, hull);
      double hp = cv::arcLength(hull, true);
      cv::approxPolyDP(hull, poly, hp * 0.032, true);
      if (poly.size() == 4) got_quad = true;
    }
    if (!got_quad) continue;

    const double poly_area = std::fabs(cv::contourArea(poly));
    if (poly_area < kMinAreaPx || area / poly_area < 0.72) continue;

    std::vector<cv::Point2f> raw(4);
    for (int k = 0; k < 4; ++k) raw[k] = cv::Point2f(poly[k]);
    std::vector<cv::Point2f> quad;
    if (!orderQuadClockwise(raw, quad)) continue;

    double e0 = cv::norm(quad[0] - quad[1]);
    double e1 = cv::norm(quad[1] - quad[2]);
    double e2 = cv::norm(quad[2] - quad[3]);
    double e3 = cv::norm(quad[3] - quad[0]);
    if (std::min({e0, e1, e2, e3}) < kMinEdgePx) continue;

    double w_mean = 0.5 * (e0 + e2);
    double h_mean = 0.5 * (e1 + e3);
    double aspect = w_mean / std::max(1e-3, h_mean);
    if (aspect < kAspectMin || aspect > kAspectMax) continue;

    candidates.push_back({poly_area, std::move(quad)});
  }

  if (candidates.empty()) return false;

  std::sort(candidates.begin(), candidates.end(),
            [](const Candidate& a, const Candidate& b) { return a.area > b.area; });
  if (static_cast<int>(candidates.size()) > kMaxCandidatesPerPass) {
    candidates.resize(kMaxCandidatesPerPass);
  }

  // 若提供了高分辨率灰度图，在其上精修角点并采样解码（用整图尺寸 full_w x full_h 换算比例，
  // 保证 ROI 裁剪子图与全图路径的高清坐标映射完全一致！）
  const bool use_hd = (gray_hd != nullptr && !gray_hd->empty() &&
                       gray_hd->channels() == 1 && full_w > 0 && full_h > 0 &&
                       gray_hd->cols >= full_w && gray_hd->rows >= full_h);
  const float hd_sx = use_hd ? static_cast<float>(gray_hd->cols) / static_cast<float>(full_w) : 1.0f;
  const float hd_sy = use_hd ? static_cast<float>(gray_hd->rows) / static_cast<float>(full_h) : 1.0f;

  const cv::Point2f unit_src[4] = {
      {0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}};

  // 预构造 8x8 标签格 + 32 点白静区采样 UV 坐标
  std::vector<cv::Point2f> sample_uv;
  sample_uv.reserve(96);
  for (int r = 0; r < 8; ++r) {
    for (int c = 0; c < 8; ++c) {
      sample_uv.emplace_back((c + 0.5f) / 8.0f, (r + 0.5f) / 8.0f);
    }
  }
  // 外圈白静区（每边 8 点，距黑边外半格）
  for (int i = 0; i < 8; ++i) {
    float u = (i + 0.5f) / 8.0f;
    sample_uv.emplace_back(u, -0.5f / 8.0f);
    sample_uv.emplace_back(u, 8.5f / 8.0f);
    sample_uv.emplace_back(-0.5f / 8.0f, u);
    sample_uv.emplace_back(8.5f / 8.0f, u);
  }

  for (const auto& cand : candidates) {
    // 选定采样图像与对应的四边形坐标
    const cv::Mat& sample_img = use_hd ? *gray_hd : gray_algo;
    std::vector<cv::Point2f> quad_s(4);
    if (use_hd) {
      for (int k = 0; k < 4; ++k) {
        quad_s[k] = cv::Point2f(
            (cand.quad[k].x + algo_offset.x + 0.5f) * hd_sx - 0.5f,
            (cand.quad[k].y + algo_offset.y + 0.5f) * hd_sy - 0.5f);
      }
    } else {
      quad_s = cand.quad;
    }

    // 亚像素精修外黑边四条线（对小/远/模糊标签极为关键）
    refineTagQuadEdges(sample_img, quad_s);

    cv::Mat Hm = cv::getPerspectiveTransform(unit_src, quad_s.data());
    if (Hm.empty()) continue;

    std::vector<cv::Point2f> sample_xy;
    cv::perspectiveTransform(sample_uv, sample_xy, Hm);

    // 采样 8x8 标签格（每格中心 + 4 个 0.16 步长偏移均值，抗噪声）
    float vals[64];
    float vmin = 1e9f, vmax = -1e9f;
    for (int i = 0; i < 64; ++i) {
      const cv::Point2f& c = sample_xy[i];
      const cv::Point2f du =
          (sample_xy[i % 8 == 7 ? i - 1 : i + 1] - c) * 0.16f;
      const cv::Point2f dv =
          (sample_xy[i + 8 < 64 ? i + 8 : i - 8] - c) * 0.16f;
      float v = sampleBilinear(sample_img, c) +
                sampleBilinear(sample_img, c + du) +
                sampleBilinear(sample_img, c - du) +
                sampleBilinear(sample_img, c + dv) +
                sampleBilinear(sample_img, c - dv);
      v *= 0.2f;
      vals[i] = v;
      if (v < vmin) vmin = v;
      if (v > vmax) vmax = v;
    }
    if (vmax - vmin < 4.0f) continue;

    // 拟合 AprilTag-2 双线性灰度平面（黑边模型 + 外白静区模型）
    GrayPlane black_plane, white_plane;
    float border_sum = 0.0f;
    for (int r = 0; r < 8; ++r) {
      for (int c = 0; c < 8; ++c) {
        if (r == 0 || r == 7 || c == 0 || c == 7) {
          float v = vals[r * 8 + c];
          black_plane.add((c + 0.5) / 8.0, (r + 0.5) / 8.0, v);
          border_sum += v;
        }
      }
    }
    const float border_mean = border_sum / 28.0f;

    float quiet_sum = 0.0f;
    int quiet_cnt = 0;
    for (int i = 64; i < 96; ++i) {
      if (insideImg(sample_img, sample_xy[i], 0.5f)) {
        float v = sampleBilinear(sample_img, sample_xy[i]);
        white_plane.add(sample_uv[i].x, sample_uv[i].y, v);
        quiet_sum += v;
        ++quiet_cnt;
      }
    }
    // 若外静区有效，校验静区整体亮于黑边（快速剔除实心暗块误检）
    const bool has_quiet = (quiet_cnt >= 12);
    if (has_quiet) {
      const float quiet_mean = quiet_sum / static_cast<float>(quiet_cnt);
      if (quiet_mean - border_mean < 3.5f) continue;
    }

    black_plane.solve();
    const bool white_ok = has_quiet && white_plane.solve();

    // 生成三种二值化网格，取合法解码中汉明距离最小者：
    //   1) 双平面线性灰度模型（抗阴影与强光方向性渐变）
    //   2) 全局中值阈值 (vmin + vmax) / 2
    //   3) 5x5 格局部均值（抗非线性局部反光）
    uint8_t grids[3][8][8];
    const float global_thr = 0.5f * (vmin + vmax);

    cv::Mat vals_mat(8, 8, CV_32F, vals);
    cv::Mat local_mean;
    cv::blur(vals_mat, local_mean, cv::Size(5, 5), cv::Point(-1, -1),
             cv::BORDER_REPLICATE);

    // 若无足够外白静区点，用内部较亮格近似白模型基准
    float white_fallback = vmax;
    for (int r = 0; r < 8; ++r) {
      for (int c = 0; c < 8; ++c) {
        const float v = vals[r * 8 + c];
        const double u = (c + 0.5) / 8.0;
        const double wv = (r + 0.5) / 8.0;
        const float b_est = black_plane.eval(u, wv);
        const float w_est = white_ok ? white_plane.eval(u, wv) : white_fallback;
        const float plane_thr = 0.5f * (b_est + w_est);
        grids[0][r][c] = (v > plane_thr) ? 1 : 0;
        grids[1][r][c] = (v > global_thr) ? 1 : 0;
        grids[2][r][c] = (v > local_mean.at<float>(r, c)) ? 1 : 0;
      }
    }

    int best_id = -1, best_rot = 0, best_h = 99, best_second = 99;
    int best_border_bad = 99;
    uint64_t best_bits = 0;

    for (int m = 0; m < 3; ++m) {
      int bbad = countBadBorderCells(grids[m]);
      if (bbad > 4) continue;
      uint64_t obs = packInner6x6(grids[m]);
      int tid = -1, rot = 0, h = 99, sh = 99;
      lookupTag36h11(obs, tid, rot, h, sh);
      if (tid >= 0 && (h < best_h || (h == best_h && bbad < best_border_bad))) {
        best_id = tid;
        best_rot = rot;
        best_h = h;
        best_second = sh;
        best_border_bad = bbad;
        best_bits = obs;
      }
    }

    const float contrast = vmax - vmin;
    const bool accept =
        (best_id >= 0) &&
        ((best_h <= 2 && best_border_bad <= 4 && (best_second - best_h >= 2)) ||
         (best_h <= kMaxHammingStandard && best_border_bad <= 3 &&
          (best_second - best_h >= 2)) ||
         (best_h <= kMaxHammingStrict && best_border_bad <= 1 &&
          contrast >= 12.0f && (best_second - best_h >= 3)));
    if (!accept) continue;

    // 解码成功：将中心与角点统一换算回 320x240 整图坐标系（兼容既有接口契约）
    std::vector<cv::Point2f> ctr_uv = {{0.5f, 0.5f}};
    std::vector<cv::Point2f> ctr_xy;
    cv::perspectiveTransform(ctr_uv, ctr_xy, Hm);

    std::vector<cv::Point2f> quad_algo_full(4);
    cv::Point2f center_algo_full;
    if (use_hd) {
      for (int k = 0; k < 4; ++k) {
        quad_algo_full[k] = cv::Point2f((quad_s[k].x + 0.5f) / hd_sx - 0.5f,
                                        (quad_s[k].y + 0.5f) / hd_sy - 0.5f);
      }
      center_algo_full = cv::Point2f((ctr_xy[0].x + 0.5f) / hd_sx - 0.5f,
                                     (ctr_xy[0].y + 0.5f) / hd_sy - 0.5f);
    } else {
      for (int k = 0; k < 4; ++k) {
        quad_algo_full[k] = quad_s[k] + algo_offset;
      }
      center_algo_full = ctr_xy[0] + algo_offset;
    }

    const float width_f = static_cast<float>(
        0.25 * (cv::norm(quad_algo_full[1] - quad_algo_full[0]) +
                cv::norm(quad_algo_full[2] - quad_algo_full[1]) +
                cv::norm(quad_algo_full[3] - quad_algo_full[2]) +
                cv::norm(quad_algo_full[0] - quad_algo_full[3])));

    result.detected = true;
    result.id = best_id;
    result.rotation = best_rot;
    result.hamming = best_h;
    result.observed_bits = best_bits;
    result.corners = std::move(quad_algo_full);
    result.center = center_algo_full;
    result.err_x_f = center_algo_full.x - zero_x;
    result.err_y_f = center_algo_full.y - zero_y;
    result.width_px_f = width_f;
    result.err_x = static_cast<int16_t>(std::lround(result.err_x_f));
    result.err_y = static_cast<int16_t>(std::lround(result.err_y_f));
    result.width_px = static_cast<int16_t>(std::lround(result.width_px_f));
    return true;
  }

  return false;
}

bool ExitTagRecognizer::runPipeline(const cv::Mat& gray_algo,
                                    const cv::Mat* gray_hd,
                                    const cv::Point2f& algo_offset,
                                    int full_w, int full_h,
                                    ExitTagResult& result) const {
  result = ExitTagResult();
  if (gray_algo.empty() || gray_algo.cols < 16 || gray_algo.rows < 16) {
    return false;
  }

  const float zero_x = (cx_ >= 0.f) ? cx_ : (full_w * 0.5f);
  const float zero_y = (cy_ >= 0.f) ? cy_ : (full_h * 0.5f);

  // 轻度 3x3 平滑用于生成干净二值轮廓（压平背景高斯噪点，防止噪声渗流粘连黑边），
  // 边缘精修与 8x8 格解码仍直接采样未平滑的原始灰度图 / 640x480 高清图！
  cv::Mat smooth;
  cv::GaussianBlur(gray_algo, smooth, cv::Size(3, 3), 0.7);

  // Pass 1：快速分块极值阈值 (tilesz=8, min_diff=14, bias=42%)
  // 彻底过滤平坦背景噪声，耗时 ~0.6ms，覆盖绝大多数正常/暗背景/近远距场景。
  cv::Mat bin;
  tileAdaptiveThresholdInv(smooth, 8, 14, 42, bin);
  if (tryBinary(gray_algo, gray_hd, bin, algo_offset, full_w, full_h, zero_x,
                zero_y, result)) {
    return true;
  }

  // Pass 2：偏暗分块极值阈值 (tilesz=8, min_diff=10, bias=28%)
  // 专救强光白墙背景(bg=245) > 哑光标签白底(wht=205) > 黑边(blk=180) 场景：
  // 28% 偏置将阈值精准落在 blk 与 wht 之间，同时远离 50% 噪声中位，零噪点爆炸且仅 ~0.6ms！
  tileAdaptiveThresholdInv(smooth, 8, 10, 28, bin);
  if (tryBinary(gray_algo, gray_hd, bin, algo_offset, full_w, full_h, zero_x,
                zero_y, result)) {
    return true;
  }

  // Pass 3：O(1) 局部均值自适应阈值兜底（专救重度半边阴影渐变与超近大标签）
  // 使用 C=6 有效抑制弱光高噪背景轮廓，保证最坏无目标帧耗时仍 < 2ms (x86)
  cv::adaptiveThreshold(smooth, bin, 255, cv::ADAPTIVE_THRESH_MEAN_C,
                        cv::THRESH_BINARY_INV, 25, 6);
  if (tryBinary(gray_algo, gray_hd, bin, algo_offset, full_w, full_h, zero_x,
                zero_y, result)) {
    return true;
  }

  return false;
}

bool ExitTagRecognizer::detect(cv::Mat& frame, int img_w, int img_h,
                               ExitTagResult& result) {
  if (frame.empty()) {
    result = ExitTagResult();
    return false;
  }
  cv::Mat gray;
  if (frame.channels() == 3) {
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
  } else {
    gray = frame;
  }
  return runPipeline(gray, nullptr, cv::Point2f(0.f, 0.f), img_w, img_h, result);
}

bool ExitTagRecognizer::detectWithHd(const cv::Mat& frame_algo,
                                     const cv::Mat& frame_hd,
                                     ExitTagResult& result) {
  if (frame_algo.empty()) {
    result = ExitTagResult();
    return false;
  }
  cv::Mat gray_algo;
  if (frame_algo.channels() == 3) {
    cv::cvtColor(frame_algo, gray_algo, cv::COLOR_BGR2GRAY);
  } else {
    gray_algo = frame_algo;
  }
  cv::Mat gray_hd;
  const cv::Mat* hd_ptr = nullptr;
  if (!frame_hd.empty()) {
    if (frame_hd.channels() == 3) {
      cv::cvtColor(frame_hd, gray_hd, cv::COLOR_BGR2GRAY);
      hd_ptr = &gray_hd;
    } else {
      hd_ptr = &frame_hd;
    }
  }
  return runPipeline(gray_algo, hd_ptr, cv::Point2f(0.f, 0.f),
                     gray_algo.cols, gray_algo.rows, result);
}

bool ExitTagRecognizer::detectInRoi(const cv::Mat& frame_algo,
                                    const cv::Mat& frame_hd,
                                    const cv::Rect& roi_algo,
                                    ExitTagResult& result) {
  if (frame_algo.empty()) {
    result = ExitTagResult();
    return false;
  }
  cv::Rect clipped = roi_algo & cv::Rect(0, 0, frame_algo.cols, frame_algo.rows);
  if (clipped.width < 24 || clipped.height < 24) return false;

  cv::Mat sub = frame_algo(clipped);
  cv::Mat gray_sub;
  if (sub.channels() == 3) {
    cv::cvtColor(sub, gray_sub, cv::COLOR_BGR2GRAY);
  } else {
    gray_sub = sub;
  }
  cv::Mat gray_hd;
  const cv::Mat* hd_ptr = nullptr;
  if (!frame_hd.empty()) {
    if (frame_hd.channels() == 3) {
      cv::cvtColor(frame_hd, gray_hd, cv::COLOR_BGR2GRAY);
      hd_ptr = &gray_hd;
    } else if (frame_hd.channels() == 1) {
      hd_ptr = &frame_hd;
    }
  }
  return runPipeline(gray_sub, hd_ptr,
                     cv::Point2f(static_cast<float>(clipped.x),
                                 static_cast<float>(clipped.y)),
                     frame_algo.cols, frame_algo.rows, result);
}
