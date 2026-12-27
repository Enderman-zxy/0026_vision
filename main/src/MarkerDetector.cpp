#include "MarkerDetector.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace {

// ===== 几何与光学判据（依据规则手册图 3-6 / 图 3-7 / 图 5-8）=================
//
// 识别板：115x120mm 黑色底板
// MARK 灯：80x80mm 外廓居中于识别板，四周边距 17.5mm(左右) / 20mm(上下)
//   - 左上 / 左下 / 右下：30x30mm L 形（条宽 8mm）
//   - 右上角：14x14mm 小 L + 两个 8x8mm 方块
//   - 相邻角间 20mm 暗缺口，中心暗区

constexpr float kMinQuadSidePx = 7.5f;
constexpr float kAspectMax = 2.05f;
constexpr float kAspectMin = 1.0f / kAspectMax;
constexpr float kMinFillRatio = 0.56f;

// 连通域过滤（基于 connectedComponentsWithStats 真实像素数）
constexpr int kMinBlobPixels = 3;
constexpr double kMaxBlobAreaRatio = 0.12;
constexpr int kMaxBlobsPerPass = 64;

// 原始灰度双线性采样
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

inline bool insideImage(const cv::Mat& img, const cv::Point2f& p, float margin = 0.5f) {
  return p.x >= margin && p.y >= margin &&
         p.x <= static_cast<float>(img.cols - 1) - margin &&
         p.y <= static_cast<float>(img.rows - 1) - margin;
}

inline float medianOf(std::vector<float>& v) {
  if (v.empty()) return 0.0f;
  size_t mid = v.size() / 2;
  std::nth_element(v.begin(), v.begin() + static_cast<long>(mid), v.end());
  return v[mid];
}

// 按顺时针（左上 -> 右上 -> 右下 -> 左下）排序四个角点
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

  std::vector<std::pair<double, cv::Point2f>> angle_pts;
  angle_pts.reserve(4);
  for (const auto& p : quad) {
    angle_pts.push_back({std::atan2(p.y - center.y, p.x - center.x), p});
  }
  std::sort(angle_pts.begin(), angle_pts.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });

  // 必须严格凸四边形（顺时针叉积全同号）
  for (int i = 0; i < 4; ++i) {
    const cv::Point2f& a = angle_pts[i].second;
    const cv::Point2f& b = angle_pts[(i + 1) % 4].second;
    const cv::Point2f& c = angle_pts[(i + 2) % 4].second;
    const float cross = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
    if (cross <= 1e-2f) return false;
  }

  int start = 0;
  float best = 1e30f;
  for (int i = 0; i < 4; ++i) {
    float s = angle_pts[i].second.x + angle_pts[i].second.y;
    if (s < best) {
      best = s;
      start = i;
    }
  }
  for (int i = 0; i < 4; ++i) out[i] = angle_pts[(start + i) % 4].second;
  return true;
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

struct BlobInfo {
  int label = 0;
  int area = 0;
  cv::Rect bbox;
  cv::Point2f center;
  float size = 0.0f;
  float peak_gray = 0.0f;
};

// 从 labels 矩阵提取给定连通域集合的外围像素（每行只取左右端点，极快且无损凸包）
void collectHullPoints(const cv::Mat& labels,
                       const std::vector<BlobInfo>& blobs,
                       const std::vector<int>& members,
                       std::vector<cv::Point>& pts_out) {
  pts_out.clear();
  for (int idx : members) {
    const BlobInfo& b = blobs[idx];
    const int x0 = b.bbox.x;
    const int y0 = b.bbox.y;
    const int x1 = x0 + b.bbox.width;
    const int y1 = y0 + b.bbox.height;
    const int lbl = b.label;
    for (int y = y0; y < y1; ++y) {
      const int* row = labels.ptr<int>(y);
      int lx = -1, rx = -1;
      for (int x = x0; x < x1; ++x) {
        if (row[x] == lbl) {
          if (lx < 0) lx = x;
          rx = x;
        }
      }
      if (lx >= 0) {
        pts_out.emplace_back(lx, y);
        if (rx != lx) pts_out.emplace_back(rx, y);
      }
    }
  }
}

// 从凸包提取最贴合的 4 角点四边形
bool extractQuadFromHull(const std::vector<cv::Point>& hull,
                         std::vector<cv::Point2f>& quad_out) {
  if (hull.size() < 4) return false;
  const double hull_area = cv::contourArea(hull);
  if (hull_area < 40.0) return false;

  const cv::RotatedRect rr = cv::minAreaRect(hull);
  const double rect_area =
      static_cast<double>(rr.size.width) * static_cast<double>(rr.size.height);
  if (rect_area <= 1.0 || hull_area / rect_area < kMinFillRatio) return false;

  const double peri = cv::arcLength(hull, true);
  // 依次尝试从小到大的多边形拟合容差；取面积最贴近凸包的 4 边形
  const double eps_list[4] = {0.020, 0.032, 0.048, 0.068};
  for (double eps_ratio : eps_list) {
    std::vector<cv::Point> poly;
    cv::approxPolyDP(hull, poly, peri * eps_ratio, true);
    if (poly.size() == 4) {
      double poly_area = cv::contourArea(poly);
      if (poly_area >= 0.80 * hull_area && poly_area <= 1.15 * hull_area) {
        std::vector<cv::Point2f> raw(4);
        for (int i = 0; i < 4; ++i) raw[i] = cv::Point2f(poly[i]);
        if (orderQuadClockwise(raw, quad_out)) return true;
      }
    }
  }

  // 兜底：minAreaRect 4 角点
  cv::Point2f rpts[4];
  rr.points(rpts);
  std::vector<cv::Point2f> raw(rpts, rpts + 4);
  return orderQuadClockwise(raw, quad_out);
}

// 给定 3 个大 L 连通域（a, b_corner, c，其中 b_corner 为直角顶点），
// 用外切边界直线交点重构完整 80x80mm 四边形（拯救右上角小角标退化/被遮挡的帧）
bool reconstructQuadFrom3Ls(const cv::Mat& labels,
                            const std::vector<BlobInfo>& blobs,
                            int ia, int ib, int ic,
                            std::vector<cv::Point2f>& quad_out) {
  cv::Point2f va = blobs[ia].center - blobs[ib].center;
  cv::Point2f vc = blobs[ic].center - blobs[ib].center;
  float la = static_cast<float>(cv::norm(va));
  float lc = static_cast<float>(cv::norm(vc));
  if (la < 6.0f || lc < 6.0f) return false;

  cv::Point2f ua = va * (1.0f / la);
  cv::Point2f uc = vc * (1.0f / lc);

  // 收集 3 个大 L 的外围像素，投影到与 (ua, uc) 垂直的法向量上找四条外切线
  // 法向量指向外部：
  //   边 B->A 的外法向 n_ba：垂直于 ua，且 n_ba · uc < 0
  //   边 B->C 的外法向 n_bc：垂直于 uc，且 n_bc · ua < 0
  cv::Point2f n_ba(-ua.y, ua.x);
  if (n_ba.dot(uc) > 0) n_ba = -n_ba;
  cv::Point2f n_bc(-uc.y, uc.x);
  if (n_bc.dot(ua) > 0) n_bc = -n_bc;

  // 相对外侧的两条边：
  //   过 A 的外边（平行于 uc，外法向 -n_bc）
  //   过 C 的外边（平行于 ua，外法向 -n_ba）
  cv::Point2f n_a_out = -n_bc;
  cv::Point2f n_c_out = -n_ba;

  std::vector<cv::Point> pts_a, pts_b, pts_c;
  collectHullPoints(labels, blobs, {ia}, pts_a);
  collectHullPoints(labels, blobs, {ib}, pts_b);
  collectHullPoints(labels, blobs, {ic}, pts_c);
  if (pts_a.empty() || pts_b.empty() || pts_c.empty()) return false;

  auto maxProjPt = [](const std::vector<cv::Point>& pts, const cv::Point2f& n) {
    float best = -1e30f;
    cv::Point2f best_p(0.f, 0.f);
    for (const auto& p : pts) {
      float v = p.x * n.x + p.y * n.y;
      if (v > best) {
        best = v;
        best_p = cv::Point2f(static_cast<float>(p.x), static_cast<float>(p.y));
      }
    }
    return best_p;
  };

  // B->A 外线用 A、B 两块的外极点连线（自动适应透视梯形！）
  cv::Point2f pa_ba = maxProjPt(pts_a, n_ba);
  cv::Point2f pb_ba = maxProjPt(pts_b, n_ba);
  // B->C 外线用 B、C 两块的外极点连线
  cv::Point2f pb_bc = maxProjPt(pts_b, n_bc);
  cv::Point2f pc_bc = maxProjPt(pts_c, n_bc);
  // A 外边与 C 外边：分别取 A 在 n_a_out 的极点、C 在 n_c_out 的极点
  cv::Point2f pa_out = maxProjPt(pts_a, n_a_out);
  cv::Point2f pc_out = maxProjPt(pts_c, n_c_out);

  cv::Point2f dir_ba = pa_ba - pb_ba;
  cv::Point2f dir_bc = pc_bc - pb_bc;
  if (cv::norm(dir_ba) < 5.0f || cv::norm(dir_bc) < 5.0f) return false;

  cv::Point2f q_b, q_a, q_c, q_d;
  if (!intersectLines(pb_ba, dir_ba, pb_bc, dir_bc, q_b)) return false;
  if (!intersectLines(pb_ba, dir_ba, pa_out, dir_bc, q_a)) return false;
  if (!intersectLines(pb_bc, dir_bc, pc_out, dir_ba, q_c)) return false;
  if (!intersectLines(pa_out, dir_bc, pc_out, dir_ba, q_d)) return false;

  std::vector<cv::Point2f> raw = {q_a, q_b, q_c, q_d};
  return orderQuadClockwise(raw, quad_out);
}

// ===== 核心验收器：原始灰度 36+ 点物理光学签名校验 ===========================
//
// 不依赖二值图阈值！直接在原始灰度图上用透视单应性采样：
//   1) 四个角（L 臂外角与两条臂）的局部亮度
//   2) 中心暗区 + 四个 L 内凹暗区
//   3) 四条边中点 20mm 暗缺口
//   4) 80x80mm 外部 115x120mm 黑色底板外缘暗区
//
// 无论强光（白墙255/灯100 或 黑板眩光180/灯245）、正常光还是弱光高噪/光晕，
// 只要“灯臂相对其紧邻黑底板与缺口更亮”，都能以高信噪比通过，并严防矿石/白墙/AprilTag误检。
bool verifyQuadGrayscale(const cv::Mat& gray,
                         const std::vector<cv::Point2f>& quad,
                         float& out_score) {
  out_score = 0.0f;
  if (quad.size() != 4) return false;

  // 1. 几何合理性检查
  double edges[4];
  for (int i = 0; i < 4; ++i) {
    edges[i] = cv::norm(quad[i] - quad[(i + 1) % 4]);
    if (edges[i] < kMinQuadSidePx) return false;
  }
  const double w_mean = 0.5 * (edges[0] + edges[2]);
  const double h_mean = 0.5 * (edges[1] + edges[3]);
  if (h_mean < 1e-3 || w_mean < 1e-3) return false;
  const double aspect = w_mean / h_mean;
  if (aspect < kAspectMin || aspect > kAspectMax) return false;

  // 对边长度比（防极度畸变的伪梯形）
  const double top_bot_ratio = std::max(edges[0], edges[2]) / std::max(1.0, std::min(edges[0], edges[2]));
  const double lr_ratio = std::max(edges[1], edges[3]) / std::max(1.0, std::min(edges[1], edges[3]));
  if (top_bot_ratio > 1.75 || lr_ratio > 1.75) return false;

  // 不能大到超过画面合理范围（80mm 灯不会覆盖整幅图超过 80% 边长）
  if (w_mean > gray.cols * 0.85 || h_mean > gray.rows * 0.85) return false;

  // 2. 构建 80x80mm 归一化坐标 [0,1]^2 -> 图像坐标的单应性矩阵
  const cv::Point2f src_unit[4] = {
      {0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}};
  cv::Mat H = cv::getPerspectiveTransform(src_unit, quad.data());
  if (H.empty()) return false;

  // 透视投影批量计算（一次 perspectiveTransform 减少矩阵开销）
  // 采样布局：
  //   [0..11]  4 个角 × 3 点（角点内缩 0.05 + 两臂 0.20；对小图自适应微调内缩）
  //   [12..19] 4 个角的内凹暗区 + 中心 5 点（共 9 点 -> [12..20]）
  //   [21..32] 4 条边中点缺口 × 3 点（t=0.45, 0.50, 0.55，内缩 0.055）
  //   [33..40] 4 条边外部黑底板采样 × 2 点（外扩 0.115，即 9.2mm，正好落在 17.5mm 黑边中段）
  const float inset = (std::min(w_mean, h_mean) < 22.0) ? 0.07f : 0.055f;
  const float arm = 0.21f;
  std::vector<cv::Point2f> uv;
  uv.reserve(41);

  // 4 个角：0=LT, 1=RT, 2=RB, 3=LB
  // LT
  uv.emplace_back(inset, inset);
  uv.emplace_back(arm, inset);
  uv.emplace_back(inset, arm);
  // RT
  uv.emplace_back(1.0f - inset, inset);
  uv.emplace_back(1.0f - arm, inset);
  uv.emplace_back(1.0f - inset, arm);
  // RB
  uv.emplace_back(1.0f - inset, 1.0f - inset);
  uv.emplace_back(1.0f - arm, 1.0f - inset);
  uv.emplace_back(1.0f - inset, 1.0f - arm);
  // LB
  uv.emplace_back(inset, 1.0f - inset);
  uv.emplace_back(arm, 1.0f - inset);
  uv.emplace_back(inset, 1.0f - arm);

  // 中心 + 四角内凹暗区（9 点）
  uv.emplace_back(0.50f, 0.50f);
  uv.emplace_back(0.36f, 0.36f);
  uv.emplace_back(0.64f, 0.36f);
  uv.emplace_back(0.64f, 0.64f);
  uv.emplace_back(0.36f, 0.64f);
  uv.emplace_back(0.27f, 0.27f);
  uv.emplace_back(0.73f, 0.27f);
  uv.emplace_back(0.73f, 0.73f);
  uv.emplace_back(0.27f, 0.73f);

  // 4 条边中点缺口（每边 3 点，共 12 点）：Top, Right, Bottom, Left
  const float gap_t[3] = {0.45f, 0.50f, 0.55f};
  for (int i = 0; i < 3; ++i) uv.emplace_back(gap_t[i], inset);
  for (int i = 0; i < 3; ++i) uv.emplace_back(1.0f - inset, gap_t[i]);
  for (int i = 0; i < 3; ++i) uv.emplace_back(gap_t[i], 1.0f - inset);
  for (int i = 0; i < 3; ++i) uv.emplace_back(inset, gap_t[i]);

  // 外部黑底板（每边 2 点，共 8 点）
  const float out_off = 0.115f;
  uv.emplace_back(0.20f, -out_off);
  uv.emplace_back(0.80f, -out_off);
  uv.emplace_back(1.0f + out_off, 0.20f);
  uv.emplace_back(1.0f + out_off, 0.80f);
  uv.emplace_back(0.20f, 1.0f + out_off);
  uv.emplace_back(0.80f, 1.0f + out_off);
  uv.emplace_back(-out_off, 0.20f);
  uv.emplace_back(-out_off, 0.80f);

  std::vector<cv::Point2f> xy;
  cv::perspectiveTransform(uv, xy, H);

  // 角点亮区必须全部在图像内（或至少大部分在图像内）
  int inside_corners = 0;
  for (int c = 0; c < 4; ++c) {
    if (insideImage(gray, xy[c * 3])) ++inside_corners;
  }
  if (inside_corners < 3) return false;

  // 提取各区域原始灰度统计
  float corner_v0[4] = {0, 0, 0, 0};
  float corner_max[4] = {0, 0, 0, 0};
  float corner_arm_min[4] = {0, 0, 0, 0};
  for (int c = 0; c < 4; ++c) {
    float v0 = sampleBilinear(gray, xy[c * 3 + 0]);  // 外角
    float v1 = sampleBilinear(gray, xy[c * 3 + 1]);  // 臂 1
    float v2 = sampleBilinear(gray, xy[c * 3 + 2]);  // 臂 2
    corner_v0[c] = v0;
    corner_max[c] = std::max({v0, v1, v2});
    // 大 L 的两个臂都应该亮；取三点中第二亮的（兼容光晕偏移或右上角小方块间隙）
    float vals[3] = {v0, v1, v2};
    std::sort(vals, vals + 3);
    corner_arm_min[c] = vals[1];  // 中位数
  }

  std::vector<float> dark_in_vals;
  dark_in_vals.reserve(9);
  for (int i = 12; i <= 20; ++i) {
    dark_in_vals.push_back(sampleBilinear(gray, xy[i]));
  }
  const float dark_center = medianOf(dark_in_vals);
  // 也取中心 5 点最大值，防止整块亮白矩形中间偶有暗点蒙混
  float center_mean = 0.0f;
  for (int i = 12; i <= 16; ++i) center_mean += sampleBilinear(gray, xy[i]);
  center_mean /= 5.0f;

  // 4 条边中点缺口：每边取 3 点最小值与均值
  float gap_min[4] = {0, 0, 0, 0};
  float gap_mean[4] = {0, 0, 0, 0};
  for (int e = 0; e < 4; ++e) {
    float g0 = sampleBilinear(gray, xy[21 + e * 3 + 0]);
    float g1 = sampleBilinear(gray, xy[21 + e * 3 + 1]);
    float g2 = sampleBilinear(gray, xy[21 + e * 3 + 2]);
    gap_min[e] = std::min({g0, g1, g2});
    gap_mean[e] = (g0 + g1 + g2) / 3.0f;
  }

  // 外部黑底板（按 4 条边分别统计，挡掉只在一侧暗的亮板/导轨误检）
  std::vector<float> border_vals;
  border_vals.reserve(8);
  int border_sides_in = 0;
  int border_sides_dark = 0;
  float side_border_mean[4] = {0, 0, 0, 0};
  bool side_border_valid[4] = {false, false, false, false};
  for (int e = 0; e < 4; ++e) {
    float ssum = 0.0f;
    int scnt = 0;
    for (int k = 0; k < 2; ++k) {
      const cv::Point2f& pt = xy[33 + e * 2 + k];
      if (insideImage(gray, pt, 1.0f)) {
        float bv = sampleBilinear(gray, pt);
        border_vals.push_back(bv);
        ssum += bv;
        ++scnt;
      }
    }
    if (scnt > 0) {
      side_border_valid[e] = true;
      side_border_mean[e] = ssum / static_cast<float>(scnt);
      ++border_sides_in;
    }
  }
  const bool has_border = (border_vals.size() >= 4);
  const float dark_border = has_border ? medianOf(border_vals) : dark_center;

  // 3. 排序四个角：MARK 灯至少有 3 个强劲的大 L 角（允许 1 个右上小角标偏暗/被局部遮挡）
  float sorted_arm[4] = {corner_arm_min[0], corner_arm_min[1],
                         corner_arm_min[2], corner_arm_min[3]};
  std::sort(sorted_arm, sorted_arm + 4);
  const float bright_3_min = sorted_arm[1];
  const float bright_3_mean = (sorted_arm[1] + sorted_arm[2] + sorted_arm[3]) / 3.0f;
  const float weakest_peak = std::min({corner_max[0], corner_max[1],
                                       corner_max[2], corner_max[3]});

  // 暗基准与局部动态范围 R：全部灰差阈值锚定到 R 与相对噪声底限
  const float contrast_center = bright_3_min - dark_center;
  const float contrast_center_mean = bright_3_mean - center_mean;
  const float local_r = std::max(bright_3_mean - dark_center, 1.0f);
  const float min_center_contrast = std::max(8.0f, 0.12f * bright_3_mean);
  const float min_center_mean_contrast = std::max(9.0f, 0.09f * bright_3_mean);
  if (contrast_center < min_center_contrast ||
      contrast_center_mean < min_center_mean_contrast) return false;

  // 3 个大 L 亮度相对均衡（同一块 LED 板上不会出现一个角比最亮角暗 65% 以上）
  if (contrast_center < 0.35f * (sorted_arm[3] - dark_center)) return false;

  // 至少 3 个外角顶点本身必须明显亮于暗中心
  const float min_v0_diff = std::max(6.0f, 0.42f * local_r);
  int bright_v0_cnt = 0;
  for (int c = 0; c < 4; ++c) {
    if (corner_v0[c] - dark_center >= min_v0_diff) ++bright_v0_cnt;
  }
  if (bright_v0_cnt < 3) return false;

  // 外部黑底板必须显著暗于 3 个大 L，且至少 3 条在画面内的边外侧为暗底板
  if (has_border) {
    const float contrast_border = bright_3_mean - dark_border;
    const float min_border_diff = std::max(7.0f, 0.40f * local_r);
    const float min_side_border_diff = std::max(6.0f, 0.36f * local_r);
    if (contrast_border < min_border_diff) return false;
    for (int e = 0; e < 4; ++e) {
      if (side_border_valid[e] &&
          (bright_3_mean - side_border_mean[e] >= min_side_border_diff)) {
        ++border_sides_dark;
      }
    }
    if (border_sides_in >= 3 && border_sides_dark < border_sides_in - 1) {
      return false;
    }
  }

  // 4 条边中点缺口校验：相对缺口深度 + 局部动态范围门限
  const float min_gap_strict = std::max(6.5f, 0.36f * local_r);
  const float min_gap_relaxed = std::max(4.0f, 0.20f * local_r);
  int dark_gaps_strict = 0;
  int dark_gaps_relaxed = 0;
  float gap_sum = 0.0f;
  for (int e = 0; e < 4; ++e) {
    const float c_a = corner_max[e];
    const float c_b = corner_max[(e + 1) % 4];
    const float edge_ref = std::max(std::min(c_a, c_b), bright_3_min * 0.85f);
    const float gap_drop = edge_ref - gap_min[e];
    const float gap_rel = (gap_mean[e] - dark_center) / local_r;
    gap_sum += gap_mean[e];
    if (gap_drop >= min_gap_strict && gap_rel <= 0.55f) ++dark_gaps_strict;
    if (gap_drop >= min_gap_relaxed && gap_rel <= 0.72f) ++dark_gaps_relaxed;
  }
  if (dark_gaps_strict < 3 || dark_gaps_relaxed < 4) return false;

  // 校验 L 臂双臂形状（防止圆形弹丸/实心方块凑四角误检）
  const float min_l_conc_diff = std::max(6.5f, 0.36f * local_r);
  int l_shape_ok = 0;
  int elbow_dark_ok = 0;
  const int concave_idx[4] = {17, 18, 19, 20};
  for (int c = 0; c < 4; ++c) {
    float v_conc = sampleBilinear(gray, xy[concave_idx[c]]);
    float v_a1 = sampleBilinear(gray, xy[c * 3 + 1]);
    float v_a2 = sampleBilinear(gray, xy[c * 3 + 2]);
    if (v_a1 - v_conc >= min_l_conc_diff && v_a2 - v_conc >= min_l_conc_diff) {
      ++l_shape_ok;
    }
    if (v_conc < dark_center + 0.42f * local_r) {
      ++elbow_dark_ok;
    }
  }
  if (l_shape_ok < 3 || elbow_dark_ok < 3) return false;

  // 过曝/强光光晕误检抑制：外围亮底且对比度偏弱时要求全部 4 边缺口与 4 角 L 型严格闭合
  if (has_border && dark_border > 205.0f && contrast_center < 40.0f) {
    if (dark_gaps_strict < 4 || l_shape_ok < 4) return false;
  }

  // 额外检查四条 L 臂中段（距外角 0.28，仍在 30mm L 臂内）至少 3 个角满足至少一臂保持高亮
  const float min_far_arm_diff = std::max(5.0f, 0.25f * local_r);
  int long_arm_ok = 0;
  const float far_arm = 0.28f;
  const cv::Point2f far_uv[8] = {
      {far_arm, inset}, {inset, far_arm},
      {1.0f - far_arm, inset}, {1.0f - inset, far_arm},
      {1.0f - far_arm, 1.0f - inset}, {1.0f - inset, 1.0f - far_arm},
      {far_arm, 1.0f - inset}, {inset, 1.0f - far_arm},
  };
  std::vector<cv::Point2f> far_uv_vec(far_uv, far_uv + 8);
  std::vector<cv::Point2f> far_xy;
  cv::perspectiveTransform(far_uv_vec, far_xy, H);
  for (int c = 0; c < 4; ++c) {
    float fa1 = sampleBilinear(gray, far_xy[c * 2]);
    float fa2 = sampleBilinear(gray, far_xy[c * 2 + 1]);
    if (fa1 - dark_center >= min_far_arm_diff && fa2 - dark_center >= min_far_arm_diff) {
      ++long_arm_ok;
    }
  }
  if (long_arm_ok < 3) return false;

  // 校验第 4 个角（右上小角标）的最低存在性或强结构补偿：
  const float fourth_contrast = weakest_peak - dark_center;
  const bool fourth_visible = (fourth_contrast >= std::max(5.0f, 0.25f * local_r));
  if (!fourth_visible) {
    const float fb_center_min = std::max(14.0f, 0.14f * bright_3_mean);
    const float fb_border_min = std::max(12.0f, 0.12f * bright_3_mean);
    if (contrast_center < fb_center_min || dark_gaps_strict < 4 || !has_border ||
        (bright_3_mean - dark_border) < fb_border_min) {
      return false;
    }
  }

  // 计算综合得分（用于多候选排序和 NMS）
  const float snr = bright_3_mean - std::max({dark_center, gap_sum * 0.25f, dark_border});
  const float aspect_penalty = static_cast<float>(std::min(aspect, 1.0 / aspect));
  const float completeness_bonus = fourth_visible ? 1.25f : 0.90f;
  out_score = std::max(1.0f, snr) * aspect_penalty * completeness_bonus;
  return true;
}

// 1D 直线拟合（最小二乘），返回点 p0 与单位方向 d
bool fitLine2D(const std::vector<cv::Point2f>& pts, cv::Point2f& p0, cv::Point2f& dir) {
  if (pts.size() < 2) return false;
  cv::Point2f mean(0.f, 0.f);
  for (const auto& p : pts) mean += p;
  mean *= (1.0f / static_cast<float>(pts.size()));

  double sxx = 0.0, sxy = 0.0, syy = 0.0;
  for (const auto& p : pts) {
    double dx = p.x - mean.x;
    double dy = p.y - mean.y;
    sxx += dx * dx;
    sxy += dx * dy;
    syy += dy * dy;
  }
  // 主特征向量
  double theta = 0.5 * std::atan2(2.0 * sxy, sxx - syy);
  p0 = mean;
  dir = cv::Point2f(static_cast<float>(std::cos(theta)),
                    static_cast<float>(std::sin(theta)));
  return true;
}

// 核心单图检测实现（整图或 ROI 共用；ref_w/ref_h 为整图尺寸以保持顶帽核与面积门限一致）
std::vector<MarkerResult> detectInternal(const cv::Mat& frame,
                                         int ref_w, int ref_h) {
  std::vector<MarkerResult> results;
  if (frame.empty() || frame.cols < 20 || frame.rows < 20) return results;

  cv::Mat gray;
  if (frame.channels() == 3) {
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
  } else {
    gray = frame;
  }

  // 轻度 3x3 高斯降噪（把弱光高 ISO 噪声方差压低 ~6 倍，同时保留 2px 远距小灯臂）
  thread_local cv::Mat smooth, small, small_open, bg, tophat, binary, labels, stats, centroids;
  cv::GaussianBlur(gray, smooth, cv::Size(3, 3), 0.8);

  // 光照不变白顶帽：tophat = smooth - open(smooth, rect_k)
  // 数学形态学开运算具有反扩张性 open(I) <= I：
  //   - 白墙(255) -> open=255 -> tophat=0（即使紧贴黑底板也零渗漏！）
  //   - 眩光渐变黑板(150..200) -> open 贴合渐变 -> tophat≈0
  //   - 强光压暗 LED(100)在黑板(40)上 -> open=40 -> tophat=+60
  //   - 弱光 LED(220)在黑板(15)上 -> open=15 -> tophat=+205
  const int base_w = (ref_w > 0) ? ref_w : gray.cols;
  const int base_h = (ref_h > 0) ? ref_h : gray.rows;
  const bool is_roi = (gray.cols < base_w || gray.rows < base_h);
  // P0-1: 使用 O(WH) 可分离 boxFilter 背景扣除替代 17x17 MORPH_TOPHAT（SG2002 提速 >10x）
  // ROI 模式下按实际 ROI 尺寸自适应缩小核，避免无效开销
  // P0-1: 4x 降采样 MORPH_OPEN 背景扣除替代 17x17 MORPH_TOPHAT（保留反扩张性零晕影，像素量降 16x）
  const int ds_w = std::max(16, (gray.cols + 3) / 4);
  const int ds_h = std::max(16, (gray.rows + 3) / 4);
  const int k_small = is_roi ? 3 : 5;
  cv::resize(smooth, small, cv::Size(ds_w, ds_h), 0, 0, cv::INTER_AREA);
  static const cv::Mat k_el_3 = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
  static const cv::Mat k_el_5 = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5));
  (void)k_small;
  cv::morphologyEx(small, small_open, cv::MORPH_OPEN, is_roi ? k_el_3 : k_el_5);
  cv::resize(small_open, bg, smooth.size(), 0, 0, cv::INTER_LINEAR);
  cv::subtract(smooth, bg, tophat);

  uint64_t th_sum = 0, th_sq = 0;
  for (int r = 0; r < tophat.rows; ++r) {
    const uchar* rp = tophat.ptr<uchar>(r);
    for (int c = 0; c < tophat.cols; ++c) { uint32_t v = rp[c]; th_sum += v; th_sq += uint64_t(v) * v; }
  }
  const double th_n = std::max(1.0, double(tophat.rows) * tophat.cols);
  const double th_mu = double(th_sum) / th_n;
  const double th_sigma = std::sqrt(std::max(0.0, double(th_sq) / th_n - th_mu * th_mu));
  const int t0 = std::clamp(static_cast<int>(std::lround(th_mu + 1.6 * th_sigma)), 14, 48);
  const int t1 = std::clamp(static_cast<int>(std::lround(th_mu + 0.9 * th_sigma)), 7, 28);

  // 最多 3 档快速级联：
  //   Pass 0: tophat >= t0（自适应高置信快路径，命中立即早退）
  //   Pass 1: tophat >= t1（低对比度 / 远距模糊兜底）
  //   Pass 2: raw smooth 动态分位钳位 Otsu（极近距粗光晕兜底）
  struct PassCfg {
    bool use_tophat;
    int thresh;
  };
  const PassCfg passes[3] = {
      {true, t0},
      {true, t1},
      {false, 0},
  };

  const double img_area = static_cast<double>(base_w) * static_cast<double>(base_h);
  const int max_blob_area = static_cast<int>(kMaxBlobAreaRatio * img_area);
  const int max_blob_dim = static_cast<int>(0.55 * std::max(base_w, base_h));

  for (int pass = 0; pass < 3; ++pass) {
    if (passes[pass].use_tophat) {
      cv::threshold(tophat, binary, passes[pass].thresh, 255, cv::THRESH_BINARY);
    } else {
      // 动态 p10/p98 分位边界替代写死的 [75, 210] 硬钳位
      int hist[256] = {0};
      const int total_px = smooth.rows * smooth.cols;
      for (int r = 0; r < smooth.rows; ++r) {
        const uchar* row_ptr = smooth.ptr<uchar>(r);
        for (int c = 0; c < smooth.cols; ++c) ++hist[row_ptr[c]];
      }
      int acc = 0, p10 = 0, p98 = 255;
      const int c10 = total_px / 10;
      const int c98 = (total_px * 98) / 100;
      for (int i = 0; i < 256; ++i) {
        acc += hist[i];
        if (p10 == 0 && acc >= c10) p10 = i;
        if (acc >= c98) { p98 = i; break; }
      }
      const int lo = std::max(25, p10);
      const int hi = std::min(240, std::max(lo + 1, p98));
      double sum_all = 0.0, sum_b = 0.0, max_var = -1.0;
      for (int i = 0; i < 256; ++i) sum_all += double(i) * hist[i];
      int w_b = 0, otsu_t = lo;
      for (int i = 0; i < 256; ++i) {
        w_b += hist[i]; if (!w_b) continue;
        int w_f = total_px - w_b; if (!w_f) break;
        sum_b += double(i) * hist[i];
        double d = sum_b / w_b - (sum_all - sum_b) / w_f;
        double bv = double(w_b) * w_f * d * d;
        if (bv > max_var) { max_var = bv; otsu_t = i; }
      }
      cv::threshold(smooth, binary, std::clamp(otsu_t, lo, hi), 255, cv::THRESH_BINARY);
    }
    const int num_labels =
        cv::connectedComponentsWithStats(binary, labels, stats, centroids, 8, CV_32S);
    if (num_labels <= 3) continue;

    std::vector<BlobInfo> blobs;
    blobs.reserve(std::min(num_labels, 128));
    for (int lbl = 1; lbl < num_labels; ++lbl) {
      const int area = stats.at<int>(lbl, cv::CC_STAT_AREA);
      if (area < kMinBlobPixels || area > max_blob_area) continue;
      const int bw = stats.at<int>(lbl, cv::CC_STAT_WIDTH);
      const int bh = stats.at<int>(lbl, cv::CC_STAT_HEIGHT);
      if (bw > max_blob_dim || bh > max_blob_dim) continue;
      if (std::max(bw, bh) < 2) continue;

      BlobInfo b;
      b.label = lbl;
      b.area = area;
      b.bbox = cv::Rect(stats.at<int>(lbl, cv::CC_STAT_LEFT),
                        stats.at<int>(lbl, cv::CC_STAT_TOP), bw, bh);
      b.center = cv::Point2f(static_cast<float>(centroids.at<double>(lbl, 0)),
                             static_cast<float>(centroids.at<double>(lbl, 1)));
      b.size = static_cast<float>(std::max(bw, bh));
      blobs.push_back(b);
    }

    if (blobs.size() < 3) continue;

    // 严格限制每档最大连通域数，保证最坏耗时受控（绝不出现 O(n^2) 爆炸）
    if (static_cast<int>(blobs.size()) > kMaxBlobsPerPass) {
      std::partial_sort(blobs.begin(), blobs.begin() + kMaxBlobsPerPass, blobs.end(),
                        [](const BlobInfo& a, const BlobInfo& b) {
                          return a.area > b.area;
                        });
      blobs.resize(kMaxBlobsPerPass);
    } else {
      std::sort(blobs.begin(), blobs.end(),
                [](const BlobInfo& a, const BlobInfo& b) { return a.area > b.area; });
    }

    // 计算每个保留连通域的真实像素灰度峰值（避免空心 L 质心落入内凹暗区误判）
    for (auto& b : blobs) {
      uchar max_g = 0;
      const int x0 = b.bbox.x;
      const int y0 = b.bbox.y;
      const int x1 = x0 + b.bbox.width;
      const int y1 = y0 + b.bbox.height;
      for (int y = y0; y < y1; ++y) {
        const int* lrow = labels.ptr<int>(y);
        const uchar* grow = gray.ptr<uchar>(y);
        for (int x = x0; x < x1; ++x) {
          if (lrow[x] == b.label && grow[x] > max_g) {
            max_g = grow[x];
          }
        }
      }
      b.peak_gray = static_cast<float>(max_g);
    }

    const int n = static_cast<int>(blobs.size());
    std::vector<cv::Point> hull_pts, hull;

    auto addCandidateIfValid = [&](const std::vector<cv::Point2f>& quad) {
      float score = 0.0f;
      if (!verifyQuadGrayscale(gray, quad, score)) return false;

      cv::Point2f c(0.f, 0.f);
      for (const auto& p : quad) c += p;
      c *= 0.25f;

      // 去重：与已有结果中心接近则保留更高分者
      for (auto& ex : results) {
        cv::Point2f ec(0.f, 0.f);
        for (const auto& p : ex.points_) ec += p;
        ec *= 0.25f;
        float side = static_cast<float>(cv::norm(quad[0] - quad[1]));
        if (cv::norm(c - ec) < std::max(8.0f, 0.45f * side)) {
          if (score > ex.score_) {
            ex.points_ = quad;
            ex.bounding_box_ = cv::boundingRect(quad);
            ex.score_ = score;
          }
          return true;
        }
      }
      MarkerResult mr;
      mr.detected_ = true;
      mr.points_ = quad;
      mr.bounding_box_ = cv::boundingRect(quad);
      mr.score_ = score;
      results.push_back(std::move(mr));
      return true;
    };

    // ----- 策略 A：防链式误并的局部尺度球邻域组合（以大 L 为种子 + 覆盖/子集去重加速）-----
    const int max_seeds = std::min(n, 22);
    uint64_t covered_blobs = 0ULL;
    std::vector<uint64_t> tried_masks;
    tried_masks.reserve(48);

    auto markMaskSeen = [&](const std::vector<int>& m) -> bool {
      uint64_t mask = 0ULL;
      for (int idx : m) {
        if (idx >= 0 && idx < 64) mask |= (1ULL << idx);
      }
      for (uint64_t ex : tried_masks) {
        if (ex == mask) return true;
      }
      tried_masks.push_back(mask);
      return false;
    };

    auto markCoveredByQuad = [&](const std::vector<cv::Point2f>& quad) {
      cv::Rect r = cv::boundingRect(quad);
      r.x -= 4;
      r.y -= 4;
      r.width += 8;
      r.height += 8;
      for (int k = 0; k < n && k < 64; ++k) {
        if (r.contains(cv::Point(static_cast<int>(std::lround(blobs[k].center.x)),
                                 static_cast<int>(std::lround(blobs[k].center.y))))) {
          covered_blobs |= (1ULL << k);
        }
      }
    };

    for (int i = 0; i < max_seeds; ++i) {
      if (i < 64 && (covered_blobs & (1ULL << i))) continue;
      const BlobInfo& seed = blobs[i];
      if (seed.size < 3.0f) continue;

      // 收集落入以 seed 为中心、半径 3.15 * seed.size 球内的尺度兼容块
      std::vector<std::pair<float, int>> near;
      near.reserve(12);
      const float max_r = 3.15f * seed.size;
      for (int j = 0; j < n; ++j) {
        if (j == i) continue;
        if (blobs[j].size > 2.2f * seed.size || blobs[j].size < 0.14f * seed.size) {
          continue;
        }
        float d = static_cast<float>(cv::norm(blobs[j].center - seed.center));
        if (d <= max_r) near.emplace_back(d, j);
      }
      if (near.size() < 3) continue;
      std::sort(near.begin(), near.end());
      if (near.size() > 8) near.resize(8);

      // 构建成员列表，从全邻域开始并允许逐步剔除最远离群块（最多尝试 4 次）
      std::vector<int> members;
      members.reserve(near.size() + 1);
      members.push_back(i);
      for (const auto& pr : near) members.push_back(pr.second);

      bool seed_hit = false;
      for (int attempt = 0; attempt < 4 && members.size() >= 4; ++attempt) {
        if (!markMaskSeen(members)) {
          collectHullPoints(labels, blobs, members, hull_pts);
          if (hull_pts.size() >= 4) {
            cv::convexHull(hull_pts, hull);
            std::vector<cv::Point2f> quad;
            if (extractQuadFromHull(hull, quad)) {
              if (addCandidateIfValid(quad)) {
                markCoveredByQuad(quad);
                seed_hit = true;
                break;
              }
            }
          }
        }
        if (members.size() <= 4) break;
        // 剔除离当前簇均值中心最远的非种子块（保护种子本身不被删掉）
        cv::Point2f mc(0.f, 0.f);
        for (int idx : members) mc += blobs[idx].center;
        mc *= (1.0f / static_cast<float>(members.size()));
        size_t far_k = 1;
        float far_d = -1.0f;
        for (size_t k = 1; k < members.size(); ++k) {
          float d = static_cast<float>(cv::norm(blobs[members[k]].center - mc));
          if (d > far_d) {
            far_d = d;
            far_k = k;
          }
        }
        members.erase(members.begin() + static_cast<long>(far_k));
      }

      // 若多块干扰仍未命中，额外尝试“种子 + 最近的 3 块”
      if (!seed_hit && near.size() >= 3) {
        std::vector<int> m4 = {i, near[0].second, near[1].second, near[2].second};
        if (!markMaskSeen(m4)) {
          collectHullPoints(labels, blobs, m4, hull_pts);
          if (hull_pts.size() >= 4) {
            cv::convexHull(hull_pts, hull);
            std::vector<cv::Point2f> quad;
            if (extractQuadFromHull(hull, quad)) {
              if (addCandidateIfValid(quad)) {
                markCoveredByQuad(quad);
              }
            }
          }
        }
      }
    }

    // ----- 策略 B：3-大L 平行四边形重构（仅在策略 A 未命中时触发，专救右上角退化/远距丢失）-----
    if (results.empty()) {
      const int max_l = std::min(n, 14);
      for (int ib = 0; ib < max_l; ++ib) {
        const BlobInfo& bb = blobs[ib];
        if (bb.size < 3.5f) continue;

        // 找与 ib 尺度接近、距离最近的最多 6 个相邻大 L 候选（严格限制 O(1) 复杂度）
        std::vector<std::pair<float, int>> adj_d;
        for (int j = 0; j < max_l; ++j) {
          if (j == ib) continue;
          const float s_max = std::max(bb.size, blobs[j].size);
          const float s_min = std::min(bb.size, blobs[j].size);
          if (s_max > 1.95f * s_min) continue;
          const float d = static_cast<float>(cv::norm(blobs[j].center - bb.center));
          const float s_mean = 0.5f * (bb.size + blobs[j].size);
          if (d >= 0.95f * s_mean && d <= 3.1f * s_mean) {
            adj_d.emplace_back(d, j);
          }
        }
        if (adj_d.size() < 2) continue;
        std::sort(adj_d.begin(), adj_d.end());
        if (adj_d.size() > 6) adj_d.resize(6);

        for (size_t p = 0; p < adj_d.size(); ++p) {
          for (size_t q = p + 1; q < adj_d.size(); ++q) {
            const int ia = adj_d[p].second;
            const int ic = adj_d[q].second;
            cv::Point2f va = blobs[ia].center - bb.center;
            cv::Point2f vc = blobs[ic].center - bb.center;
            float la = adj_d[p].first;
            float lc = adj_d[q].first;
            float ratio = std::max(la, lc) / std::max(1e-3f, std::min(la, lc));
            if (ratio > 1.95f) continue;
            float cos_ang = std::fabs(va.dot(vc) / std::max(1e-3f, la * lc));
            if (cos_ang > 0.62f) continue;  // 透视直角约 [51°, 129°]

            // 极速灰度预过滤（<1us）：中心与两条边中点必须明显暗于 3 个大 L 的真实臂像素峰值
            // （空心 L 质心位于内凹暗区，故用连通域像素峰值 peak_gray 而非质心采样），
            // 瞬间淘汰绝大多数背景噪声三元组，避免多余的像素收集与凸包计算！
            cv::Point2f mid_ctr = (blobs[ia].center + blobs[ic].center) * 0.5f;
            cv::Point2f mid_ba = (bb.center + blobs[ia].center) * 0.5f;
            cv::Point2f mid_bc = (bb.center + blobs[ic].center) * 0.5f;
            float v_ctr = sampleBilinear(gray, mid_ctr);
            float v_mba = sampleBilinear(gray, mid_ba);
            float v_mbc = sampleBilinear(gray, mid_bc);
            float v_min_l =
                std::min({blobs[ia].peak_gray, bb.peak_gray, blobs[ic].peak_gray});
            // 若 3 个块自身臂峰值都不比中心和边中点亮，立刻跳过（相对噪声底限）
            const float min_l_diff = std::max(5.0f, 0.06f * v_min_l);
            if (v_min_l - v_ctr < min_l_diff &&
                (v_min_l - std::min(v_mba, v_mbc) < min_l_diff)) {
              continue;
            }

            // 预测第 4 个角位置：若有小块落在附近则直接纳入做 4 块凸包
            cv::Point2f pred_d = blobs[ia].center + blobs[ic].center - bb.center;
            float tol = 0.45f * 0.5f * (la + lc);
            std::vector<int> m_with_tr = {ia, ib, ic};
            for (int k = 0; k < n; ++k) {
              if (k == ia || k == ib || k == ic) continue;
              if (cv::norm(blobs[k].center - pred_d) <= tol &&
                  blobs[k].size <= 1.5f * bb.size) {
                m_with_tr.push_back(k);
              }
            }

            if (m_with_tr.size() >= 4) {
              collectHullPoints(labels, blobs, m_with_tr, hull_pts);
              if (hull_pts.size() >= 4) {
                cv::convexHull(hull_pts, hull);
                std::vector<cv::Point2f> quad;
                if (extractQuadFromHull(hull, quad) && addCandidateIfValid(quad)) {
                  continue;
                }
              }
            }

            // 即使右上角完全低于二值阈值，仍用 3 个大 L 外切线重构精确外框并在原灰度验收
            std::vector<cv::Point2f> recon_quad;
            if (reconstructQuadFrom3Ls(labels, blobs, ia, ib, ic, recon_quad)) {
              addCandidateIfValid(recon_quad);
            }
          }
        }
      }
    }

    if (!results.empty()) break;  // 当前档已稳定找到高质量目标，立即早退
  }

  std::sort(results.begin(), results.end(),
            [](const MarkerResult& a, const MarkerResult& b) {
              return a.score_ > b.score_;
            });
  return results;
}

}  // namespace

MarkerDetector::MarkerDetector() {}

std::vector<MarkerResult> MarkerDetector::detectMultiple(const cv::Mat& frame) {
  return detectInternal(frame, frame.cols, frame.rows);
}

std::vector<MarkerResult> MarkerDetector::detectInRoi(const cv::Mat& frame,
                                                      const cv::Rect& roi) {
  if (frame.empty()) return {};
  cv::Rect clipped = roi & cv::Rect(0, 0, frame.cols, frame.rows);
  if (clipped.width < 28 || clipped.height < 28) return {};

  cv::Mat sub = frame(clipped);
  std::vector<MarkerResult> res = detectInternal(sub, frame.cols, frame.rows);
  const cv::Point2f offset(static_cast<float>(clipped.x),
                           static_cast<float>(clipped.y));
  for (auto& r : res) {
    for (auto& p : r.points_) p += offset;
    r.bounding_box_.x += clipped.x;
    r.bounding_box_.y += clipped.y;
  }
  return res;
}

bool MarkerDetector::refineCornersOnHd(const cv::Mat& gray_hd,
                                       const std::vector<cv::Point2f>& quad_algo,
                                       int algo_w, int algo_h,
                                       std::vector<cv::Point2f>& out_quad_hd) {
  if (quad_algo.size() != 4 || algo_w <= 0 || algo_h <= 0 ||
      gray_hd.empty() || gray_hd.channels() != 1) {
    return false;
  }

  // 精确还原 cv::resize(INTER_LINEAR) 的像素中心映射：
  // x_hd = (x_algo + 0.5) * (hd_w / algo_w) - 0.5
  const float sx = static_cast<float>(gray_hd.cols) / static_cast<float>(algo_w);
  const float sy = static_cast<float>(gray_hd.rows) / static_cast<float>(algo_h);
  out_quad_hd.resize(4);
  for (int i = 0; i < 4; ++i) {
    out_quad_hd[i] = cv::Point2f((quad_algo[i].x + 0.5f) * sx - 0.5f,
                                 (quad_algo[i].y + 0.5f) * sy - 0.5f);
  }

  // 质心，用于确定每条边的朝外法向量
  cv::Point2f center(0.f, 0.f);
  for (const auto& p : out_quad_hd) center += p;
  center *= 0.25f;

  // 沿每条外边的两段亮臂区间 [0.08..0.30] 和 [0.70..0.92] 垂直搜索“外暗->内亮”陡梯度
  // （避开中间 20mm 暗缺口与角点圆弧，完全不受 L 臂内拐角干扰）
  cv::Point2f line_p[4], line_d[4];
  bool edge_ok[4] = {false, false, false, false};

  const float ts[8] = {0.09f, 0.15f, 0.21f, 0.27f, 0.73f, 0.79f, 0.85f, 0.91f};

  for (int e = 0; e < 4; ++e) {
    const cv::Point2f& a = out_quad_hd[e];
    const cv::Point2f& b = out_quad_hd[(e + 1) % 4];
    cv::Point2f edge_vec = b - a;
    float edge_len = static_cast<float>(cv::norm(edge_vec));
    if (edge_len < 16.0f) continue;

    cv::Point2f tangent = edge_vec * (1.0f / edge_len);
    cv::Point2f outward(-tangent.y, tangent.x);
    cv::Point2f mid = (a + b) * 0.5f;
    if (outward.dot(mid - center) < 0.0f) outward = -outward;

    // 搜索半宽随目标尺寸缩放（2.5 ~ 4.5 px，限制在 8mm 臂宽之内防止越过内边）
    const int half_search = std::clamp(static_cast<int>(std::lround(edge_len * 0.045f)), 2, 4);
    const int prof_len = 2 * half_search + 3;  // 多留 1 像素算中心差分

    std::vector<cv::Point2f> edge_pts;
    edge_pts.reserve(8);

    for (float t : ts) {
      cv::Point2f base = a + edge_vec * t;
      // 检查端点不越界
      cv::Point2f p_out = base + outward * static_cast<float>(half_search + 1);
      cv::Point2f p_in = base - outward * static_cast<float>(half_search + 1);
      if (!insideImage(gray_hd, p_out, 1.0f) || !insideImage(gray_hd, p_in, 1.0f)) {
        continue;
      }

      // 采样：s 从 -(half_search+1)（内侧）到 +(half_search+1)（外侧）
      float prof[16];
      float prof_min = 255.0f, prof_max = 0.0f;
      for (int k = 0; k < prof_len; ++k) {
        float s = static_cast<float>(k - (half_search + 1));
        float pv = sampleBilinear(gray_hd, base + outward * s);
        prof[k] = pv;
        if (pv < prof_min) prof_min = pv;
        if (pv > prof_max) prof_max = pv;
      }

      // 找最强的“内亮 -> 外暗”梯度：按局部对比度动态缩放门限，消除弱光/渐变跳边
      const float local_quad_contrast = std::max(0.0f, prof_max - prof_min);
      int best_k = -1;
      float best_g = std::clamp(0.15f * local_quad_contrast, 4.0f, 12.0f);
      for (int k = 1; k < prof_len - 1; ++k) {
        float g = prof[k - 1] - prof[k + 1];
        if (g > best_g) {
          best_g = g;
          best_k = k;
        }
      }
      if (best_k < 0) continue;

      // 抛物线亚像素峰值精定位
      float sub_offset = 0.0f;
      if (best_k >= 2 && best_k <= prof_len - 3) {
        float gm = prof[best_k - 2] - prof[best_k];
        float g0 = best_g;
        float gp = prof[best_k] - prof[best_k + 2];
        float denom = gm - 2.0f * g0 + gp;
        if (std::fabs(denom) > 1e-3f) {
          sub_offset = std::clamp(0.5f * (gm - gp) / denom, -0.5f, 0.5f);
        }
      }
      float s_best = static_cast<float>(best_k - (half_search + 1)) + sub_offset;
      edge_pts.push_back(base + outward * s_best);
    }

    if (edge_pts.size() >= 3 && fitLine2D(edge_pts, line_p[e], line_d[e])) {
      // 确保拟合直线方向与原边接近（防偏转超过 12°）
      if (std::fabs(line_d[e].dot(tangent)) >= 0.978f) {
        edge_ok[e] = true;
      }
    }
    if (!edge_ok[e]) {
      line_p[e] = mid;
      line_d[e] = tangent;
    }
  }

  // 四条边求交得到精修角点（单点位移上限 3.5px，超限则回退粗角点）
  std::vector<cv::Point2f> refined(4);
  for (int i = 0; i < 4; ++i) {
    int prev_e = (i + 3) % 4;
    int next_e = i;
    cv::Point2f inter;
    if ((edge_ok[prev_e] || edge_ok[next_e]) &&
        intersectLines(line_p[prev_e], line_d[prev_e], line_p[next_e], line_d[next_e], inter) &&
        cv::norm(inter - out_quad_hd[i]) <= 3.5) {
      refined[i] = inter;
    } else {
      refined[i] = out_quad_hd[i];
    }
  }
  out_quad_hd = std::move(refined);
  return true;
}

std::vector<cv::Point2f> MarkerDetector::sortPoints(
    const std::vector<cv::Point2f>& pts) {
  std::vector<cv::Point2f> sorted;
  if (!orderQuadClockwise(pts, sorted)) return pts;
  return sorted;
}
