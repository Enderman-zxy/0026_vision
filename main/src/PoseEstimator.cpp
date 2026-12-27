#include "PoseEstimator.h"

#include <PoseLib/poselib.h>

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>

#include "maix_basic.hpp"

namespace {
// 位姿精化迭代次数（4 点 6DoF 修正雅可比后通常 3~5 次即收敛到机器精度）
constexpr int kRefineIters = 10;
// 重投影 RMS 上限（320x240 模型像素）
constexpr double kMaxReprojRmsPx = 5.0;

double evalReprojCost(const std::vector<cv::Point2d>& obs_norm,
                      const std::vector<Eigen::Vector3d>& obj_pts,
                      const Eigen::Matrix3d& R, const Eigen::Vector3d& t,
                      bool& valid) {
  valid = true;
  double cost = 0.0;
  for (size_t k = 0; k < obj_pts.size(); ++k) {
    const Eigen::Vector3d Pc = R * obj_pts[k] + t;
    if (Pc.z() <= 1e-4) {
      valid = false;
      return std::numeric_limits<double>::max();
    }
    const double u = Pc.x() / Pc.z();
    const double v = Pc.y() / Pc.z();
    const double du = u - obs_norm[k].x;
    const double dv = v - obs_norm[k].y;
    cost += du * du + dv * dv;
  }
  return cost;
}
}  // namespace

PoseEstimator::PoseEstimator(const cv::Mat& camera_matrix,
                             const cv::Mat& dist_coeffs,
                             const CameraExtrinsics& extrinsics)
    : camera_matrix_(camera_matrix.clone()),
      dist_coeffs_(dist_coeffs.clone()),
      extrinsics_(extrinsics) {}

bool PoseEstimator::pixelToNormalized(const cv::Point2f& px,
                                      cv::Point2d& norm) const {
  if (camera_matrix_.empty() || camera_matrix_.rows < 3) return false;
  const double fx = camera_matrix_.at<double>(0, 0);
  const double fy = camera_matrix_.at<double>(1, 1);
  const double cx = camera_matrix_.at<double>(0, 2);
  const double cy = camera_matrix_.at<double>(1, 2);
  if (std::fabs(fx) < 1e-9 || std::fabs(fy) < 1e-9) return false;

  const double xd = (px.x - cx) / fx;
  const double yd = (px.y - cy) / fy;

  if (dist_coeffs_.empty() || dist_coeffs_.total() < 4) {
    norm = cv::Point2d(xd, yd);
    return true;
  }

  const double k1 = dist_coeffs_.at<double>(0, 0);
  const double k2 = dist_coeffs_.at<double>(0, 1);
  const double p1 = dist_coeffs_.at<double>(0, 2);
  const double p2 = dist_coeffs_.at<double>(0, 3);
  const double k3 =
      (dist_coeffs_.total() >= 5) ? dist_coeffs_.at<double>(0, 4) : 0.0;

  double x = xd, y = yd;
  for (int i = 0; i < 8; ++i) {
    const double r2 = x * x + y * y;
    const double r4 = r2 * r2;
    const double r6 = r4 * r2;
    const double radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;
    if (std::fabs(radial) < 1e-9) return false;
    const double dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
    const double dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
    x = (xd - dx) / radial;
    y = (yd - dy) / radial;
    if (!std::isfinite(x) || !std::isfinite(y)) return false;
  }
  norm = cv::Point2d(x, y);
  return true;
}

// 用全部点做 6 自由度 Levenberg-Marquardt 精化：min sum || pi(R*X + t) - p ||^2
// 状态更新：R <- exp([w]_x) * R, t <- t + dt
// 对应一阶增量：d(R*X + t) = -[R*X]_x * w + dt（修复旧版误用 [R*X+t]_x 导致的发散 bug！）
bool PoseEstimator::refinePose(const std::vector<cv::Point2d>& obs_norm,
                               const std::vector<Eigen::Vector3d>& obj_pts,
                               Eigen::Matrix3d& R, Eigen::Vector3d& t) const {
  const int n = static_cast<int>(obs_norm.size());
  if (n < 4 || static_cast<int>(obj_pts.size()) != n) return false;

  bool valid = false;
  double cur_cost = evalReprojCost(obs_norm, obj_pts, R, t, valid);
  if (!valid) return false;

  double lambda = 1e-4;
  for (int iter = 0; iter < kRefineIters; ++iter) {
    Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 1> b = Eigen::Matrix<double, 6, 1>::Zero();

    for (int i = 0; i < n; ++i) {
      const Eigen::Vector3d RX = R * obj_pts[i];
      const Eigen::Vector3d Pc = RX + t;
      if (Pc.z() <= 1e-5) return false;
      const double iz = 1.0 / Pc.z();
      const double iz2 = iz * iz;
      const double u = Pc.x() * iz;
      const double v = Pc.y() * iz;

      Eigen::Matrix<double, 2, 1> r;
      r << u - obs_norm[i].x, v - obs_norm[i].y;

      Eigen::Matrix<double, 2, 3> Jp;
      Jp << iz, 0.0, -Pc.x() * iz2, 0.0, iz, -Pc.y() * iz2;

      Eigen::Matrix3d RX_hat;
      RX_hat << 0.0, -RX.z(), RX.y(), RX.z(), 0.0, -RX.x(), -RX.y(), RX.x(), 0.0;

      Eigen::Matrix<double, 2, 6> J;
      J.block<2, 3>(0, 0) = -Jp * RX_hat;  // 精确匹配 R <- exp([w]_x) * R
      J.block<2, 3>(0, 3) = Jp;            // 精确匹配 t <- t + dt

      H += J.transpose() * J;
      b += J.transpose() * r;
    }

    Eigen::Matrix<double, 6, 6> H_damped = H;
    H_damped.diagonal().array() += lambda * (1.0 + H.diagonal().array());
    const Eigen::Matrix<double, 6, 1> dx = H_damped.ldlt().solve(-b);
    if (!dx.allFinite()) return false;

    Eigen::Matrix3d R_new = R;
    const Eigen::Vector3d w = dx.head<3>();
    const double angle = w.norm();
    if (angle > 1e-12) {
      R_new = Eigen::AngleAxisd(angle, w / angle).toRotationMatrix() * R;
    }
    const Eigen::Vector3d t_new = t + dx.tail<3>();

    bool ok_new = false;
    const double new_cost = evalReprojCost(obs_norm, obj_pts, R_new, t_new, ok_new);
    if (ok_new && new_cost < cur_cost) {
      R = R_new;
      t = t_new;
      cur_cost = new_cost;
      lambda = std::max(1e-7, lambda * 0.3);
      if (dx.norm() < 1e-9) break;
    } else {
      lambda = std::min(1e4, lambda * 5.0);
    }
  }
  return R.allFinite() && t.allFinite();
}

bool PoseEstimator::solve(const std::vector<cv::Point2f>& image_points,
                          const std::vector<cv::Point3f>& object_points) {
  if (image_points.size() < 4 || image_points.size() != object_points.size() ||
      camera_matrix_.empty() || camera_matrix_.rows < 3 ||
      camera_matrix_.cols < 3) {
    return false;
  }

  const double fx = camera_matrix_.at<double>(0, 0);
  const double fy = camera_matrix_.at<double>(1, 1);

  std::vector<cv::Point2d> obs_norm;
  std::vector<Eigen::Vector3d> obj_pts;
  obs_norm.reserve(image_points.size());
  obj_pts.reserve(object_points.size());

  for (size_t i = 0; i < image_points.size(); ++i) {
    cv::Point2d n;
    if (!pixelToNormalized(image_points[i], n)) return false;
    obs_norm.push_back(n);
    obj_pts.push_back(Eigen::Vector3d(object_points[i].x, object_points[i].y,
                                      object_points[i].z));
  }

  std::vector<Eigen::Vector3d> bearings;
  bearings.reserve(obs_norm.size());
  for (const auto& n : obs_norm) {
    Eigen::Vector3d b(n.x, n.y, 1.0);
    b.normalize();
    bearings.push_back(b);
  }

  // 双三元组 P3P 采样：优先用 3 个大 L 角点 {0, 2, 3}（避开易扰动的右上小角标 1），
  // 同时补充 {0, 1, 2} 防止平面多解陷入局部极小，然后对最优候选做完整 4 点 LM 精化。
  const int triplets[2][3] = {{0, 2, 3}, {0, 1, 2}};
  double best_cost = std::numeric_limits<double>::max();
  Eigen::Matrix3d best_R = Eigen::Matrix3d::Identity();
  Eigen::Vector3d best_t = Eigen::Vector3d::Zero();
  bool found = false;

  for (int ti = 0; ti < 2; ++ti) {
    std::vector<Eigen::Vector3d> x3 = {
        bearings[triplets[ti][0]], bearings[triplets[ti][1]], bearings[triplets[ti][2]]};
    std::vector<Eigen::Vector3d> X3 = {
        obj_pts[triplets[ti][0]], obj_pts[triplets[ti][1]], obj_pts[triplets[ti][2]]};
    std::vector<poselib::CameraPose> poses;
    if (poselib::p3p(x3, X3, &poses) == 0 || poses.empty()) continue;

    for (const auto& p : poses) {
      Eigen::Matrix3d R = p.R();
      Eigen::Vector3d t = p.t;
      bool ok = false;
      double cost = evalReprojCost(obs_norm, obj_pts, R, t, ok);
      if (!ok) continue;

      Eigen::Matrix3d R_ref = R;
      Eigen::Vector3d t_ref = t;
      if (refinePose(obs_norm, obj_pts, R_ref, t_ref)) {
        bool ok_ref = false;
        double cost_ref = evalReprojCost(obs_norm, obj_pts, R_ref, t_ref, ok_ref);
        if (ok_ref && cost_ref < cost) {
          R = R_ref;
          t = t_ref;
          cost = cost_ref;
        }
      }
      if (cost < best_cost) {
        best_cost = cost;
        best_R = R;
        best_t = t;
        found = true;
      }
    }
  }
  if (!found) return false;

  const double rms_px =
      std::sqrt(best_cost / static_cast<double>(obj_pts.size())) *
      std::sqrt((fx * fx + fy * fy) * 0.5);
  if (!std::isfinite(rms_px) || rms_px > kMaxReprojRmsPx) return false;

  Eigen::AngleAxisd aa(best_R);
  cv::Vec3d rvec(0, 0, 0);
  if (aa.angle() > 1e-9) {
    const Eigen::Vector3d axis = aa.axis() * aa.angle();
    rvec = cv::Vec3d(axis.x(), axis.y(), axis.z());
  }

  R_eigen_ = best_R;
  tvec_ = cv::Vec3d(best_t.x(), best_t.y(), best_t.z());
  rvec_ = rvec;
  has_pose_ = true;
  return true;
}

bool PoseEstimator::getGroundOffset(double& right_mm, double& forward_mm,
                                    double& height_residual_mm) const {
  if (!has_pose_) return false;
  const double xc = tvec_[0], yc = tvec_[1], zc = tvec_[2];
  const double target_minus_cam =
      extrinsics_.target_height_m - extrinsics_.cam_height_m;
  const double right = xc;

  const double range2 = xc * xc + yc * yc + zc * zc;
  const double horizontal2 =
      range2 - xc * xc - target_minus_cam * target_minus_cam;
  double forward = 0.0;
  if (horizontal2 > 1e-8) {
    forward = std::sqrt(horizontal2);
  } else {
    const double th = extrinsics_.pitch_deg * M_PI / 180.0;
    const double s = std::sin(th), c = std::cos(th);
    forward = c * zc - s * yc;
  }

  const double th = extrinsics_.pitch_deg * M_PI / 180.0;
  const double s = std::sin(th), c = std::cos(th);
  const double up = -s * zc - c * yc;

  right_mm = right * 1000.0;
  forward_mm = (forward + extrinsics_.cam_forward_m) * 1000.0;
  height_residual_mm = (up - target_minus_cam) * 1000.0;
  return std::isfinite(right_mm) && std::isfinite(forward_mm);
}

void PoseEstimator::drawAxis(cv::Mat& frame, float axis_length) {
  if (!has_pose_) return;
  std::vector<cv::Point3f> axis_points = {
      cv::Point3f(0, 0, 0), cv::Point3f(axis_length, 0, 0),
      cv::Point3f(0, 0, axis_length)};

  std::vector<cv::Point2f> image_points;
  double fx = camera_matrix_.at<double>(0, 0);
  double fy = camera_matrix_.at<double>(1, 1);
  double cx = camera_matrix_.at<double>(0, 2);
  double cy = camera_matrix_.at<double>(1, 2);

  Eigen::Vector3d t_eigen(tvec_[0], tvec_[1], tvec_[2]);

  for (const auto& pt : axis_points) {
    Eigen::Vector3d P_w(pt.x, pt.y, pt.z);
    Eigen::Vector3d P_c = R_eigen_ * P_w + t_eigen;
    if (P_c.z() <= 0) {
      image_points.push_back(cv::Point2f(-1, -1));
      continue;
    }
    double u = fx * (P_c.x() / P_c.z()) + cx;
    double v = fy * (P_c.y() / P_c.z()) + cy;
    image_points.push_back(cv::Point2f(static_cast<float>(u), static_cast<float>(v)));
  }

  if (image_points[0].x >= 0 && image_points[1].x >= 0 &&
      image_points[2].x >= 0) {
    cv::line(frame, image_points[0], image_points[1], cv::Scalar(0, 0, 255), 3);
    cv::line(frame, image_points[0], image_points[2], cv::Scalar(255, 0, 0), 3);
  }
}
