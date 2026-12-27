#pragma once

#include <Eigen/Dense>
#include <opencv2/opencv.hpp>
#include <vector>

struct CameraExtrinsics {
  // 光轴相对水平面的下俯角（度），正值 = 镜头朝下看。
  double pitch_deg = 0.0;
  // 相机光心离地高度（米）。
  double cam_height_m = 0.20;
  // MARK 灯中心离地高度（米）。
  double target_height_m = 0.135;
  // 相机光心相对车体旋转中心的前向偏移（米），装在车头前方为正。
  double cam_forward_m = 0.0;
};

class PoseEstimator {
 public:
  PoseEstimator(const cv::Mat& camera_matrix, const cv::Mat& dist_coeffs,
                const CameraExtrinsics& extrinsics = CameraExtrinsics());

  // 位姿解算（>=4 个点，双三元组 P3P 初值 + 修正雅可比的 4 点 6DoF 高斯牛顿精化）
  bool solve(const std::vector<cv::Point2f>& image_points,
             const std::vector<cv::Point3f>& object_points);

  // 绘制坐标轴
  void drawAxis(cv::Mat& frame, float axis_length);

  cv::Vec3d getTvec() const { return tvec_; }
  cv::Vec3d getRvec() const { return rvec_; }
  const Eigen::Matrix3d& getR() const { return R_eigen_; }

  bool getGroundOffset(double& right_mm, double& forward_mm,
                       double& height_residual_mm) const;
  bool pixelToNormalized(const cv::Point2f& px, cv::Point2d& norm) const;

 private:
  bool refinePose(const std::vector<cv::Point2d>& obs_norm,
                  const std::vector<Eigen::Vector3d>& obj_pts,
                  Eigen::Matrix3d& R, Eigen::Vector3d& t) const;

  cv::Mat camera_matrix_;
  cv::Mat dist_coeffs_;
  CameraExtrinsics extrinsics_;

  bool has_pose_ = false;
  cv::Vec3d rvec_ = cv::Vec3d(0, 0, 0);
  cv::Vec3d tvec_ = cv::Vec3d(0, 0, 0);
  Eigen::Matrix3d R_eigen_ = Eigen::Matrix3d::Identity();
};
