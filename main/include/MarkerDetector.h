#pragma once

#include <opencv2/opencv.hpp>
#include <vector>

struct MarkerResult {
  bool detected_ = false;
  std::vector<cv::Point2f> points_;
  cv::Rect bounding_box_;
  float score_ = 0.0f;
};

/*
 * MarkerDetector 类用于检测图像中的兑换框 MARK 标记（规则手册图 3-6 / 图 3-7），
 * 返回有序四角点（左上 -> 右上 -> 右下 -> 左下）、边界框与质量分。
 *
 * 采用局部白顶帽（强/正常/弱光及眩光不变）+ 连通域真实像素面积 +
 * 防链式误并的局部锚点组合 / 3-大L 平行四边形重构 + 原始灰度 36 点光学签名验证。
 */
class MarkerDetector {
 public:
  MarkerDetector();

  // 全图检测，结果按综合质量分降序排列
  std::vector<MarkerResult> detectMultiple(const cv::Mat& frame);

  // 局部 ROI 快速检测（返回坐标已还原至整图坐标系），用于连续追踪加速
  std::vector<MarkerResult> detectInRoi(const cv::Mat& frame,
                                        const cv::Rect& roi);

  // 在高分辨率灰度图上沿 MARK 四条外边做 1D 梯度直线拟合求交，
  // 精修四个外角点（避免 cornerSubPix 被 L 臂内拐角/小方块吸偏）
  static bool refineCornersOnHd(const cv::Mat& gray_hd,
                                const std::vector<cv::Point2f>& quad_algo,
                                int algo_w, int algo_h,
                                std::vector<cv::Point2f>& out_quad_hd);

 private:
  std::vector<cv::Point2f> sortPoints(const std::vector<cv::Point2f>& pts);
};
