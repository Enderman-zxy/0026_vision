#pragma once

#include <cstdint>
#include <opencv2/opencv.hpp>
#include <vector>

struct ExitTagResult {
  bool detected = false;
  int id = -1;
  int16_t err_x = 0;
  int16_t err_y = 0;
  int16_t width_px = 0;
  // 浮点高精度偏差与宽度（避免 320->640 放大时的 2px 偶数量化步长）
  float err_x_f = 0.0f;
  float err_y_f = 0.0f;
  float width_px_f = 0.0f;
  std::vector<cv::Point2f> corners;
  cv::Point2f center{0.f, 0.f};
  // 命中时的旋转（0~3，90 度步进），调试用
  int rotation = 0;
  // 最小汉明距离
  int hamming = 99;
  // 采样到的 6x6=36 位（行优先，bit35 是左上角），现场排错用
  uint64_t observed_bits = 0;

  ExitTagResult() {}
};

class ExitTagRecognizer {
 public:
  /**
   * @param cx 计算 err_x 用的零点（应传 320x240 标定主点）；传负数则用图像几何中心
   * @param cy 同上
   */
  explicit ExitTagRecognizer(float cx = -1.f, float cy = -1.f);

  /**
   * @brief 识别图像中的“结束兑换视觉标签”（任意 AprilTag TAG36H11 家族成员，共 587 个 ID）
   *
   * 采用 AprilTag-2 风格分块极值自适应阈值 + RETR_CCOMP（兼容暗背景/嵌套黑框）+
   * 多容差四边形提取 + 原始灰度 1D 边缘直线精修 + 双平面线性灰度模型（抗阴影/强光渐变）+
   * 全家族 587 码字 4 旋转汉明快速解码。
   */
  bool detect(cv::Mat& frame, int img_w, int img_h, ExitTagResult& result);

  /**
   * @brief 在低分辨率检测四边形、在高分辨率灰度图上精修角点并解码（更远更灵敏且保持低延迟）
   */
  bool detectWithHd(const cv::Mat& frame_algo, const cv::Mat& frame_hd,
                    ExitTagResult& result);

  /**
   * @brief 在局部 ROI 内快速检测（坐标已还原至整图坐标系），用于追踪态加速
   */
  bool detectInRoi(const cv::Mat& frame_algo, const cv::Mat& frame_hd,
                   const cv::Rect& roi_algo, ExitTagResult& result);

 private:
  struct CodeEntry {
    uint64_t code;
    uint16_t id;
    uint8_t rot;
  };

  bool runPipeline(const cv::Mat& gray_algo, const cv::Mat* gray_hd,
                   const cv::Point2f& algo_offset, int full_w, int full_h,
                   ExitTagResult& result) const;

  bool tryBinary(const cv::Mat& gray_algo, const cv::Mat* gray_hd,
                 const cv::Mat& binary, const cv::Point2f& algo_offset,
                 int full_w, int full_h, float zero_x, float zero_y,
                 ExitTagResult& result) const;

  void lookupTag36h11(uint64_t obs_bits, int& best_id, int& best_rot,
                      int& best_hamming, int& second_hamming) const;

  float cx_ = -1.f;
  float cy_ = -1.f;
  std::vector<CodeEntry> codebook_;
};
