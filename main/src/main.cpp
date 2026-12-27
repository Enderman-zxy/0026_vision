// 串口通信开关， 1=关闭串口，使用终端输出，0=开启串口
#define MOCK_UART 0
// 防抖开关，1=打开防抖，0=关闭防抖
#define ENABLE_DEBOUNCE 1
// 单位开关，1=x坐标单位为毫米，0=x坐标单位为像素
#define MM_OR_PX 0
// 调试开关，1=打印详细日志，0=只打印warn和error
// #define DEBUG_VERBOSE 0
// 特殊状态返回开关 0=特殊状态（未检测到）下不返回
// 1=特殊状态（未检测到）下返回特殊值
#define SPECIAL_STATUS 0
// 时间测量开关 1=开启时间测量 0=关闭时间测量
#define TIME_MEASURE 1

// #include "main.h"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "ExitTagRecognizer.h"
#include "MarkerDetector.h"
#include "PoseEstimator.h"
// #include "VideoProcessor.h"
#include "maix_basic.hpp"
#include "maix_camera.hpp"
#include "maix_err.hpp"
// #include "maix_display.hpp"
#include "maix_image.hpp"
#include "maix_image_cv.hpp"
#include "maix_key.hpp"
#include "maix_log.hpp"
#include "maix_pinmap.hpp"
#include "maix_time.hpp"
#include "maix_uart.hpp"
#include "opencv2/freetype.hpp"
#include "opencv2/opencv.hpp"

using namespace maix;

const int CAM_W = 640;
const int CAM_H = 480;
// 检测统一缩到 320x240，角点与退出码采样回到 640x480 原图精修，
// 兼顾 20~25ms 延迟预算与远距/高精度位姿要求。
const int ALGO_W = 320;
const int ALGO_H = 240;
const int CALIB_W = 320;
const int CALIB_H = 240;

// MARK 灯外廓 80x80mm（规则手册图 3-7 / 图 5-8）。
const float MARKER_SIZE_M = 0.08f;
const float HALF_SIZE = MARKER_SIZE_M / 2.0f;

const std::vector<cv::Point3f> L_MARKER_3D_POINTS = {
    {-HALF_SIZE, -HALF_SIZE, 0},
    {HALF_SIZE, -HALF_SIZE, 0},
    {HALF_SIZE, HALF_SIZE, 0},
    {-HALF_SIZE, HALF_SIZE, 0}};

// 边沿补偿（640x480 像素，外扩每条边；默认 0）。
const float kQuadEdgeGrowPx = 0.0f;

// ===== 相机安装外参 ========================================================
CameraExtrinsics kCameraExtrinsics = {
    -10.0,  // pitch_deg      光轴下俯角（度），正 = 向下看
    0.08,   // cam_height_m   相机光心离地高度（米）—— 必须实测
    0.135,  // target_height_m MARK 灯中心离地高度（米，规则手册推算，不用改）
    0.12,   // cam_forward_m  相机相对车体旋转中心的前移量（米）
};

// 相机参数（标定在 320x240）
cv::Mat camera_matrix = (cv::Mat_<double>(3, 3) << 249.7885517, 0., 162.208795,
                         0., 249.9703717, 115.9213142, 0., 0., 1.);
cv::Mat dist_coeffs = (cv::Mat_<double>(1, 5) << -0.00517909478, -0.00654534888,
                       0.00124095615, -0.0000318773159, 0.0925784765);

MarkerDetector l_marker_detector;
PoseEstimator l_marker_pose(camera_matrix, dist_coeffs, kCameraExtrinsics);
// 退出标志在 ALGO_W x ALGO_H 坐标系下返回浮点中心偏差，零点用同一套 320x240 主点
ExitTagRecognizer exit_tag_recognizer(
    static_cast<float>(camera_matrix.at<double>(0, 2) * ALGO_W / CALIB_W),
    static_cast<float>(camera_matrix.at<double>(1, 2) * ALGO_H / CALIB_H));

enum VisionMode {
  STATE_TRACK_BOX,
  STATE_TRACK_EXIT,
  STATE_IDLE,
  STATE_FINISHED
};
VisionMode current_state = STATE_IDLE;

// 追踪态时序 ROI 加速缓存（320x240 坐标系；ROI 未命中时当帧无缝回退全图）
cv::Rect last_box_roi;
bool has_box_roi = false;
cv::Rect last_exit_roi;
bool has_exit_roi = false;

static cv::Rect expandRoi(const cv::Rect& bbox, float scale, int min_w,
                          int min_h, int img_w, int img_h) {
  const float cx = bbox.x + bbox.width * 0.5f;
  const float cy = bbox.y + bbox.height * 0.5f;
  const int rw = std::max(min_w, static_cast<int>(std::lround(bbox.width * scale)));
  const int rh = std::max(min_h, static_cast<int>(std::lround(bbox.height * scale)));
  cv::Rect r(static_cast<int>(std::lround(cx - rw * 0.5f)),
             static_cast<int>(std::lround(cy - rh * 0.5f)), rw, rh);
  return r & cv::Rect(0, 0, img_w, img_h);
}

// 退出标志“大致居中”像素容差（640 尺度约 ±6.25% 视场，0.5~0.6m 处约 ±4cm；
// 置于 ENABLE_DEBOUNCE 宏之外，确保关闭防抖时也能正常编译）
const int EXIT_ALIGN_TOLERANCE_PX = 40;

#if ENABLE_DEBOUNCE
const int MIN_DETECTED_FRAMES = 2;
const int MAX_LOST_FRAMES = 4;
// 单帧物理跳变门控（防强反光单帧误检瞬间拉偏电控）
const int BOX_JUMP_X_PX = 160;
const int BOX_JUMP_D_MM = 600;

int box_detected_frames = 0;
int box_lost_frames = 0;
int box_jump_confirm = 0;
int16_t last_valid_x = 0, last_valid_y = 0, last_valid_d = 0;
bool box_is_stable = false;

// 退出标签防抖与“大致居中”判据：
//   - 全家族 TAG36H11 严格汉明解码误检率 <1e-4，MIN_EXIT_DETECTED_FRAMES=1 实现即见即发，
//     让电控第一时间开始对准，大幅提升退出灵敏度；
//   - 连续 2 帧对准触发 0xFC，且容忍单帧运动模糊不立即清零对准计数。
const int MIN_EXIT_DETECTED_FRAMES = 1;
const int MIN_EXIT_ALIGNED_FRAMES = 2;

int exit_detected_frames = 0;
int exit_lost_frames = 0;
int exit_aligned_frames = 0;
int16_t last_exit_x = 0, last_exit_y = 0, last_exit_d = 0;
bool exit_is_stable = false;
#endif

#if ENABLE_DEBOUNCE
void resetBoxTracking() {
  box_detected_frames = 0;
  box_lost_frames = 0;
  box_jump_confirm = 0;
  box_is_stable = false;
  last_valid_x = last_valid_y = last_valid_d = 0;
  has_box_roi = false;
}

void resetExitTracking() {
  exit_detected_frames = 0;
  exit_lost_frames = 0;
  exit_aligned_frames = 0;
  exit_is_stable = false;
  last_exit_x = last_exit_y = last_exit_d = 0;
  has_exit_roi = false;
}
#endif

// int16 上限保护（同时拦截 NaN/Inf）
int16_t clamp_i16(double v) {
  if (!std::isfinite(v)) return 0;
  if (v > 32767.0) return 32767;
  if (v < -32768.0) return -32768;
  return static_cast<int16_t>(std::lround(v));
}

// ===== 串口通信模块（保持原有协议与逻辑完全不变）===========================
#if MOCK_UART
int uart_read_mock() { return 0; }
void uart_write_mock(uint8_t* buf, int len) {
  char hex_str[128] = {0};
  for (int i = 0; i < len; i++) sprintf(hex_str + i * 3, "%02X ", buf[i]);
  log::info("[MOCK TX] %s", hex_str);
}
#else
peripheral::uart::UART uart;
#endif

static bool init_uart_pins() {
#if MOCK_UART
  return true;
#else
  err::Err e = peripheral::pinmap::set_pin_function("A19", "UART1_TX");
  if (e != err::Err::ERR_NONE) return false;
  e = peripheral::pinmap::set_pin_function("A18", "UART1_RX");
  if (e != err::Err::ERR_NONE) return false;

  uart.set_port("/dev/ttyS1");
  uart.set_baudrate(115200);  // 8N1 是默认值，不用显式设
  if (uart.open() != err::Err::ERR_NONE) {
    log::error("open ttyS1 failed\r\n");
    return false;
  }
  return true;
#endif
}

void send_single_byte(uint8_t cmd) {
#if MOCK_UART
  uart_write_mock(&cmd, 1);
#else
  uart.write(&cmd, 1);
  log::info("[UART TX] Sent: 0x%02X", cmd);
#endif
}

void send_data_packet(int16_t x, int16_t y, int16_t d) {
  uint8_t buf[6];
  memcpy(&buf[0], &x, 2);
  memcpy(&buf[2], &y, 2);
  memcpy(&buf[4], &d, 2);
#if MOCK_UART
  uart_write_mock(buf, 6);
#else
  uart.write(buf, 6);
#endif
}

int read_uart(uint8_t* cmd) {
#if MOCK_UART
  return 0;  // 假串口无输入
#else
  return uart.read(cmd, 1);
#endif
}
// ===========================================================================

double last_height_residual_mm = 0.0;

bool process_l_marker(cv::Mat& frame, cv::Mat& frame_hd, int16_t& out_x,
                      int16_t& out_y, int16_t& out_d) {
  std::vector<MarkerResult> results;
  // 优先走上一帧扩展 ROI 快路径（大幅压低追踪延迟），未命中立即回退全图
  if (has_box_roi) {
    results = l_marker_detector.detectInRoi(frame, last_box_roi);
  }
  if (results.empty()) {
    results = l_marker_detector.detectMultiple(frame);
  }
  if (results.empty()) {
    has_box_roi = false;
    return false;
  }

  for (const auto& res : results) {
    if (!res.detected_ || res.points_.size() != 4) continue;

    // 在 640x480 原图上沿四条外边做 1D 梯度直线拟合求交精修角点；若原图异常则安全回退像素中心映射
    std::vector<cv::Point2f> quad_full;
    if (!MarkerDetector::refineCornersOnHd(frame_hd, res.points_, frame.cols,
                                           frame.rows, quad_full)) {
      const float sx = static_cast<float>(CAM_W) / static_cast<float>(frame.cols);
      const float sy = static_cast<float>(CAM_H) / static_cast<float>(frame.rows);
      quad_full.resize(4);
      for (int i = 0; i < 4; ++i) {
        quad_full[i] = cv::Point2f((res.points_[i].x + 0.5f) * sx - 0.5f,
                                   (res.points_[i].y + 0.5f) * sy - 0.5f);
      }
    }

    // 边沿外扩补偿置于精修之后（若标定需要）
    if (kQuadEdgeGrowPx != 0.0f) {
      cv::Point2f c(0.f, 0.f);
      for (const auto& p : quad_full) c += p;
      c *= 0.25f;
      double side = 0.0;
      for (int i = 0; i < 4; ++i)
        side += cv::norm(quad_full[i] - quad_full[(i + 1) % 4]);
      side *= 0.25;
      if (side > 1.0) {
        const float s =
            static_cast<float>(1.0 + 2.0 * kQuadEdgeGrowPx / side);
        for (auto& p : quad_full) p = c + (p - c) * s;
      }
    }

    // 精确像素中心逆映射回 320x240 标定模型坐标
    const float inv_sx = static_cast<float>(CALIB_W) / static_cast<float>(CAM_W);
    const float inv_sy = static_cast<float>(CALIB_H) / static_cast<float>(CAM_H);
    std::vector<cv::Point2f> quad_model;
    quad_model.reserve(4);
    for (const auto& pt : quad_full) {
      quad_model.emplace_back((pt.x + 0.5f) * inv_sx - 0.5f,
                              (pt.y + 0.5f) * inv_sy - 0.5f);
    }

    if (!l_marker_pose.solve(quad_model, L_MARKER_3D_POINTS)) continue;

    double right_mm = 0.0, forward_mm = 0.0, height_residual_mm = 0.0;
    if (!l_marker_pose.getGroundOffset(right_mm, forward_mm,
                                       height_residual_mm)) {
      continue;
    }
    last_height_residual_mm = height_residual_mm;
    last_box_roi = expandRoi(res.bounding_box_, 2.6f, 108, 84,
                             frame.cols, frame.rows);
    has_box_roi = true;

#if MM_OR_PX
    out_x = clamp_i16(right_mm);
#else
    float sum_u = 0.0f;
    for (const auto& pt : quad_full) sum_u += pt.x;
    const float center_u = sum_u * 0.25f;
    // 协议里的 x 是 640 像素单位（对齐像素中心）
    const double cx_full =
        (camera_matrix.at<double>(0, 2) + 0.5) * CAM_W / CALIB_W - 0.5;
    out_x = clamp_i16(center_u - cx_full);
#endif
    out_y = 0;
    out_d = clamp_i16(forward_mm);
    return true;
  }
  has_box_roi = false;
  return false;
}

bool process_exit_tag(cv::Mat& frame_algo, cv::Mat& frame_hd, int16_t& out_x,
                      int16_t& out_y, int16_t& out_d) {
  ExitTagResult result;
  bool ok = false;
  if (has_exit_roi) {
    ok = exit_tag_recognizer.detectInRoi(frame_algo, frame_hd, last_exit_roi,
                                         result);
  }
  if (!ok) {
    ok = exit_tag_recognizer.detectWithHd(frame_algo, frame_hd, result);
  }
  if (!ok) {
    has_exit_roi = false;
    return false;
  }

  if (result.corners.size() == 4) {
    last_exit_roi = expandRoi(cv::boundingRect(result.corners), 2.5f, 100, 80,
                              frame_algo.cols, frame_algo.rows);
    has_exit_roi = true;
  }

  // 使用浮点偏差直接缩放到 640 像素单位，消除 2px 偶数量化步长
  const double scale_x = static_cast<double>(CAM_W) / static_cast<double>(ALGO_W);
  const double scale_y = static_cast<double>(CAM_H) / static_cast<double>(ALGO_H);
  out_x = clamp_i16(result.err_x_f * scale_x);
  out_y = clamp_i16(result.err_y_f * scale_y);
  out_d = clamp_i16(result.width_px_f * scale_x);
  return true;
}

static void downsample2xBox(const cv::Mat& src, cv::Mat& dst) {
  if (src.cols == ALGO_W * 2 && src.rows == ALGO_H * 2 && src.type() == CV_8UC1) {
    dst.create(ALGO_H, ALGO_W, CV_8UC1);
    for (int y = 0; y < ALGO_H; ++y) {
      const uint8_t* r0 = src.ptr<uint8_t>(y * 2);
      const uint8_t* r1 = src.ptr<uint8_t>(y * 2 + 1);
      uint8_t* out = dst.ptr<uint8_t>(y);
      for (int x = 0; x < ALGO_W; ++x) {
        const int sx = x * 2;
        out[x] = static_cast<uint8_t>((int(r0[sx]) + r0[sx + 1] + r1[sx] + r1[sx + 1] + 2) >> 2);
      }
    }
  } else {
    cv::resize(src, dst, cv::Size(ALGO_W, ALGO_H), 0, 0, cv::INTER_LINEAR);
  }
}

int _main(int argc, char* argv[]) {
  (void)argc;
  (void)argv;
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  if (!init_uart_pins()) return -1;
  peripheral::key::Key key(nullptr, true);
#if MOCK_UART
  log::warn(
      "!!! MOCK_UART=1: 串口是假的，所有 0xFE/0xFC/6 字节包只会打到日志 !!!");
#endif

  {
    // 分辨率开到 640x480 灰度，底层硬件直接产出单通道图
    camera::Camera cam(CAM_W, CAM_H, image::FMT_GRAYSCALE, nullptr, -1, 1);
    // P0-2: 保持自动曝光（兼容 MaixCDK-v410 int 接口），下调目标亮度防过曝削顶并等待 AE 收敛
    cam.exp_mode(0);
    cam.luma(38);
    {
      int prev_exp = -1;
      int stable_cnt = 0;
      for (int i = 0; i < 25; ++i) {
        cam.skip_frames(1);
        int cur_exp = cam.exposure();
        if (prev_exp > 0 &&
            std::abs(cur_exp - prev_exp) * 100 < prev_exp * 5) {
          if (++stable_cnt >= 3) break;
        } else {
          stable_cnt = 0;
        }
        prev_exp = cur_exp;
      }
    }
    log::info("[Cam] exp=%d us gain=%d luma=%d", cam.exposure(), cam.gain(),
              cam.luma());
    log::info(
        "[Config] algo=%dx%d marker=%.0fmm cam_h=%.3fm target_h=%.3fm "
        "fwd=%.3fm pitch=%.1f",
        ALGO_W, ALGO_H, MARKER_SIZE_M * 1000.0f, kCameraExtrinsics.cam_height_m,
        kCameraExtrinsics.target_height_m, kCameraExtrinsics.cam_forward_m,
        kCameraExtrinsics.pitch_deg);

    cv::Mat frame_algo(ALGO_H, ALGO_W, CV_8UC1);
    int frame_count = 0;
#if TIME_MEASURE
    uint64_t tm_total_us = 0, tm_proc_us = 0;
    uint64_t tm_hit_us = 0, tm_miss_us = 0;
    int tm_all_cnt = 0, tm_hit_cnt = 0, tm_miss_cnt = 0;
#endif

    while (!app::need_exit()) {
      int key_code = 0, key_state = 0;
      if (key.read(key_code, key_state) == err::Err::ERR_NONE) {
        if (key_code == maix::peripheral::key::KEY_OK &&
            key_state == maix::peripheral::key::KEY_PRESSED) {
          log::info("OK button pressed, exiting");
          break;
        }
      }

      uint8_t cmd = 0;
      int read_ret = read_uart(&cmd);

#if MOCK_UART
      if (frame_count == 30) {
        cmd = 0xFF;
        read_ret = 1;
      } else if (frame_count == 200) {
        cmd = 0xFD;
        read_ret = 1;
      }
#endif
      if (read_ret > 0) {
        if (cmd == 0xFF) {
          send_single_byte(0xFE);
          current_state = STATE_TRACK_BOX;
#if ENABLE_DEBOUNCE
          resetBoxTracking();
          resetExitTracking();
#endif
          log::info("Received 0xFF: start tracking box.");
        } else if (cmd == 0xFD) {
          // send_single_byte(0xFC);
          current_state = STATE_TRACK_EXIT;
#if ENABLE_DEBOUNCE
          resetExitTracking();
          resetBoxTracking();
#endif
          log::info("Received 0xFD: switch to exit tag.");
        }
      }

      if (current_state == STATE_IDLE) {
        // 非阻塞排空相机缓冲，避免切入追踪态读旧帧，同时将 0xFF 响应延迟降至 ~2ms
        image::Image* idle_img = cam.read(nullptr, 0, false);
        if (idle_img) {
          delete idle_img;
        } else {
          usleep(2000);
        }
        frame_count++;
        continue;
      }
#if TIME_MEASURE
      uint64_t us_start = maix::time::ticks_us();
#endif
      image::Image* img = cam.read();
      if (!img) {
        usleep(5000);
        frame_count++;
        continue;
      }
#if TIME_MEASURE
      uint64_t us_proc_start = maix::time::ticks_us();
#endif

      cv::Mat frame_hd;
      image::image2cv(*img, frame_hd, false, false);
      if (frame_hd.empty()) {
        delete img;
        frame_count++;
        continue;
      }

      int16_t send_x = 0, send_y = 0, send_d = 0;
      bool detected = false;

      downsample2xBox(frame_hd, frame_algo);

      if (current_state == STATE_TRACK_BOX) {
        detected =
            process_l_marker(frame_algo, frame_hd, send_x, send_y, send_d);
#if ENABLE_DEBOUNCE
        if (detected) {
          // 已稳定追踪时拦截单帧离谱跳变（需连续 2 帧确认才切换）
          bool big_jump =
              box_is_stable &&
              (std::abs(static_cast<int>(send_x) - static_cast<int>(last_valid_x)) >
                   BOX_JUMP_X_PX ||
               std::abs(static_cast<int>(send_d) - static_cast<int>(last_valid_d)) >
                   BOX_JUMP_D_MM);
          if (big_jump && box_jump_confirm == 0) {
            box_jump_confirm = 1;
            box_lost_frames++;
          } else {
            box_jump_confirm = 0;
            box_detected_frames++;
            box_lost_frames = 0;
            last_valid_x = send_x;
            last_valid_y = send_y;
            last_valid_d = send_d;
            if (box_detected_frames >= MIN_DETECTED_FRAMES) {
              box_is_stable = true;
            }
          }
        } else {
          box_jump_confirm = 0;
          box_detected_frames = 0;
          box_lost_frames++;
#if SPECIAL_STATUS
          send_data_packet(0, 0, -1);
#endif
          if (box_lost_frames > MAX_LOST_FRAMES) {
            box_is_stable = false;
            has_box_roi = false;
          }
        }
        detected = box_is_stable;
        send_x = last_valid_x;
        send_y = last_valid_y;
        send_d = last_valid_d;
#endif
      } else if (current_state == STATE_TRACK_EXIT) {
        const bool raw_detected =
            process_exit_tag(frame_algo, frame_hd, send_x, send_y, send_d);
#if ENABLE_DEBOUNCE
        if (raw_detected) {
          exit_detected_frames++;
          exit_lost_frames = 0;
          last_exit_x = send_x;
          last_exit_y = send_y;
          last_exit_d = send_d;
          if (exit_detected_frames >= MIN_EXIT_DETECTED_FRAMES) {
            exit_is_stable = true;
          }
          if (exit_is_stable &&
              std::abs(static_cast<int>(send_x)) <= EXIT_ALIGN_TOLERANCE_PX) {
            exit_aligned_frames++;
          } else {
            exit_aligned_frames = 0;
          }
        } else {
          exit_detected_frames = 0;
          exit_lost_frames++;
          // 单帧模糊丢帧时不立刻清零对准计数，连续 2 帧丢失再清零
          if (exit_lost_frames >= 2) {
            exit_aligned_frames = 0;
          }
          if (exit_lost_frames > MAX_LOST_FRAMES) {
            exit_is_stable = false;
            has_exit_roi = false;
          }
        }
        detected = exit_is_stable;
        send_x = last_exit_x;
        send_y = last_exit_y;
        send_d = last_exit_d;
#else
        detected = raw_detected;
#endif
      }

      if (detected) {
        if (frame_count % 5 == 0) {
          log::info("[State %d] X:%d Y:%d D:%d", current_state, send_x, send_y,
                    send_d);
        }
        if (current_state == STATE_TRACK_BOX && frame_count % 30 == 0) {
          log::info(
              "[Calib] height_residual=%.0f mm "
              "(pitch/灯高诊断；距离计算不依赖 pitch)",
              last_height_residual_mm);
        }
        send_data_packet(send_x, send_y, send_d);

#if ENABLE_DEBOUNCE
        if (current_state == STATE_TRACK_EXIT && exit_is_stable &&
            exit_aligned_frames >= MIN_EXIT_ALIGNED_FRAMES) {
#else
        if (current_state == STATE_TRACK_EXIT &&
            send_x >= -EXIT_ALIGN_TOLERANCE_PX &&
            send_x <= EXIT_ALIGN_TOLERANCE_PX) {
#endif
          send_single_byte(0xFC);
          current_state = STATE_IDLE;
#if ENABLE_DEBOUNCE
          resetExitTracking();
#endif
          log::info("Exit Tag aligned. Send 0xFC, entering IDLE");
        }
      }
#if TIME_MEASURE
      {
        uint64_t us_end = maix::time::ticks_us();
        uint64_t dt_total = us_end - us_start;
        uint64_t dt_proc = us_end - us_proc_start;
        tm_total_us += dt_total;
        tm_proc_us += dt_proc;
        tm_all_cnt++;
        if (detected) {
          tm_hit_us += dt_total;
          tm_hit_cnt++;
        } else {
          tm_miss_us += dt_total;
          tm_miss_cnt++;
        }
        if (tm_all_cnt >= 30) {
          log::info(
              "time(30f): all_avg=%llu us proc_avg=%llu us hit(%d)=%llu us miss(%d)=%llu us",
              static_cast<unsigned long long>(tm_total_us / tm_all_cnt),
              static_cast<unsigned long long>(tm_proc_us / tm_all_cnt),
              tm_hit_cnt,
              static_cast<unsigned long long>(tm_hit_cnt ? tm_hit_us / tm_hit_cnt : 0),
              tm_miss_cnt,
              static_cast<unsigned long long>(tm_miss_cnt ? tm_miss_us / tm_miss_cnt : 0));
          tm_total_us = tm_proc_us = tm_hit_us = tm_miss_us = 0;
          tm_all_cnt = tm_hit_cnt = tm_miss_cnt = 0;
        }
      }
#endif
      delete img;
      frame_count++;
    }
  }
  usleep(2000000);
  return 0;
}

int main(int argc, char* argv[]) {
  sys::register_default_signal_handle();
  CATCH_EXCEPTION_RUN_RETURN(_main, -1, argc, argv);
}
