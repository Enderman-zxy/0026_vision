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

#include <cstdlib>
#include <cmath>

#include "ExitTagRecognizer.h"
#include "MarkerDetector.h"
#include "PoseEstimator.h"
// #include "VideoProcessor.h"
#include "maix_basic.hpp"
#include "maix_camera.hpp"
#include "maix_err.hpp"
// #include "maix_display.hpp"
#include <cstdio>

#include "maix_image.hpp"
#include "maix_image_cv.hpp"
#include "maix_key.hpp"
#include "maix_log.hpp"
#include "maix_pinmap.hpp"
#include "maix_time.hpp"
#include "maix_uart.hpp"
#include "opencv2/freetype.hpp"
#include "opencv2/opencv.hpp"

// #include "opencv2/"

// using namespace std;
using namespace maix;

const int CAM_W = 640;
const int CAM_H = 480;
// 检测统一缩到 320x240。全分辨率 640x480 在 MaixCAM 上单帧经常
// 100ms 以上，跟不上控制周期；320 下仍保留 8mm 灯臂约 2px，配合
// 不做形态学侵蚀和多档阈值可以识别。检测分辨率与相机内参标定一致，
// 位姿/距离不需要再做缩放补偿。
const int ALGO_W = 320;
const int ALGO_H = 240;
const int CALIB_W = 320;
const int CALIB_H = 240;

// MARK 灯外廓 80x80mm（规则手册图 5-8）。
// 注意：实测这个常数直接决定距离读数的比例，必须台架标定 ——
// 把灯放在已知距离 D 处，读 forward_mm，则
//     MARKER_SIZE_M_有效 = 0.08 * D / forward_mm
// （阈值/曝光会让亮区胖或瘦 0.5~1px，80mm 的目标在 50px 上就是 2~4%）。
const float MARKER_SIZE_M = 0.08f;
const float HALF_SIZE = MARKER_SIZE_M / 2.0f;

const std::vector<cv::Point3f> L_MARKER_3D_POINTS = {
    {-HALF_SIZE, -HALF_SIZE, 0},
    {HALF_SIZE, -HALF_SIZE, 0},
    {HALF_SIZE, HALF_SIZE, 0},
    {-HALF_SIZE, HALF_SIZE, 0}};

// 边沿补偿（像素，每个边往外扩多少）。
// 二值化会把发光区域的边啃掉一点，"目标看起来比实际小 -> 距离读大"。
// 默认 0（不动几何）。台架标定方法：正对 0.3m / 0.6m 各读一次
// forward_mm，
//   - 两处都偏大且远处偏得更多  -> 把这里调成正的（0.3~1.0 之间试）
//   - 两处都偏小（灯过曝外扩）  -> 调成负的
//   - 只是整体等比偏大          -> 改 MARKER_SIZE_M 更合适
const float kQuadEdgeGrowPx = 0.0f;

// ===== 相机安装外参 ========================================================
// [H8] 车上没有云台：相机和车体刚性固连，所以这组量是常量，装好车量一次填进来。
// 距离 forward_mm 用"已知灯高/相机高度差 + PnP 三维斜距"求水平分量，
// 不再依赖 pitch_deg；pitch_deg 只用于 height_residual 诊断。
// cam_height_m / target_height_m 会直接影响距离，必须实测/核对；cam_forward_m
// 是相机相对车体旋转中心的前移量，没量就填 0 时得到的是相机到目标的距离。
//
// 怎么量：
//   pitch_deg     水平仪量镜头光轴相对水平的俯角（只做诊断）。
//   cam_height_m  卷尺量镜头中心到地面。
//   cam_forward_m
//   卷尺量镜头中心到车体旋转中心（麦克纳姆轮几何中心）的前向距离，镜头在旋转中心前方为正。

CameraExtrinsics kCameraExtrinsics = {
    -10.0,  // pitch_deg      光轴下俯角（度），正 = 向下看
    0.08,   // cam_height_m   相机光心离地高度（米）—— 必须实测
    0.135,  // target_height_m MARK 灯中心离地高度（米，规则手册推算，不用改）
    0.0,    // cam_forward_m  相机相对车体旋转中心的前移量（米）
};

// 相机参数（标定在 320x240；检测分辨率变化时把角点缩放到这个模型下）
cv::Mat camera_matrix = (cv::Mat_<double>(3, 3) << 249.7885517, 0., 162.208795,
                         0., 249.9703717, 115.9213142, 0., 0., 1.);
cv::Mat dist_coeffs = (cv::Mat_<double>(1, 5) << -0.00517909478, -0.00654534888,
                       0.00124095615, -0.0000318773159, 0.0925784765);

MarkerDetector l_marker_detector;
PoseEstimator l_marker_pose(camera_matrix, dist_coeffs, kCameraExtrinsics);
// 退出标志同样在 ALGO_W x ALGO_H 上检测；零点用同一套 320x240 内参的
// 主点。[M3] 统一用主点当零点。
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

#if ENABLE_DEBOUNCE
const int MIN_DETECTED_FRAMES = 3;
const int MAX_LOST_FRAMES = 5;

int box_detected_frames = 0;
int box_lost_frames = 0;
int16_t last_valid_x = 0, last_valid_y = 0, last_valid_d = 0;
bool box_is_stable = false;

// 退出标签的防抖。识别器本身已经要求严格码字匹配，但标签在运动、
// 反光、局部遮挡下仍可能偶发单帧误检/漏检。这里要求连续两帧稳定命中
// 才向外输出；短暂丢失时沿用上一帧（最多 MAX_LOST_FRAMES 帧），
// 避免电控看到 x 突然归零。
const int MIN_EXIT_DETECTED_FRAMES = 2;
const int MIN_EXIT_ALIGNED_FRAMES = 3;
const int EXIT_ALIGN_TOLERANCE_PX = 20;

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
  box_is_stable = false;
  last_valid_x = last_valid_y = last_valid_d = 0;
}

void resetExitTracking() {
  exit_detected_frames = 0;
  exit_lost_frames = 0;
  exit_aligned_frames = 0;
  exit_is_stable = false;
  last_exit_x = last_exit_y = last_exit_d = 0;
}
#endif

// int16 上限保护：位姿偶尔解出离谱值时不要把负数当距离发出去
int16_t clamp_i16(double v) {
  if (v > 32767.0) return 32767;
  if (v < -32768.0) return -32768;
  return static_cast<int16_t>(std::lround(v));
}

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

// 检测 MARK 灯并换算成"车体地面系"下的偏移量（x为像素，d为毫米）。
//   out_x : 目标在车体右侧多少（右为正）  ← 旧版是像素偏差
//   out_y : 固定 0（没有云台，垂直方向不可控，不作为控制量）
//   out_d : 目标到车体的水平距离（毫米）  ← 旧版是相机系斜距 |tvec|
// 成功时顺带把竖直残差写进 last_height_residual_mm（诊断用）。
double last_height_residual_mm = 0.0;

bool process_l_marker(cv::Mat& frame, cv::Mat& frame_hd, int16_t& out_x,
                      int16_t& out_y, int16_t& out_d) {
  auto results = l_marker_detector.detectMultiple(frame);

  // if (results.empty() || !results[0].detected_ ||
  //     results[0].points_.size() != 4) {
  //   return false;
  // }

  if (results.empty()) return false;

  std::vector<size_t> order;
  order.reserve(results.size());

  for (size_t i = 0; i < results.size(); i++) {
    if (results[i].detected_ && results[i].points_.size() == 4) {
      order.push_back(i);
    }
  }
  if (order.empty()) return false;
  std::sort(order.begin(), order.end(), [&results](size_t a, size_t b) {
    return results[a].bounding_box_.area() > results[b].bounding_box_.area();
  });

  for (size_t idx : order) {
    auto& pts = results[idx].points_;

    std::vector<cv::Point2f> quad = pts;

    if (kQuadEdgeGrowPx != 0.0f) {
      cv::Point2f c(0, 0);
      for (const auto& p : quad) c += p;
      c *= 0.25f;
      double side = 0.0;
      for (int i = 0; i < 4; ++i) side += cv::norm(quad[i] - quad[(i + 1) % 4]);
      side *= 0.25;
      if (side > 1.0) {
        const float s = static_cast<float>(1.0 + 2.0 * kQuadEdgeGrowPx / side);
        for (auto& p : quad) p = c + (p - c) * s;
      }
    }

    // 追踪在 320x240 上做（快），但角点回到 640 原图上做一次 subpix 精修
    // （很便宜）：否则 320 下每个 L 角点会系统性偏内 1~2 个像素，PnP
    // 读出的距离在 0.5~1m 会偏大 3~5%。精修窗口只用 3x3，防止被
    // 旁边的数据块/暗边吸走；位移超过 4px 就退回粗角点。
    const float full_scale = static_cast<float>(CAM_W) / ALGO_W;
    std::vector<cv::Point2f> quad_full;
    quad_full.reserve(4);
    for (const auto& pt : quad) {
      quad_full.push_back(cv::Point2f(pt.x * full_scale, pt.y * full_scale));
    }
    // cornerSubPix 会检查搜索窗口必须完整落在图像内；标靶靠近画面边缘
    // 时（角点 < 1.5px 或越界）会直接抛 OpenCV 异常，整个进程退出。
    // 先检查留边，边缘帧跳过精修、继续用粗角点，绝不能让它抛异常。
    const int kSubpixMargin = 3;
    bool corners_inside = true;
    if (!frame_hd.empty() && frame_hd.channels() == 1) {
      for (const auto& p : quad_full) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y) ||
            p.x < kSubpixMargin || p.y < kSubpixMargin ||
            p.x > frame_hd.cols - 1 - kSubpixMargin ||
            p.y > frame_hd.rows - 1 - kSubpixMargin) {
          corners_inside = false;
          break;
        }
      }
    }
    if (corners_inside) {
      std::vector<cv::Point2f> refined = quad_full;
      cv::cornerSubPix(
          frame_hd, refined, cv::Size(3, 3), cv::Size(-1, -1),
          cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER,
                           30, 0.01));
      bool refined_ok = true;
      for (size_t k = 0; k < refined.size(); ++k) {
        if (!std::isfinite(refined[k].x) || !std::isfinite(refined[k].y) ||
            cv::norm(refined[k] - quad_full[k]) > 4.0) {
          refined_ok = false;
          break;
        }
      }
      if (refined_ok) quad_full = refined;
    }

    // 位姿解算用 320x240 标定模型；把全分辨率角点缩回模型坐标，
    // 内参/畸变不需要重新标定。
    const float to_model = static_cast<float>(CALIB_W) / CAM_W;
    std::vector<cv::Point2f> quad_model;
    quad_model.reserve(4);
    for (const auto& pt : quad_full) {
      quad_model.push_back(cv::Point2f(pt.x * to_model, pt.y * to_model));
    }
    if (!l_marker_pose.solve(quad_model, L_MARKER_3D_POINTS)) continue;

    double right_mm = 0.0, forward_mm = 0.0, height_residual_mm = 0.0;

    if (!l_marker_pose.getGroundOffset(right_mm, forward_mm,
                                       height_residual_mm)) {
      continue;
    }
    last_height_residual_mm = height_residual_mm;
#if MM_OR_PX
    const int16_t x_mm = clamp_i16(right_mm);
    out_x = x_mm;
#else
    float sum_u = 0;
    for (const auto& pt : quad_full) {
      sum_u += pt.x;
    }
    const float center_u = sum_u * 0.25f;
    // 协议里的 x 是 640 像素单位。
    const double cx_full =
        camera_matrix.at<double>(0, 2) * CAM_W / CALIB_W;
    const int16_t x_px = clamp_i16(center_u - cx_full);
    out_x = x_px;
#endif
    const int16_t y = 0;
    const int16_t d = clamp_i16(forward_mm);
    out_y = y;
    out_d = d;
    return true;
  }
  return false;
}

bool process_exit_tag(cv::Mat& frame_hd, int16_t& out_x, int16_t& out_y,
                      int16_t& out_d) {
  ExitTagResult result;
  if (!exit_tag_recognizer.detect(frame_hd, frame_hd.cols, frame_hd.rows,
                                  result)) {
    return false;
  }

  // for (int i = 0; i < 4; i++) {
  //   cv::line(frame_hd, result.corners[i], result.corners[(i + 1) % 4],
  //            cv::Scalar(0, 255, 0), 2);
  // }
  // cv::circle(frame_hd, result.center, 4, cv::Scalar(0, 0, 255), -1);
  // cv::line(frame, cv::Point(IMG_WIDTH / 2, 0),
  //          cv::Point(IMG_WIDTH / 2, IMG_HEIGHT), cv::Scalar(200, 200, 200),
  //          1);

  // 打印调试 (W 是像素宽度，越宽说明靠得越近)
  // log::info("[Exit-Tag] X:%d Y:%d W:%d", result.err_x, result.err_y,
  //           result.width_px);

  // 注意：这个字段在 TRACK_EXIT 状态下是"标签像素宽度"（越大越近），
  // 和 TRACK_BOX 状态下的毫米不是同一个量纲，电控必须按状态解释。
  // 检测在 320x240 上做，协议沿用原来的 640 像素单位，所以乘回来。
  const double out_scale = static_cast<double>(CAM_W) / ALGO_W;
  out_x = clamp_i16(result.err_x * out_scale);
  out_y = clamp_i16(result.err_y * out_scale);
  out_d = clamp_i16(result.width_px * out_scale);
  return true;
}

int _main(int argc, char* argv[]) {
  // #if !DEBUG_VERBOSE
  //   maix::log::set_log_level(log::LogLevel::LEVEL_WARN, true);
  // #endif
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  if (!init_uart_pins()) return -1;
  peripheral::key::Key key(nullptr, true);
  // send_single_byte(0xFE);
#if MOCK_UART
  log::warn(
      "!!! MOCK_UART=1: 串口是假的，所有 0xFE/0xFC/6 字节包只会打到日志 !!!");
#endif

  // log::info("Vision System Started. Waiting for commands ...");
  // log::info("[Config] algo=%dx%d cam=%dx%d fx=%.2f fy=%.2f cx=%.2f cy=%.2f",
  //           ALGO_W, ALGO_H, CAM_W, CAM_H, camera_matrix.at<double>(0, 0),
  //           camera_matrix.at<double>(1, 1), camera_matrix.at<double>(0, 2),
  //           camera_matrix.at<double>(1, 2));
  // log::info(
  //     "[Config] extrinsics pitch=%.1fdeg cam_h=%.3fm target_h=%.3fm
  //     fwd=%.3fm", kCameraExtrinsics.pitch_deg,
  //     kCameraExtrinsics.cam_height_m, kCameraExtrinsics.target_height_m,
  //     kCameraExtrinsics.cam_forward_m);
  {
    // 分辨率必须开到 640x480
    camera::Camera cam(CAM_W, CAM_H, image::FMT_GRAYSCALE, nullptr, -1, 1);
    // 强制自动曝光。手动曝光一旦被上一次调试/上电状态保留，白天强光下
    // 整幅画面过曝，兑换灯和退出码会一起消失；这里显式切回 AE。
    cam.exp_mode(0);
    log::info("[Cam] exp=%d us gain=%d luma=%d", cam.exposure(),
              cam.gain(), cam.luma());
    log::info(
        "[Config] algo=%dx%d marker=%.0fmm cam_h=%.3fm target_h=%.3fm "
        "fwd=%.3fm pitch=%.1f",
        ALGO_W, ALGO_H, MARKER_SIZE_M * 1000.0f, kCameraExtrinsics.cam_height_m,
        kCameraExtrinsics.target_height_m, kCameraExtrinsics.cam_forward_m,
        kCameraExtrinsics.pitch_deg);

    int frame_count = 0;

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
      // 假串口模式下，我们用帧数模拟电控发指令
      if (frame_count == 30) {
        cmd = 0xFF;
        read_ret = 1;
      }  // 第30帧模拟发 0xFF
      else if (frame_count == 200) {
        cmd = 0xFD;
        read_ret = 1;
      }  // 第200帧模拟发 0xFD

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
        // [M10] 空闲时也把帧取走丢掉：否则切到 TRACK 状态后 cam.read() 先返回
        // 队列里积压的旧帧（buff_num 默认 3），白白多 100ms 延迟。
        image::Image* idle_img = cam.read();
        if (idle_img) {
          delete idle_img;
        } else {
          usleep(5000);
        }
        // usleep(10000);
        frame_count++;
        continue;
      }
#if TIME_MEASURE
      uint64_t us_start = maix::time::ticks_us();
#endif
      image::Image* img = cam.read();
      if (!img) {
        usleep(10000);
        frame_count++;
        continue;
      }

      cv::Mat frame_hd;
      // 相机以 FMT_GRAYSCALE 输出；copy=false 直接包装内存，避免拷贝。
      image::image2cv(*img, frame_hd, false, false);

      int16_t send_x = 0, send_y = 0, send_d = 0;

      bool detected = false;

      cv::Mat frame_algo;
      cv::resize(frame_hd, frame_algo, cv::Size(ALGO_W, ALGO_H));

      if (current_state == STATE_TRACK_BOX) {
        detected =
            process_l_marker(frame_algo, frame_hd, send_x, send_y, send_d);
#if ENABLE_DEBOUNCE
        if (detected) {
          box_detected_frames++;
          box_lost_frames = 0;

          last_valid_x = send_x;
          last_valid_y = send_y;
          last_valid_d = send_d;

          if (box_detected_frames >= MIN_DETECTED_FRAMES) {
            box_is_stable = true;
          }
        } else {
          box_detected_frames = 0;
          box_lost_frames++;
#if SPECIAL_STATUS
          send_data_packet(0, 0, -1);
#endif
          if (box_lost_frames > MAX_LOST_FRAMES) {
            box_is_stable = false;
          }
        }
        detected = box_is_stable;
        send_x = last_valid_x;
        send_y = last_valid_y;
        send_d = last_valid_d;
#endif
      } else if (current_state == STATE_TRACK_EXIT) {
        const bool raw_detected =
            process_exit_tag(frame_algo, send_x, send_y, send_d);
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
          exit_aligned_frames = 0;
          if (exit_lost_frames > MAX_LOST_FRAMES) {
            exit_is_stable = false;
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
        if (frame_count % 3 == 0) {
          log::info("[State %d] X:%d Y:%d D:%d", current_state, send_x, send_y,
                    send_d);
        }
        // 外参自检：这个残差正常应接近 0；明显非 0 说明
        // kCameraExtrinsics.pitch_deg / cam_height_m 标错了（每 30 帧打一次）
        if (current_state == STATE_TRACK_BOX && frame_count % 30 == 0) {
          log::info(
              "[Calib] height_residual=%.0f mm "
              "(pitch/灯高诊断；距离计算不依赖 pitch)",
              last_height_residual_mm);
        }
        send_data_packet(send_x, send_y, send_d);
#if TIME_MEASURE
        uint64_t us_end = maix::time::ticks_us();
        if (current_state == STATE_TRACK_BOX) {
          log::info("time: %d", us_end - us_start);
        }
#endif
#if ENABLE_DEBOUNCE
        if (current_state == STATE_TRACK_EXIT && exit_is_stable &&
            exit_aligned_frames >= MIN_EXIT_ALIGNED_FRAMES) {
#else
        if (current_state == STATE_TRACK_EXIT && send_x >= -20 &&
            send_x <= 20) {
#endif
          send_single_byte(0xFC);
          current_state = STATE_IDLE;
#if ENABLE_DEBOUNCE
          resetExitTracking();
#endif
          log::info("Exit Tag found. Send 0xFC, entering IDLE");
        }
      }
      delete img;
      frame_count++;
      // [L3] 不再固定 sleep 30ms：cam.read() 本身就被相机帧率限制，
      // 固定 sleep 会把循环从 30fps 压到 ~20fps，兑换框 0.5m/s 时多走 10mm。
      // usleep(30000);
    }
  }
  usleep(2000000);
  return 0;
}

int main(int argc, char* argv[]) {
  // Catch signal and process
  sys::register_default_signal_handle();

  // Use CATCH_EXCEPTION_RUN_RETURN to catch exception,
  // if we don't catch exception, when program throw exception, the objects will
  // not be destructed. So we catch exception here to let resources be
  // released(call objects' destructor) before exit.
  CATCH_EXCEPTION_RUN_RETURN(_main, -1, argc, argv);
}