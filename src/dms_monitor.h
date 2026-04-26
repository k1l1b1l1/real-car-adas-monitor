/**
 * @file dms_monitor.h
 * @brief Мониторинг водителя: лицо (DNN), глаза (Haar), усталость/отвлечение.
 */
#pragma once

#include <deque>
#include <chrono>
#include <string>

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/objdetect.hpp>

/** @brief Состояние водителя и алерты после analyze(). */
struct DriverState {
  bool face_detected{};
  bool eyes_open{};
  bool looking_forward{};
  float eye_openness{};
  float head_turn_deg{};
  bool alert_drowsy{};
  bool alert_distracted{};
  cv::Rect face_rect{};
};

/** @brief DMS: детекция лица, открытость глаз, поворот головы, история 15 кадров. */
class DMSMonitor {
 public:
  /** @brief Загрузка Caffe SSD и каскада глаз; при ошибке — std::runtime_error. */
  DMSMonitor(const std::string& prototxt_path, const std::string& caffemodel_path,
             const std::string& haar_eyes_path);

  /** @brief Анализ одного BGR-кадра. */
  DriverState analyze(const cv::Mat& frame_bgr);

 private:
  static constexpr int kHistoryLen = 15;
  static constexpr int kDrowsyThreshold = 10;
  static constexpr float kFaceConfMin = 0.5f;
  static constexpr int kFaceGraceMs = 800;  // short occlusion (hand) counts toward drowsiness

  cv::dnn::Net face_net_;
  cv::CascadeClassifier eyes_cascade_;
  std::deque<bool> eyes_closed_history_;
  std::chrono::steady_clock::time_point last_face_seen_{};
  bool has_last_face_seen_{false};
  bool last_looking_forward_{false};

  cv::Rect detectFace(const cv::Mat& frame_bgr, float& out_conf);
  float estimateEyeOpenness(const cv::Mat& frame_bgr, const cv::Rect& face);
  float estimateHeadTurn(const cv::Rect& face, int frame_width) const;
};
