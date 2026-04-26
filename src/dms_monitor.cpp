#include "dms_monitor.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

namespace {

cv::Rect clipRect(const cv::Rect& r, int w, int h) {
  return r & cv::Rect(0, 0, w, h);
}

float clamp01(float x) {
  return std::max(0.f, std::min(1.f, x));
}

float pupilVisibilityScore(const cv::Mat& eye_gray) {
  if (eye_gray.empty() || eye_gray.cols < 8 || eye_gray.rows < 6) {
    return 0.f;
  }
  cv::Mat blurred;
  cv::GaussianBlur(eye_gray, blurred, cv::Size(5, 5), 0.0);

  cv::Scalar mean, stddev;
  cv::meanStdDev(blurred, mean, stddev);
  const float m = static_cast<float>(mean[0]);
  const float s = static_cast<float>(stddev[0]);

  float thr = m - 0.6f * s;
  thr = std::max(20.f, std::min(80.f, thr));

  cv::Mat mask;
  cv::threshold(blurred, mask, thr, 255, cv::THRESH_BINARY_INV);

  const int x0 = static_cast<int>(0.15f * mask.cols);
  const int y0 = static_cast<int>(0.20f * mask.rows);
  const int w = static_cast<int>(0.70f * mask.cols);
  const int h = static_cast<int>(0.60f * mask.rows);
  const cv::Rect center = clipRect(cv::Rect(x0, y0, w, h), mask.cols, mask.rows);
  if (center.area() <= 0) {
    return 0.f;
  }
  const cv::Mat mid = mask(center);
  const float dark_ratio = static_cast<float>(cv::countNonZero(mid)) / static_cast<float>(mid.total());
  return clamp01((dark_ratio - 0.05f) / 0.18f);
}

}

DMSMonitor::DMSMonitor(const std::string& prototxt_path, const std::string& caffemodel_path,
                       const std::string& haar_eyes_path) {
  try {
    face_net_ = cv::dnn::readNetFromCaffe(prototxt_path, caffemodel_path);
  } catch (const cv::Exception& e) {
    throw std::runtime_error(std::string("DMSMonitor: readNetFromCaffe failed: ") + e.what());
  }
  if (eyes_cascade_.load(haar_eyes_path) == false) {
    throw std::runtime_error("DMSMonitor: cannot load Haar cascade: " + haar_eyes_path);
  }
}

cv::Rect DMSMonitor::detectFace(const cv::Mat& frame_bgr, float& out_conf) {
  out_conf = 0.f;
  cv::Rect best;
  if (frame_bgr.empty()) {
    return best;
  }

  const cv::Mat blob =
      cv::dnn::blobFromImage(frame_bgr, 1.0, cv::Size(300, 300), cv::Scalar(104.0, 177.0, 123.0), false, false);
  face_net_.setInput(blob);
  cv::Mat detection;
  try {
    detection = face_net_.forward("detection_out");
  } catch (const cv::Exception&) {
    detection = face_net_.forward();
  }
  if (detection.empty()) {
    return best;
  }

  if (detection.dims != 4 || detection.size[3] != 7) {
    return best;
  }
  const int rows = detection.size[2];
  const int cols = detection.size[3];
  cv::Mat det(rows, cols, CV_32F, detection.ptr<float>());

  float best_area = 0.f;
  const float fw = static_cast<float>(frame_bgr.cols);
  const float fh = static_cast<float>(frame_bgr.rows);

  for (int i = 0; i < det.rows; ++i) {
    const float conf = det.at<float>(i, 2);
    if (conf < kFaceConfMin) {
      continue;
    }
    const int x1 = static_cast<int>(det.at<float>(i, 3) * fw);
    const int y1 = static_cast<int>(det.at<float>(i, 4) * fh);
    const int x2 = static_cast<int>(det.at<float>(i, 5) * fw);
    const int y2 = static_cast<int>(det.at<float>(i, 6) * fh);
    cv::Rect r(x1, y1, x2 - x1, y2 - y1);
    r = clipRect(r, frame_bgr.cols, frame_bgr.rows);
    if (r.area() <= 0) {
      continue;
    }
    const float area = static_cast<float>(r.area());
    if (area > best_area) {
      best_area = area;
      best = r;
      out_conf = conf;
    }
  }
  return best;
}

float DMSMonitor::estimateEyeOpenness(const cv::Mat& frame_bgr, const cv::Rect& face) {
  if (face.area() <= 0) {
    return 0.f;
  }
  const int half_h = std::max(1, face.height / 2);
  cv::Rect upper(face.x, face.y, face.width, half_h);
  upper = clipRect(upper, frame_bgr.cols, frame_bgr.rows);
  if (upper.area() <= 0) {
    return 0.f;
  }

  cv::Mat roi = frame_bgr(upper);
  cv::Mat gray;
  cv::cvtColor(roi, gray, cv::COLOR_BGR2GRAY);
  cv::equalizeHist(gray, gray);

  std::vector<cv::Rect> eyes;
  const int mw = std::max(12, upper.width / 15);
  eyes_cascade_.detectMultiScale(gray, eyes, 1.1, 3, 0 | cv::CASCADE_SCALE_IMAGE, cv::Size(mw, mw));

  if (eyes.empty()) {
    return 0.0f;
  }

  // Heuristic (Haar-only): Haar may still "detect eyes" when closed.
  // Use "pupil visibility" (dark region) as the primary cue, plus a small edge cue.
  const int take_n = std::min<int>(2, static_cast<int>(eyes.size()));
  std::nth_element(eyes.begin(), eyes.begin() + take_n - 1, eyes.end(),
                   [](const cv::Rect& a, const cv::Rect& b) { return a.area() > b.area(); });

  float sum = 0.f;
  for (int i = 0; i < take_n; ++i) {
    const cv::Rect& e = eyes[i];
    const cv::Rect er = (e & cv::Rect(0, 0, gray.cols, gray.rows));
    if (er.area() <= 0) {
      continue;
    }
    cv::Mat eye = gray(er);
    const float pupil = pupilVisibilityScore(eye);
    cv::Mat lap;
    cv::Laplacian(eye, lap, CV_16S, 3);
    cv::Mat abs_lap;
    cv::convertScaleAbs(lap, abs_lap);
    const cv::Scalar mean_abs = cv::mean(abs_lap);
    const float edge_strength = static_cast<float>(mean_abs[0]);  // ~0..255

    // Map edge strength to openness in 0..1.
    // Typical webcam ranges are noisy; keep it gentle.
    const float edge = clamp01((edge_strength - 8.f) / 18.f);
    const float open = clamp01(0.75f * pupil + 0.25f * edge);
    sum += open;
  }
  const float out = sum / static_cast<float>(take_n);
  return std::isfinite(out) ? out : 0.f;
}

float DMSMonitor::estimateHeadTurn(const cv::Rect& face, int frame_width) const {
  if (frame_width <= 0 || face.area() <= 0) {
    return 0.f;
  }
  const float cx = face.x + 0.5f * face.width;
  const float nx = (cx - 0.5f * frame_width) / (0.5f * frame_width);
  return nx * 40.f;
}

DriverState DMSMonitor::analyze(const cv::Mat& frame_bgr) {
  DriverState s;

  float conf = 0.f;
  s.face_rect = detectFace(frame_bgr, conf);
  s.face_detected = s.face_rect.area() > 0;

  // Head turn (distraction) per assignment: face center offset -> degrees.
  if (s.face_detected) {
    last_face_seen_ = std::chrono::steady_clock::now();
    has_last_face_seen_ = true;
    s.head_turn_deg = estimateHeadTurn(s.face_rect, frame_bgr.cols);
    s.looking_forward = std::fabs(s.head_turn_deg) < 15.f;
    s.alert_distracted = std::fabs(s.head_turn_deg) > 20.f;
    last_looking_forward_ = s.looking_forward;
  } else {
    s.head_turn_deg = 0.f;
    s.looking_forward = false;
    s.alert_distracted = false;
  }

  // Eyes / drowsiness per assignment:
  // store last 15 eye-closed samples and alert if 10 of 15 are closed.
  const auto now = std::chrono::steady_clock::now();

  if (!s.face_detected) {
    s.eyes_open = false;
    s.eye_openness = 0.f;
    // If face disappears briefly (e.g. hand over eyes), count it as "eyes closed".
    bool treat_as_closed = false;
    if (has_last_face_seen_) {
      const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_face_seen_).count();
      treat_as_closed = last_looking_forward_ && (ms >= 0 && ms <= kFaceGraceMs);
    }
    eyes_closed_history_.push_back(treat_as_closed);
    while (eyes_closed_history_.size() > static_cast<size_t>(kHistoryLen)) {
      eyes_closed_history_.pop_front();
    }
    const int closed_cnt = static_cast<int>(std::count(eyes_closed_history_.begin(), eyes_closed_history_.end(), true));
    s.alert_drowsy = eyes_closed_history_.size() >= static_cast<size_t>(kHistoryLen) && closed_cnt >= kDrowsyThreshold;
    return s;
  }

  s.eye_openness = estimateEyeOpenness(frame_bgr, s.face_rect);
  s.eyes_open = s.eye_openness > 0.55f;

  const bool eyes_closed_now = s.looking_forward && (s.eye_openness < 0.35f);
  eyes_closed_history_.push_back(eyes_closed_now);
  while (eyes_closed_history_.size() > static_cast<size_t>(kHistoryLen)) {
    eyes_closed_history_.pop_front();
  }
  const int closed_cnt = static_cast<int>(std::count(eyes_closed_history_.begin(), eyes_closed_history_.end(), true));
  s.alert_drowsy =
      eyes_closed_history_.size() >= static_cast<size_t>(kHistoryLen) && closed_cnt >= kDrowsyThreshold;

  return s;
}
