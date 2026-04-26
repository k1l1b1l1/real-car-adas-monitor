#include "dms_hud.h"

#include <sstream>

#include <opencv2/imgproc.hpp>

namespace {

void draw_corner_brackets(cv::Mat& img, const cv::Rect& r, const cv::Scalar& col, int L, int t) {
  const int x1 = r.x;
  const int y1 = r.y;
  const int x2 = r.x + r.width;
  const int y2 = r.y + r.height;
  cv::line(img, {x1, y1}, {x1 + L, y1}, col, t, cv::LINE_AA);
  cv::line(img, {x1, y1}, {x1, y1 + L}, col, t, cv::LINE_AA);
  cv::line(img, {x2, y1}, {x2 - L, y1}, col, t, cv::LINE_AA);
  cv::line(img, {x2, y1}, {x2, y1 + L}, col, t, cv::LINE_AA);
  cv::line(img, {x1, y2}, {x1 + L, y2}, col, t, cv::LINE_AA);
  cv::line(img, {x1, y2}, {x1, y2 - L}, col, t, cv::LINE_AA);
  cv::line(img, {x2, y2}, {x2 - L, y2}, col, t, cv::LINE_AA);
  cv::line(img, {x2, y2}, {x2, y2 - L}, col, t, cv::LINE_AA);
}

void draw_status_dot(cv::Mat& img, cv::Point c, bool ok, const char* label, cv::Point text_org) {
  const cv::Scalar col = ok ? cv::Scalar(0, 220, 80) : cv::Scalar(0, 80, 255);
  cv::circle(img, c, 8, col, -1, cv::LINE_AA);
  cv::putText(img, label, text_org, cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(230, 230, 240), 1,
              cv::LINE_AA);
}

}

DMSHUD::DMSHUD(int panel_width, int panel_height, int x0, int y0)
    : panel_w_(panel_width), panel_h_(panel_height), x0_(x0), y0_(y0) {}

void DMSHUD::draw(cv::Mat& dest, const DriverState& state, const cv::Mat& camera_bgr) {
  if (dest.empty() || camera_bgr.empty()) {
    return;
  }
  if (x0_ < 0 || y0_ < 0 || x0_ + panel_w_ > dest.cols || y0_ + panel_h_ > dest.rows) {
    return;
  }

  cv::Mat cam_resized;
  cv::resize(camera_bgr, cam_resized, cv::Size(panel_w_, panel_h_));
  cv::Mat panel = dest(cv::Rect(x0_, y0_, panel_w_, panel_h_));
  cam_resized.copyTo(panel);

  cv::Rect face_on_panel;
  if (state.face_detected && camera_bgr.cols > 0 && camera_bgr.rows > 0) {
    const double sx = static_cast<double>(panel_w_) / static_cast<double>(camera_bgr.cols);
    const double sy = static_cast<double>(panel_h_) / static_cast<double>(camera_bgr.rows);
    face_on_panel =
        cv::Rect(static_cast<int>(std::lround(state.face_rect.x * sx)),
                 static_cast<int>(std::lround(state.face_rect.y * sy)),
                 static_cast<int>(std::lround(state.face_rect.width * sx)),
                 static_cast<int>(std::lround(state.face_rect.height * sy)));
    face_on_panel &= cv::Rect(0, 0, panel_w_, panel_h_);
  }

  const cv::Scalar frame_col =
      state.alert_drowsy ? cv::Scalar(0, 140, 255) : cv::Scalar(0, 200, 80);
  if (state.face_detected && face_on_panel.area() > 0) {
    draw_corner_brackets(panel, face_on_panel, frame_col, 22, 2);
  }

  int y = 28;
  draw_status_dot(panel, {18, y - 6}, state.face_detected, "Face", {32, y});
  y += 26;
  draw_status_dot(panel, {18, y - 6}, state.eyes_open, "Eyes", {32, y});
  y += 26;
  draw_status_dot(panel, {18, y - 6}, state.looking_forward, "Forward", {32, y});

  std::ostringstream oss;
  oss.setf(std::ios::fixed);
  oss.precision(2);
  oss << "Eye open: " << state.eye_openness;
  cv::putText(panel, oss.str(), {10, panel_h_ - 78}, cv::FONT_HERSHEY_SIMPLEX, 0.45,
              cv::Scalar(220, 220, 230), 1, cv::LINE_AA);
  oss.str("");
  oss << "Head yaw: " << state.head_turn_deg << " deg";
  cv::putText(panel, oss.str(), {10, panel_h_ - 58}, cv::FONT_HERSHEY_SIMPLEX, 0.45,
              cv::Scalar(220, 220, 230), 1, cv::LINE_AA);

  if (state.alert_distracted) {
    cv::rectangle(panel, cv::Rect(0, panel_h_ - 28, panel_w_, 28), cv::Scalar(0, 60, 255), -1);
    cv::putText(panel, "DISTRACTION", {panel_w_ / 2 - 110, panel_h_ - 8}, cv::FONT_HERSHEY_DUPLEX, 0.7,
                cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
  }

  if (state.alert_drowsy) {
    cv::rectangle(panel, cv::Rect(0, 0, panel_w_, panel_h_), cv::Scalar(0, 120, 255), 4);
    const char* msg = "DROWSINESS ALERT";
    int baseline = 0;
    const double fs = 0.85;
    const cv::Size ts = cv::getTextSize(msg, cv::FONT_HERSHEY_DUPLEX, fs, 2, &baseline);
    const cv::Point org((panel_w_ - ts.width) / 2, panel_h_ / 2);
    cv::rectangle(panel, org + cv::Point(-8, -ts.height - 8), org + cv::Point(ts.width + 8, 12),
                  cv::Scalar(0, 100, 220), -1);
    cv::putText(panel, msg, org, cv::FONT_HERSHEY_DUPLEX, fs, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
  }
}
