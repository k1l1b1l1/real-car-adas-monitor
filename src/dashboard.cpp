#include "dashboard.h"

#include <algorithm>
#include <cmath>
#include <sstream>

#include <opencv2/imgproc.hpp>

namespace {

double clampd(double v, double lo, double hi) {
  return std::max(lo, std::min(hi, v));
}

double valueToNeedleAngleDeg(double value, double vmin, double vmax) {
  const double f = clampd((value - vmin) / (vmax - vmin), 0.0, 1.0);
  return 135.0 + f * 270.0;
}

cv::Point needleTip(cv::Point center, int radius, double value, double vmin, double vmax) {
  const double deg = valueToNeedleAngleDeg(value, vmin, vmax);
  const double rad = deg * CV_PI / 180.0;
  const int x = center.x + static_cast<int>(std::lround(radius * std::cos(rad)));
  // OpenCV angle convention is clockwise with +Y pointing down in image coordinates.
  const int y = center.y + static_cast<int>(std::lround(radius * std::sin(rad)));
  return {x, y};
}

cv::Point polarPoint(cv::Point center, int r, double deg) {
  const double rad = deg * CV_PI / 180.0;
  const int x = center.x + static_cast<int>(std::lround(r * std::cos(rad)));
  const int y = center.y + static_cast<int>(std::lround(r * std::sin(rad)));
  return {x, y};
}

void drawTicks(cv::Mat& roi, cv::Point center, int radius, double vmin, double vmax, int major, int minor,
               bool speedometer) {
  const double start = 135.0;
  const double end = 405.0;
  const int r0 = radius - 4;
  const int r1_major = radius - 16;
  const int r1_minor = radius - 11;
  const cv::Scalar col_major(200, 200, 210);
  const cv::Scalar col_minor(120, 120, 130);

  for (int v = static_cast<int>(vmin); v <= static_cast<int>(vmax); v += minor) {
    const bool is_major = (v % major) == 0;
    const double deg = valueToNeedleAngleDeg(static_cast<double>(v), vmin, vmax);
    const cv::Point p0 = polarPoint(center, r0, deg);
    const cv::Point p1 = polarPoint(center, is_major ? r1_major : r1_minor, deg);
    cv::line(roi, p0, p1, is_major ? col_major : col_minor, is_major ? 2 : 1, cv::LINE_AA);

    if (is_major) {
      std::ostringstream oss;
      if (speedometer) {
        oss << v;
      } else {
        oss << (v / 1000);
      }
      const cv::Point pt = polarPoint(center, radius - 30, deg);
      cv::putText(roi, oss.str(), {pt.x - 10, pt.y + 6}, cv::FONT_HERSHEY_SIMPLEX, 0.38,
                  cv::Scalar(210, 210, 220), 1, cv::LINE_AA);
    }
  }
}

}

void Dashboard::drawGauge(cv::Mat& roi, cv::Point center, int radius, double value, double vmin,
                          double vmax, const std::string& title, bool speedometer) {
  const cv::Size axes(radius, radius);
  const int thick = 10;

  // Outer bezel + dark dial.
  cv::circle(roi, center, radius + 2, cv::Scalar(15, 15, 18), -1, cv::LINE_AA);
  cv::circle(roi, center, radius, cv::Scalar(35, 35, 40), -1, cv::LINE_AA);
  cv::circle(roi, center, radius, cv::Scalar(75, 78, 85), 2, cv::LINE_AA);
  cv::ellipse(roi, center, axes, 0, 135, 405, cv::Scalar(60, 62, 68), 3, cv::LINE_AA);

  const double v = clampd(value, vmin, vmax);
  const double ang_end = valueToNeedleAngleDeg(v, vmin, vmax);

  if (speedometer) {
    drawTicks(roi, center, radius, vmin, vmax, 20, 10, true);
  } else {
    // RPM: major 1000, minor 500
    drawTicks(roi, center, radius, 0.0, 6000.0, 1000, 500, false);
  }

  if (speedometer) {
    const cv::Scalar col = v < 90.0 ? cv::Scalar(0, 200, 80) : cv::Scalar(0, 60, 255);
    cv::ellipse(roi, center, axes, 0, 135, ang_end, col, thick, cv::LINE_AA);
  } else {
    const double red_start_val = 4500.0;
    if (v <= red_start_val) {
      cv::ellipse(roi, center, axes, 0, 135, ang_end, cv::Scalar(220, 220, 230), thick, cv::LINE_AA);
    } else {
      const double ang_red = valueToNeedleAngleDeg(red_start_val, vmin, vmax);
      cv::ellipse(roi, center, axes, 0, 135, ang_red, cv::Scalar(220, 220, 230), thick, cv::LINE_AA);
      cv::ellipse(roi, center, axes, 0, ang_red, ang_end, cv::Scalar(0, 80, 255), thick, cv::LINE_AA);
    }
  }

  const cv::Point tip = needleTip(center, radius - 12, v, vmin, vmax);
  cv::line(roi, center, tip, cv::Scalar(250, 250, 255), 2, cv::LINE_AA);
  cv::circle(roi, center, 10, cv::Scalar(20, 20, 25), -1, cv::LINE_AA);
  cv::circle(roi, center, 5, cv::Scalar(220, 220, 230), -1, cv::LINE_AA);

  std::ostringstream oss;
  if (speedometer) {
    oss << static_cast<int>(std::lround(v));
  } else {
    oss << static_cast<int>(std::lround(v));
  }
  // Digital readout near bottom.
  if (speedometer) {
    cv::putText(roi, oss.str(), {center.x - 18, center.y + 32}, cv::FONT_HERSHEY_DUPLEX, 0.9,
                cv::Scalar(240, 240, 245), 2, cv::LINE_AA);
    cv::putText(roi, "km/h", {center.x - 22, center.y + 52}, cv::FONT_HERSHEY_SIMPLEX, 0.45,
                cv::Scalar(200, 200, 210), 1, cv::LINE_AA);
  } else {
    cv::putText(roi, oss.str(), {center.x - 24, center.y + 34}, cv::FONT_HERSHEY_DUPLEX, 0.7,
                cv::Scalar(240, 240, 245), 2, cv::LINE_AA);
    cv::putText(roi, "RPM", {center.x - 16, center.y + 54}, cv::FONT_HERSHEY_SIMPLEX, 0.45,
                cv::Scalar(200, 200, 210), 1, cv::LINE_AA);
  }

  cv::putText(roi, title, {center.x - 26, center.y + radius - 6}, cv::FONT_HERSHEY_SIMPLEX, 0.45,
              cv::Scalar(170, 170, 180), 1, cv::LINE_AA);
}

void Dashboard::drawLinearGauge(cv::Mat& roi, const cv::Rect& bar_rect, double value, double vmin,
                                 double vmax, const std::string& label, const cv::Scalar& fill_color) {
  const double v = clampd(value, vmin, vmax);
  const double t = (v - vmin) / (vmax - vmin);

  cv::rectangle(roi, bar_rect, cv::Scalar(40, 40, 45), -1, cv::LINE_AA);
  const int fw = std::max(0, static_cast<int>(std::lround(t * bar_rect.width)));
  if (fw > 0) {
    cv::rectangle(roi, cv::Rect(bar_rect.x, bar_rect.y, fw, bar_rect.height), fill_color, -1, cv::LINE_AA);
  }
  cv::rectangle(roi, bar_rect, cv::Scalar(90, 90, 100), 1, cv::LINE_AA);

  cv::putText(roi, label, {bar_rect.x, bar_rect.y - 6}, cv::FONT_HERSHEY_SIMPLEX, 0.45,
              cv::Scalar(210, 210, 220), 1, cv::LINE_AA);
  std::ostringstream val;
  val << static_cast<int>(std::lround(v));
  cv::putText(roi, val.str(), {bar_rect.x + bar_rect.width - 36, bar_rect.y + bar_rect.height - 5},
              cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(220, 220, 230), 1, cv::LINE_AA);
}

void Dashboard::drawDrivingStyle(cv::Mat& roi, cv::Point org, int label) {
  const char* text = "?";
  cv::Scalar color(180, 180, 180);
  if (label == 0) {
    text = "Style: SLOW";
    color = cv::Scalar(255, 255, 0);
  } else if (label == 1) {
    text = "Style: NORMAL";
    color = cv::Scalar(0, 200, 80);
  } else if (label == 2) {
    text = "Style: AGGRESSIVE";
    color = cv::Scalar(0, 60, 255);
  }
  cv::putText(roi, text, org, cv::FONT_HERSHEY_DUPLEX, 0.65, color, 2, cv::LINE_AA);
}

void Dashboard::drawWarnings(cv::Mat& roi, const DashboardInputs& data) {
  int y = 196;
  const cv::Scalar warn(0, 200, 255);
  if (data.coolant_temp > 100.0) {
    cv::putText(roi, "! Coolant > 100 C", {20, y}, cv::FONT_HERSHEY_SIMPLEX, 0.55, warn, 2, cv::LINE_AA);
    y -= 26;
  }
  if (data.fuel_level < 15.0) {
    cv::putText(roi, "! Low fuel < 15%", {20, y}, cv::FONT_HERSHEY_SIMPLEX, 0.55, warn, 2, cv::LINE_AA);
  }
}

void Dashboard::draw(cv::Mat& frame, const DashboardInputs& data) {
  if (frame.cols < kPanelW || frame.rows < kPanelH) {
    return;
  }
  cv::Mat roi = frame(cv::Rect(0, 0, kPanelW, kPanelH));

  cv::Mat panel = roi.clone();
  cv::rectangle(panel, cv::Rect(0, 0, kPanelW, kPanelH), cv::Scalar(18, 20, 24), -1);
  cv::addWeighted(roi, 0.25, panel, 0.75, 0, roi);

  drawGauge(roi, {170, 105}, 88, data.speed_kmh, 0.0, 140.0, "SPEED", true);
  drawGauge(roi, {470, 105}, 88, data.rpm, 0.0, 6000.0, "TACH", false);

  drawLinearGauge(roi, {18, 170, 604, 12}, data.throttle_pos, 0.0, 100.0, "THROTTLE (%)",
                  cv::Scalar(100, 200, 100));

  drawDrivingStyle(roi, {18, 155}, data.driving_label);
  drawWarnings(roi, data);
}
