/**
 * @file dashboard.h
 * @brief Приборная панель (левая половина 640×480) поверх кадра OpenCV.
 */
#pragma once

#include <opencv2/core.hpp>
#include <string>

/** @brief Входные данные для отрисовки приборов. */
struct DashboardInputs {
  double speed_kmh{};
  double rpm{};
  double coolant_temp{};
  double fuel_level{};
  double throttle_pos{};
  /** @brief Метка стиля: 0 SLOW, 1 NORMAL, 2 AGGRESSIVE. */
  int driving_label{};
};

/** @brief Отрисовка спидометра, тахометра, полос и предупреждений. */
class Dashboard {
 public:
  void draw(cv::Mat& frame, const DashboardInputs& data);

 private:
  static constexpr int kPanelW = 640;
  static constexpr int kPanelH = 200;

  void drawGauge(cv::Mat& roi, cv::Point center, int radius, double value, double vmin, double vmax,
                 const std::string& title, bool speedometer);
  void drawLinearGauge(cv::Mat& roi, const cv::Rect& bar_rect, double value, double vmin, double vmax,
                       const std::string& label, const cv::Scalar& fill_color);
  void drawDrivingStyle(cv::Mat& roi, cv::Point org, int label);
  void drawWarnings(cv::Mat& roi, const DashboardInputs& data);
};
