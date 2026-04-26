/**
 * @file dms_hud.h
 * @brief Оверлей DMS на правой половине кадра 1280×480.
 */
#pragma once

#include "dms_monitor.h"

#include <opencv2/core.hpp>

/** @brief Камера (нижняя панель), рамка лица, индикаторы и алерты. */
class DMSHUD {
 public:
  explicit DMSHUD(int panel_width = 640, int panel_height = 280, int x0 = 0, int y0 = 200);

  /** @brief Вставка видео в заданный прямоугольник и отрисовка HUD. */
  void draw(cv::Mat& dest, const DriverState& state, const cv::Mat& camera_bgr);

 private:
  int panel_w_;
  int panel_h_;
  int x0_{};
  int y0_{};
};
