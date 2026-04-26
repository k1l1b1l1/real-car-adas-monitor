#pragma once

#include <atomic>
#include <chrono>
#include <mutex>

#include "obd_parser.h"
#include "onnx_classifier.h"

/**
 * @brief Общее состояние между потоком OBD и главным потоком (камера + отрисовка).
 */
struct SharedState {
  std::mutex mutex;
  std::atomic<bool> running{true};
  std::atomic<bool> paused{false};

  OBDRecord current_obd{};
  ClassificationResult last_class{};

  std::atomic<uint64_t> obd_records_processed{0};
  std::atomic<int> alerts_total{0};
  std::atomic<int> alerts_drowsy{0};
  std::atomic<int> alerts_distract{0};
  std::atomic<int> alerts_aggressive{0};

  std::chrono::steady_clock::time_point t_start{std::chrono::steady_clock::now()};
};
