/**
 * @file onnx_classifier.h
 * @brief Классификация стиля вождения через ONNX Runtime и z-score нормализацию.
 */
#pragma once

#include <array>
#include <memory>
#include <string>

/** @brief Результат инференса (логиты → softmax). */
struct ClassificationResult {
  int label{};
  float confidence{};
  std::array<float, 3> scores{};
};

/**
 * @brief Загрузка ONNX-модели и JSON mean/std; выход — класс и вероятности.
 */
class ONNXClassifier {
 public:
  /** @brief Загрузка модели; бросает std::runtime_error при сбое. */
  ONNXClassifier(const std::string& model_path, const std::string& normalization_json_path);
  ~ONNXClassifier();

  ClassificationResult classify(const std::array<float, 6>& features);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
