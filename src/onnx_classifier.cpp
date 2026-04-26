#include "onnx_classifier.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

namespace fs = std::filesystem;

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {

std::string read_whole_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("ONNXClassifier: cannot open file: " + path);
  }
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

std::vector<float> parse_json_float_array(const std::string& text, const std::string& key) {
  const std::string needle = std::string("\"") + key + "\"";
  const size_t key_pos = text.find(needle);
  if (key_pos == std::string::npos) {
    throw std::runtime_error("ONNXClassifier: JSON missing key \"" + key + "\"");
  }
  size_t p = text.find('[', key_pos);
  if (p == std::string::npos) {
    throw std::runtime_error("ONNXClassifier: JSON '[' not found for \"" + key + "\"");
  }
  ++p;
  std::vector<float> out;
  while (p < text.size()) {
    while (p < text.size() &&
           (std::isspace(static_cast<unsigned char>(text[p])) || text[p] == ',')) {
      ++p;
    }
    if (p < text.size() && text[p] == ']') {
      break;
    }
    if (p >= text.size()) {
      throw std::runtime_error("ONNXClassifier: JSON unterminated array \"" + key + "\"");
    }
    try {
      std::size_t len = 0;
      const float v = std::stof(text.substr(p), &len);
      out.push_back(v);
      p += len;
    } catch (const std::exception&) {
      throw std::runtime_error("ONNXClassifier: JSON invalid number in \"" + key + "\"");
    }
  }
  if (out.size() != 6) {
    throw std::runtime_error("ONNXClassifier: expected 6 floats in \"" + key + "\", got " +
                             std::to_string(out.size()));
  }
  return out;
}

#ifdef _WIN32
std::wstring utf8_to_wide(const std::string& utf8) {
  if (utf8.empty()) {
    return L"";
  }
  const int n = MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), -1, nullptr, 0);
  if (n <= 0) {
    throw std::runtime_error("ONNXClassifier: MultiByteToWideChar failed");
  }
  std::wstring w(static_cast<size_t>(n - 1), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), -1, w.data(), n);
  return w;
}
#endif

static std::string absolute_path_utf8(const std::string& p) {
  fs::path path(p);
  path = fs::absolute(path).lexically_normal();
  return path.string();
}

void softmax_3(float* v) {
  const float m = std::max({v[0], v[1], v[2]});
  double s = 0;
  for (int i = 0; i < 3; ++i) {
    v[i] = std::exp(static_cast<double>(v[i] - m));
    s += v[i];
  }
  for (int i = 0; i < 3; ++i) {
    v[i] = static_cast<float>(v[i] / s);
  }
}

}

struct ONNXClassifier::Impl {
  Ort::Env env;
  Ort::SessionOptions session_options;
  std::unique_ptr<Ort::Session> session;
  std::vector<float> mean;
  std::vector<float> stddev;

  Impl(const std::string& model_path, const std::string& json_path)
      : env(ORT_LOGGING_LEVEL_WARNING, "RealCarADAS") {
    const std::string json_abs = absolute_path_utf8(json_path);
    const std::string model_abs = absolute_path_utf8(model_path);
    const std::string json_text = read_whole_file(json_abs);
    mean = parse_json_float_array(json_text, "mean");
    stddev = parse_json_float_array(json_text, "std");
#ifdef _WIN32
    const std::wstring wpath = utf8_to_wide(model_abs);
    session = std::make_unique<Ort::Session>(env, wpath.c_str(), session_options);
#else
    session = std::make_unique<Ort::Session>(env, model_abs.c_str(), session_options);
#endif
  }
};

ONNXClassifier::ONNXClassifier(const std::string& model_path,
                               const std::string& normalization_json_path) {
  try {
    impl_ = std::make_unique<Impl>(model_path, normalization_json_path);
  } catch (const Ort::Exception& e) {
    throw std::runtime_error(std::string("ONNXClassifier: Ort::Exception: ") + e.what());
  } catch (const std::runtime_error&) {
    throw;
  } catch (const std::exception& e) {
    throw std::runtime_error(std::string("ONNXClassifier: ") + e.what());
  }
}

ONNXClassifier::~ONNXClassifier() = default;

ClassificationResult ONNXClassifier::classify(const std::array<float, 6>& features) {
  if (!impl_ || !impl_->session) {
    throw std::runtime_error("ONNXClassifier: model not loaded");
  }

  std::array<float, 6> norm{};
  for (int i = 0; i < 6; ++i) {
    float s = impl_->stddev[i];
    if (s < 1e-8f) {
      s = 1e-8f;
    }
    norm[i] = (features[i] - impl_->mean[i]) / s;
  }

  Ort::MemoryInfo mem_info =
      Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  const std::array<int64_t, 2> shape = {1, 6};
  Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
      mem_info, norm.data(), norm.size(), shape.data(), shape.size());

  const char* input_names[] = {"features"};
  const char* output_names[] = {"class_scores"};
  std::vector<Ort::Value> outputs;
  try {
    outputs = impl_->session->Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1,
                                  output_names, 1);
  } catch (const Ort::Exception& e) {
    throw std::runtime_error(std::string("ONNXClassifier::classify Run failed: ") + e.what());
  }

  const float* logits = outputs[0].GetTensorData<float>();
  ClassificationResult r;
  r.scores[0] = logits[0];
  r.scores[1] = logits[1];
  r.scores[2] = logits[2];
  softmax_3(r.scores.data());

  r.label = 0;
  if (r.scores[1] > r.scores[r.label]) r.label = 1;
  if (r.scores[2] > r.scores[r.label]) r.label = 2;
  r.confidence = r.scores[r.label];
  return r;
}
