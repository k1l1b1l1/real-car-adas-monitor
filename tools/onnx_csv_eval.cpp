/**
 * Консольная проверка ONNXClassifier + OBDParser по CSV (без камеры и DMS).
 * Запуск из корня репозитория:
 *   build\Release\OnnxCsvEval.exe
 *   build\Release\OnnxCsvEval.exe data\obd_assignment_carla.csv models\driver_classifier.onnx models\normalization_params.json 20
 */
#include <array>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>

#ifdef _WIN32
#include <windows.h>
#endif

#include "obd_parser.h"
#include "onnx_classifier.h"

namespace {

const char* label_name(int k) {
  switch (k) {
    case 0:
      return "SLOW";
    case 1:
      return "NORMAL";
    case 2:
      return "AGGRESSIVE";
    default:
      return "?";
  }
}

}  // namespace

int main(int argc, char* argv[]) {
#ifdef _WIN32
  SetConsoleOutputCP(CP_UTF8);
  SetConsoleCP(CP_UTF8);
#endif

  const std::string csv =
      (argc > 1) ? argv[1] : std::string("data/obd_assignment_carla.csv");
  const std::string onnx =
      (argc > 2) ? argv[2] : std::string("models/driver_classifier.onnx");
  const std::string json =
      (argc > 3) ? argv[3] : std::string("models/normalization_params.json");
  int max_rows = 20;
  if (argc > 4) {
    try {
      max_rows = std::stoi(argv[4]);
    } catch (...) {
      std::cerr << "Invalid row count, using 20.\n";
      max_rows = 20;
    }
    if (max_rows < 1) {
      max_rows = 1;
    }
  }

  std::cout << "CSV:   " << csv << '\n';
  std::cout << "ONNX:  " << onnx << '\n';
  std::cout << "JSON:  " << json << '\n';
  std::cout << "Rows:  " << max_rows << "\n\n";

  OBDParser parser;
  const int loaded = parser.load(csv);
  if (loaded < 0) {
    std::cerr << "Failed to load CSV.\n";
    return 1;
  }
  std::cout << "Loaded records: " << loaded << "\n\n";

  std::unique_ptr<ONNXClassifier> clf;
  try {
    clf = std::make_unique<ONNXClassifier>(onnx, json);
  } catch (const std::exception& e) {
    std::cerr << "ONNXClassifier: " << e.what() << '\n';
    return 1;
  }

  const int n = static_cast<int>(parser.recordCount());
  const int use = (n < max_rows) ? n : max_rows;

  std::cout
      << "(Первые строки CSV часто — старт симуляции: нули по скорости/газу; метка из эвристики\n"
      << " и ответ сети могут расходиться. Ниже — также точность по всему файлу.)\n\n";

  std::cout << std::left << std::setw(5) << "#" << std::setw(12) << "true" << std::setw(12) << "pred"
            << std::setw(12) << "conf" << '\n';
  std::cout << std::string(44, '-') << '\n';

  int correct = 0;
  for (int i = 0; i < use; ++i) {
    const OBDRecord& rec = parser.getRecord(i);
    const std::array<float, 6> feat = {
        static_cast<float>(rec.speed_kmh),
        static_cast<float>(rec.engine_rpm),
        static_cast<float>(rec.throttle_pos),
        static_cast<float>(rec.coolant_temp),
        static_cast<float>(rec.fuel_level),
        static_cast<float>(rec.intake_air_temp),
    };
    const ClassificationResult r = clf->classify(feat);
    if (r.label == rec.label) {
      ++correct;
    }
    std::cout << std::left << std::setw(5) << (i + 1) << std::setw(12) << label_name(rec.label)
              << std::setw(12) << label_name(r.label) << std::fixed << std::setprecision(4)
              << std::setw(12) << r.confidence << '\n';
  }

  const double acc = use > 0 ? (100.0 * static_cast<double>(correct) / static_cast<double>(use)) : 0.0;
  std::cout << std::string(44, '-') << '\n';
  std::cout << "Accuracy on first " << use << " rows: " << std::fixed << std::setprecision(1) << acc << "% ("
            << correct << "/" << use << ")\n\n";

  int ok_all = 0;
  for (int i = 0; i < n; ++i) {
    const OBDRecord& rec = parser.getRecord(i);
    const std::array<float, 6> feat = {
        static_cast<float>(rec.speed_kmh),
        static_cast<float>(rec.engine_rpm),
        static_cast<float>(rec.throttle_pos),
        static_cast<float>(rec.coolant_temp),
        static_cast<float>(rec.fuel_level),
        static_cast<float>(rec.intake_air_temp),
    };
    const ClassificationResult r = clf->classify(feat);
    if (r.label == rec.label) {
      ++ok_all;
    }
  }
  const double acc_all =
      n > 0 ? (100.0 * static_cast<double>(ok_all) / static_cast<double>(n)) : 0.0;
  std::cout << "Accuracy on ALL " << n << " rows: " << std::fixed << std::setprecision(1) << acc_all << "% ("
            << ok_all << "/" << n << ")\n";
  return 0;
}
