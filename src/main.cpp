#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>

#ifdef _WIN32
#include <windows.h>
#endif

#include <opencv2/core/utils/logger.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/videoio.hpp>

#include <filesystem>

#include "dashboard.h"
#include "dms_hud.h"
#include "dms_monitor.h"
#include "obd_parser.h"
#include "onnx_classifier.h"
#include "shared_state.h"

namespace fs = std::filesystem;

namespace {

bool open_camera(cv::VideoCapture& cap, int preferred_index, const std::string& video_path) {
  if (!video_path.empty()) {
    const fs::path p(video_path);
    if (!fs::exists(p)) {
      std::cerr << "REALCAR_VIDEO: file not found: " << video_path << '\n';
      return false;
    }
    cap.open(video_path);
    if (cap.isOpened()) {
      std::cout << "Input: video file " << fs::absolute(p).string() << '\n' << std::flush;
      return true;
    }
    std::cerr << "Cannot open video: " << video_path << '\n';
    return false;
  }

  struct SilenceOpenCvWarn {
    cv::utils::logging::LogLevel prev;
    SilenceOpenCvWarn() : prev(cv::utils::logging::getLogLevel()) {
      cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_ERROR);
    }
    ~SilenceOpenCvWarn() {
      cv::utils::logging::setLogLevel(prev);
    }
  } silence;

#ifdef _WIN32
  auto try_index = [&](int idx) -> bool {
    cap.open(idx);
    if (cap.isOpened()) {
      cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
      cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
      std::cout << "Camera: index " << idx << ", default backend\n" << std::flush;
      return true;
    }
    cap.open(idx, cv::CAP_DSHOW);
    if (cap.isOpened()) {
      cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
      cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
      std::cout << "Camera: index " << idx << ", DirectShow\n" << std::flush;
      return true;
    }
    cap.open(idx, cv::CAP_MSMF);
    if (cap.isOpened()) {
      cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
      cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
      std::cout << "Camera: index " << idx << ", MSMF\n" << std::flush;
      return true;
    }
    return false;
  };
  if (preferred_index >= 0) {
    return try_index(preferred_index);
  }
  for (int idx = 0; idx < 8; ++idx) {
    if (try_index(idx)) {
      return true;
    }
  }
#else
  if (preferred_index >= 0) {
    cap.open(preferred_index);
    if (cap.isOpened()) {
      cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
      cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
      std::cout << "Camera: index " << preferred_index << '\n' << std::flush;
      return true;
    }
    return false;
  }
  for (int idx = 0; idx < 8; ++idx) {
    cap.open(idx);
    if (cap.isOpened()) {
      cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
      cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
      std::cout << "Camera: index " << idx << '\n' << std::flush;
      return true;
    }
  }
#endif
  return false;
}

void log_alert(std::ofstream& log, const std::string& kind) {
  if (!log) {
    return;
  }
  const auto t =
      std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
  log << std::put_time(std::localtime(&t), "%Y-%m-%d %H:%M:%S") << " " << kind << '\n';
  log.flush();
}

void obd_worker(SharedState* st, const std::string& csv_path, const std::string& onnx_path,
                const std::string& json_path) {
  OBDParser parser;
  while (st->running.load(std::memory_order_acquire) && parser.load(csv_path) < 0) {
    std::cerr << "OBD thread: CSV not ready yet, waiting: " << csv_path << '\n';
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
  }
  if (!st->running.load(std::memory_order_acquire)) {
    return;
  }
  std::unique_ptr<ONNXClassifier> clf;
  try {
    clf = std::make_unique<ONNXClassifier>(onnx_path, json_path);
  } catch (const std::exception& e) {
    std::cerr << "OBD thread: ONNX: " << e.what() << '\n';
    st->running = false;
    return;
  }
  int idx = 0;
  int prev_drive_label = -1;
  int n = static_cast<int>(parser.recordCount());
  int last_loaded_n = n;
  auto last_reload = std::chrono::steady_clock::now();

  while (st->running.load(std::memory_order_acquire)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    if (!st->running.load(std::memory_order_acquire)) {
      break;
    }

    const auto now = std::chrono::steady_clock::now();
    if (now - last_reload > std::chrono::milliseconds(700)) {
      const int loaded2 = parser.load(csv_path);
      if (loaded2 >= 0) {
        n = static_cast<int>(parser.recordCount());
        last_loaded_n = n;
      } else {
        n = last_loaded_n;
      }
      last_reload = now;
    }

    if (n <= 0) {
      continue;
    }

    if (idx >= n) {
      continue;
    }
    const OBDRecord& rec = parser.getRecord(idx);
    idx += 1;

    const std::array<float, 6> feat = {
        static_cast<float>(rec.speed_kmh),
        static_cast<float>(rec.engine_rpm),
        static_cast<float>(rec.throttle_pos),
        static_cast<float>(rec.coolant_temp),
        static_cast<float>(rec.fuel_level),
        static_cast<float>(rec.intake_air_temp),
    };
    const ClassificationResult res = clf->classify(feat);

    if (res.label == 2 && prev_drive_label != 2) {
      st->alerts_aggressive.fetch_add(1, std::memory_order_relaxed);
      st->alerts_total.fetch_add(1, std::memory_order_relaxed);
    }
    prev_drive_label = res.label;

    {
      std::lock_guard<std::mutex> lock(st->mutex);
      st->current_obd = rec;
      st->last_class = res;
    }
    st->obd_records_processed.fetch_add(1, std::memory_order_relaxed);
  }
}

}

int main(int argc, char* argv[]) {
#ifdef _WIN32
  SetConsoleOutputCP(CP_UTF8);
  SetConsoleCP(CP_UTF8);
#endif

  std::cout << "RealCarADAS Monitor starting...\n" << std::flush;

  const std::string csv = (argc > 1) ? argv[1] : std::string("data/obd_assignment_carla.csv");
  const std::string onnx = (argc > 2) ? argv[2] : std::string("models/driver_classifier.onnx");
  const std::string json = (argc > 3) ? argv[3] : std::string("models/normalization_params.json");
  const std::string dproto = (argc > 4) ? argv[4] : std::string("models/deploy.prototxt");
  const std::string dcaff = (argc > 5) ? argv[5] : std::string("models/res10_300x300_ssd_iter_140000.caffemodel");
  const std::string haar = (argc > 6) ? argv[6] : std::string("models/haarcascade_eye.xml");

  int camera_index = -1;
  if (argc > 7) {
    try {
      camera_index = std::stoi(argv[7]);
    } catch (...) {
      std::cerr << "Invalid camera index (8th argument, integer).\n";
      return 1;
    }
  } else if (const char* env_cam = std::getenv("REALCAR_CAMERA")) {
    try {
      camera_index = std::stoi(std::string(env_cam));
    } catch (...) {
      camera_index = -1;
    }
  }

  std::string video_path;
  if (const char* env_vid = std::getenv("REALCAR_VIDEO")) {
    video_path = env_vid;
  }

  fs::create_directories("output");

  SharedState shared;
  shared.t_start = std::chrono::steady_clock::now();

  std::cout << "CSV: " << csv << "\nONNX: " << onnx << "\nJSON: " << json << '\n' << std::flush;
  std::thread obd_thr(obd_worker, &shared, csv, onnx, json);

  std::this_thread::sleep_for(std::chrono::milliseconds(400));
  if (!shared.running.load(std::memory_order_acquire)) {
    std::cerr << "Telemetry/ONNX thread stopped. Check CSV path and ONNX/JSON models.\n";
    obd_thr.join();
    return 1;
  }

  std::unique_ptr<DMSMonitor> dms;
  try {
    dms = std::make_unique<DMSMonitor>(dproto, dcaff, haar);
  } catch (const std::exception& e) {
    std::cerr << "DMS init failed: " << e.what() << '\n';
    std::cerr << "Paths: " << dproto << " | " << dcaff << " | " << haar << '\n';
    std::cerr << "From repo root, run: powershell -ExecutionPolicy Bypass -File scripts\\fetch_dms_models.ps1\n";
    shared.running = false;
    obd_thr.join();
    return 1;
  }
  std::cout << "DMS models OK\n" << std::flush;

  DMSHUD hud;
  Dashboard dash;
  cv::VideoCapture cap;
  bool video_ok = open_camera(cap, camera_index, video_path);
  if (!video_ok) {
    std::cerr << "Video input not opened; running in dashboard-only mode (no DMS).\n";
    std::cerr << "To enable DMS:\n";
    std::cerr << "  • USB webcam: close other apps using the camera; try set REALCAR_CAMERA=1\n";
    std::cerr << "  • Or pass camera index as 8th argument (after Haar path)\n";
    std::cerr << "  • Or test without a camera: set REALCAR_VIDEO=path\\to\\clip.mp4\n";
  } else {
    std::cout << (video_path.empty() ? "Camera OK\n" : "Video file playback OK\n") << std::flush;
  }

  const int out_fps = 15;
  cv::VideoWriter writer(
      "output/result_situation2.mp4", cv::VideoWriter::fourcc('m', 'p', '4', 'v'), out_fps,
      cv::Size(640, 480));
  if (!writer.isOpened()) {
    std::cerr << "Warning: VideoWriter not opened, file not saved\n";
  }

  std::ofstream alert_log("output/dms_alerts.log", std::ios::out | std::ios::trunc);
  if (!alert_log) {
    std::cerr << "Warning: cannot open output/dms_alerts.log\n";
  }

  std::cout << "Keys: Q quit | SPACE pause | S screenshot\n" << std::flush;

  bool prev_drowsy = false;
  bool prev_dist = false;
  uint64_t frames = 0;
  int shot_idx = 0;

  cv::Mat canvas;
  const std::string win = "RealCarADAS integrated";
  cv::namedWindow(win, cv::WINDOW_AUTOSIZE);
  cv::moveWindow(win, 900, 260);
  cv::resizeWindow(win, 640, 480);

  int empty_streak = 0;
  while (shared.running.load(std::memory_order_acquire)) {
    if (shared.paused.load(std::memory_order_acquire)) {
      const int k = cv::waitKey(30);
      if (k == 'q' || k == 'Q' || k == 27) {
        shared.running = false;
        break;
      }
      if (k == ' ') {
        shared.paused = false;
      }
      if (!canvas.empty()) {
        cv::imshow(win, canvas);
      }
      continue;
    }

    cv::Mat cam;
    DriverState dstate{};
    if (video_ok) {
      cap >> cam;
      if (cam.empty()) {
        ++empty_streak;
        if (empty_streak > 60) {
          std::cerr << "Camera returned empty frames — stopping.\n";
          break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        continue;
      }
      empty_streak = 0;
      dstate = dms->analyze(cam);
    }

    if (dstate.alert_drowsy && !prev_drowsy) {
      shared.alerts_drowsy.fetch_add(1, std::memory_order_relaxed);
      shared.alerts_total.fetch_add(1, std::memory_order_relaxed);
      log_alert(alert_log, "DROWSINESS");
    }
    if (dstate.alert_distracted && !prev_dist) {
      shared.alerts_distract.fetch_add(1, std::memory_order_relaxed);
      shared.alerts_total.fetch_add(1, std::memory_order_relaxed);
      log_alert(alert_log, "DISTRACTION");
    }
    prev_drowsy = dstate.alert_drowsy;
    prev_dist = dstate.alert_distracted;

    OBDRecord obd{};
    ClassificationResult clf{};
    {
      std::lock_guard<std::mutex> lock(shared.mutex);
      obd = shared.current_obd;
      clf = shared.last_class;
    }

    DashboardInputs di{};
    di.speed_kmh = obd.speed_kmh;
    di.rpm = obd.engine_rpm;
    di.coolant_temp = obd.coolant_temp;
    di.fuel_level = obd.fuel_level;
    di.throttle_pos = obd.throttle_pos;
    di.driving_label = clf.label;

    canvas = cv::Mat(480, 640, CV_8UC3, cv::Scalar(25, 28, 32));
    dash.draw(canvas, di);
    if (video_ok) {
      hud.draw(canvas, dstate, cam);
    }

    if (writer.isOpened()) {
      writer.write(canvas);
    }
    cv::imshow(win, canvas);
    ++frames;

    const int key = cv::waitKey(1);
    if (key == 'q' || key == 'Q' || key == 27) {
      shared.running = false;
    } else if (key == ' ') {
      shared.paused = true;
    } else if (key == 's' || key == 'S') {
      std::ostringstream name;
      name << "output/screenshot_" << shot_idx++ << ".png";
      cv::imwrite(name.str(), canvas);
      std::cout << "Saved " << name.str() << '\n';
    }
  }

  shared.running = false;
  obd_thr.join();
  writer.release();
  alert_log.close();

  const auto t_end = std::chrono::steady_clock::now();
  const double sec =
      std::chrono::duration<double>(t_end - shared.t_start).count();
  const double fps = (sec > 0) ? (static_cast<double>(frames) / sec) : 0.0;

  std::cout << "\n=== Session ===\n";
  std::cout << "Runtime, s: " << std::fixed << std::setprecision(2) << sec << '\n';
  std::cout << "Approx. FPS: " << std::setprecision(1) << fps << '\n';
  std::cout << "OBD records processed: " << shared.obd_records_processed.load() << '\n';
  std::cout << "Alerts total: " << shared.alerts_total.load() << '\n';
  std::cout << "  drowsiness: " << shared.alerts_drowsy.load() << '\n';
  std::cout << "  distraction: " << shared.alerts_distract.load() << '\n';
  std::cout << "  aggressive driving: " << shared.alerts_aggressive.load() << '\n';

  return 0;
}
