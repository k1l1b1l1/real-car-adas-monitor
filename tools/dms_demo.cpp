#include <iostream>
#include <memory>
#include <string>

#include <opencv2/highgui.hpp>
#include <opencv2/videoio.hpp>

#include "dms_hud.h"
#include "dms_monitor.h"

int main(int argc, char** argv) {
  const std::string proto = (argc > 1) ? argv[1] : std::string("models/deploy.prototxt");
  const std::string weights =
      (argc > 2) ? argv[2] : std::string("models/res10_300x300_ssd_iter_140000.caffemodel");
  const std::string haar = (argc > 3) ? argv[3] : std::string("models/haarcascade_eye.xml");

  std::unique_ptr<DMSMonitor> dms;
  try {
    dms = std::make_unique<DMSMonitor>(proto, weights, haar);
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }

  DMSHUD hud;
  cv::VideoCapture cap(0);
  if (!cap.isOpened()) {
    std::cerr << "Camera not opened\n";
    return 1;
  }

  const std::string win = "DMS demo (q or Esc = quit)";
  cv::Mat frame;
  while (true) {
    cap >> frame;
    if (frame.empty()) {
      break;
    }

    const DriverState st = dms->analyze(frame);
    cv::Mat canvas(480, 1280, CV_8UC3, cv::Scalar(28, 28, 32));
    hud.draw(canvas, st, frame);
    cv::imshow(win, canvas);
    const int k = cv::waitKey(1);
    if (k == 'q' || k == 'Q' || k == 27) {
      break;
    }
  }
  return 0;
}
