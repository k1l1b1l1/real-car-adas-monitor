#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include "dashboard.h"

int main() {
  cv::Mat frame(480, 1280, CV_8UC3, cv::Scalar(50, 50, 55));
  Dashboard dash;

  DashboardInputs test{};
  test.speed_kmh = 95;
  test.rpm = 5200;
  test.coolant_temp = 105;
  test.fuel_level = 12;
  test.throttle_pos = 72;
  test.driving_label = 2;

  dash.draw(frame, test);
  cv::imshow("Dashboard demo (left 640x480 panel)", frame);
  cv::waitKey(0);
  return 0;
}
