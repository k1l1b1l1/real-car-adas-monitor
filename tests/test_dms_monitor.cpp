#include <filesystem>

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include "dms_monitor.h"

namespace fs = std::filesystem;

TEST(DMSMonitor, InvalidModelPathsThrowRuntimeError) {
  EXPECT_THROW(
      DMSMonitor("___nonexistent___.prototxt", "___nonexistent___.caffemodel", "___nonexistent___.xml"),
      std::runtime_error);
}

TEST(DMSMonitor, AnalyzeEmptyFrameReturnsNoFace) {
  const fs::path proto = "models/deploy.prototxt";
  const fs::path caff = "models/res10_300x300_ssd_iter_140000.caffemodel";
  const fs::path haar = "models/haarcascade_eye.xml";
  if (!fs::exists(proto) || !fs::exists(caff) || !fs::exists(haar)) {
    GTEST_SKIP() << "DMS model files not in models/";
  }
  DMSMonitor mon(proto.string(), caff.string(), haar.string());
  cv::Mat empty;
  const DriverState s = mon.analyze(empty);
  EXPECT_FALSE(s.face_detected);
}

TEST(DMSMonitor, LoadsWhenModelFilesPresent) {
  const fs::path proto = "models/deploy.prototxt";
  const fs::path caff = "models/res10_300x300_ssd_iter_140000.caffemodel";
  const fs::path haar = "models/haarcascade_eye.xml";
  if (!fs::exists(proto) || !fs::exists(caff) || !fs::exists(haar)) {
    GTEST_SKIP() << "DMS model files not in models/";
  }
  EXPECT_NO_THROW(DMSMonitor(proto.string(), caff.string(), haar.string()));
}
