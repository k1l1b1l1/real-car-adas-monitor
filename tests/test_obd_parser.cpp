#include <filesystem>
#include <fstream>
#include <stdexcept>

#include <gtest/gtest.h>

#include "obd_parser.h"

namespace fs = std::filesystem;

TEST(OBDParser, LabelFromStringMapsSlowNormalAggressive) {
  EXPECT_EQ(OBDParser::labelFromString("SLOW"), 0);
  EXPECT_EQ(OBDParser::labelFromString("NORMAL"), 1);
  EXPECT_EQ(OBDParser::labelFromString("AGGRESSIVE"), 2);
  EXPECT_EQ(OBDParser::labelFromString("  NORMAL  "), 1);
}

TEST(OBDParser, LoadNonexistentFileReturnsMinusOne) {
  OBDParser parser;
  EXPECT_EQ(parser.load("___obd_no_such_file___.csv"), -1);
}

TEST(OBDParser, GetRecordThrowsOutOfRangeForInvalidIndex) {
  OBDParser empty_after_fail;
  EXPECT_EQ(empty_after_fail.load("___obd_no_such_file___.csv"), -1);
  EXPECT_THROW(static_cast<void>(empty_after_fail.getRecord(0)), std::out_of_range);
  EXPECT_THROW(static_cast<void>(empty_after_fail.getRecord(-1)), std::out_of_range);

  const fs::path tmp = fs::temp_directory_path() / "obd_parser_empty_body.csv";
  {
    std::ofstream out(tmp);
    ASSERT_TRUE(out);
    out << "speed_kmh,engine_rpm,throttle_pos,coolant_temp,fuel_level,intake_air_temp,label\n";
  }
  OBDParser no_rows;
  ASSERT_EQ(no_rows.load(tmp.string()), 0);
  EXPECT_THROW(static_cast<void>(no_rows.getRecord(0)), std::out_of_range);
  fs::remove(tmp);
}

TEST(OBDParser, ParsesValidCsvWrittenToTempFile) {
  const fs::path tmp = fs::temp_directory_path() / "obd_parser_valid.csv";
  {
    std::ofstream out(tmp);
    ASSERT_TRUE(out);
    out << "speed_kmh,engine_rpm,throttle_pos,coolant_temp,fuel_level,intake_air_temp,label\n";
    out << "10.5,2000,20,90,50,25,NORMAL\n";
    out << "0,800,0,85,100,10,SLOW\n";
  }

  OBDParser parser;
  ASSERT_EQ(parser.load(tmp.string()), 2);
  EXPECT_DOUBLE_EQ(parser.getRecord(0).speed_kmh, 10.5);
  EXPECT_DOUBLE_EQ(parser.getRecord(0).engine_rpm, 2000);
  EXPECT_EQ(parser.getRecord(0).label, 1);
  EXPECT_EQ(parser.getRecord(1).label, 0);

  fs::remove(tmp);
}

TEST(OBDParser, SkipsInvalidRowAndLoadsRemainingRows) {
  const fs::path tmp = fs::temp_directory_path() / "obd_parser_mixed.csv";
  {
    std::ofstream out(tmp);
    ASSERT_TRUE(out);
    out << "speed_kmh,engine_rpm,throttle_pos,coolant_temp,fuel_level,intake_air_temp,label\n";
    out << "x,y,z,1,2,3,AGGRESSIVE\n";
    out << "1,2,3,4,5,6,AGGRESSIVE\n";
  }

  OBDParser parser;
  ASSERT_EQ(parser.load(tmp.string()), 1);
  EXPECT_DOUBLE_EQ(parser.getRecord(0).speed_kmh, 1);
  EXPECT_EQ(parser.getRecord(0).label, 2);

  fs::remove(tmp);
}
