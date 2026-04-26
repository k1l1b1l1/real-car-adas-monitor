#include "obd_parser.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {

std::string trim(std::string s) {
  const auto not_space = [](unsigned char c) { return !std::isspace(c); };
  s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_space));
  s.erase(std::find_if(s.rbegin(), s.rend(), not_space).base(), s.end());
  return s;
}

std::vector<std::string> splitCsvLine(const std::string& line) {
  std::vector<std::string> parts;
  std::string cur;
  for (char ch : line) {
    if (ch == ',') {
      parts.push_back(cur);
      cur.clear();
    } else {
      cur += ch;
    }
  }
  parts.push_back(cur);
  return parts;
}

}

int OBDParser::labelFromString(const std::string& s) {
  const std::string t = trim(s);
  if (t == "SLOW") return 0;
  if (t == "NORMAL") return 1;
  if (t == "AGGRESSIVE") return 2;
  throw std::invalid_argument("OBDParser::labelFromString: unknown label");
}

std::size_t OBDParser::recordCount() const noexcept {
  return records_.size();
}

int OBDParser::load(const std::string& path) {
  records_.clear();
  std::ifstream in(path);
  if (!in) {
    return -1;
  }

  std::string header;
  if (!std::getline(in, header)) {
    return -1;
  }

  std::string line;
  int line_no = 1;
  while (std::getline(in, line)) {
    ++line_no;
    if (trim(line).empty()) {
      continue;
    }

    const std::vector<std::string> fields = splitCsvLine(line);
    if (fields.size() != 7) {
      std::cerr << "Warning: line " << line_no << " skipped (expected 7 fields, got "
                << fields.size() << ").\n";
      continue;
    }

    try {
      OBDRecord r;
      r.speed_kmh = std::stod(trim(fields[0]));
      r.engine_rpm = std::stod(trim(fields[1]));
      r.throttle_pos = std::stod(trim(fields[2]));
      r.coolant_temp = std::stod(trim(fields[3]));
      r.fuel_level = std::stod(trim(fields[4]));
      r.intake_air_temp = std::stod(trim(fields[5]));
      r.label = labelFromString(fields[6]);
      records_.push_back(r);
    } catch (const std::exception&) {
      std::cerr << "Warning: line " << line_no
                << " skipped (invalid numbers or label).\n";
    }
  }

  return static_cast<int>(records_.size());
}

const OBDRecord& OBDParser::getRecord(int index) const {
  if (index < 0 || static_cast<std::size_t>(index) >= records_.size()) {
    throw std::out_of_range("OBDParser::getRecord");
  }
  return records_[static_cast<std::size_t>(index)];
}
