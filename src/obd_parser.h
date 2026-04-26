/**
 * @file obd_parser.h
 * @brief Загрузка CSV с телеметрией OBD и метками стиля вождения.
 */
#pragma once

#include <cstddef>
#include <string>
#include <vector>

/**
 * @brief Одна строка данных: 6 чисел с датчиков и метка 0, 1 или 2.
 */
struct OBDRecord {
  double speed_kmh{};
  double engine_rpm{};
  double throttle_pos{};
  double coolant_temp{};
  double fuel_level{};
  double intake_air_temp{};
  int label{};
};

/**
 * @brief Читает CSV с заголовком, каждая строка — одна запись.
 */
class OBDParser {
 public:
  OBDParser() = default;

  /** @brief Загрузить файл; вернуть число строк или -1 при ошибке. */
  int load(const std::string& path);

  /** @brief Взять запись по номеру; плохой номер — исключение. */
  const OBDRecord& getRecord(int index) const;

  [[nodiscard]] std::size_t recordCount() const noexcept;

  /** @brief Строка SLOW/NORMAL/AGGRESSIVE в число 0/1/2. */
  static int labelFromString(const std::string& s);

 private:
  std::vector<OBDRecord> records_;
};
