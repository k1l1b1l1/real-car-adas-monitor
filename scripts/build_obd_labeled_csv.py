"""
Строит CSV в формате задания (вариант Б) из data/dataset.csv:
speed_kmh, engine_rpm, throttle_pos, coolant_temp, fuel_level, intake_air_temp, label

Метки — эвристика по телеметрии (не разметка с автомобиля):
  1) Сначала проверяется AGGRESSIVE (любое из условий).
  2) Затем SLOW (все условия «спокойной» езды).
  3) Иначе NORMAL.

Пороги подобраны под компактный атмосферник (~1.2 л, ~84 л.с., ~1.2 т):
для такого авто «агрессия» проявляется при более низких ABS-счётчиках, чем на крупных моторах.
Пороги — в константах ниже.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

# --- Пути ---
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET = os.path.join(ROOT, "data", "dataset.csv")
OUTPUT = os.path.join(ROOT, "data", "obd_assignment.csv")
TARGET_ROWS = 5000

# --- Пороги классификации (Opel Corsa 1.2 A12XER, ~84 hp, ~1200 kg) ---
# Высокая скорость для этого класса — уже заметная нагрузка на мотор.
SPEED_AGGR_KMH = 100.0
# На 1.2 л обороты ~3800–4000 — уже «в тахометре выше спокойного диапазона».
RPM_AGGR = 3850.0
RPM_AGGR_MIN_SPEED = 12.0
# Глубокий ход дросселя на лёгком кузове даёт ощутимый рывок при меньшем %, чем на крупных авто.
THROTTLE_AGGR_PCT = 66.0
# Резкий разгон: при меньшей массе заметный скачок скорости при меньшем Δv/Δt.
ACCEL_AGGR_KMH_PER_S = 11.0
# «Прожим» в типичном городском коридоре скоростей: высокие RPM не на трассе.
RPM_URBAN_AGGR = 3650.0
SPEED_URBAN_AGGR_LOW = 18.0
SPEED_URBAN_AGGR_HIGH = 70.0

SPEED_SLOW_KMH = 42.0
THROTTLE_SLOW_PCT = 38.0
RPM_SLOW = 3200.0


def _parse_float(x: str) -> Optional[float]:
    if x is None:
        return None
    s = x.strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _parse_ts(s: str) -> Optional[datetime]:
    s = s.strip()
    if not s:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


@dataclass
class RowIn:
    segment_id: str
    ts: datetime
    speed: float
    rpm: float
    throttle: float
    coolant: Optional[float]
    fuel: Optional[float]
    intake: Optional[float]


def classify(
    speed: float,
    rpm: float,
    throttle: float,
    accel_kmh_per_s: Optional[float],
) -> str:
    if speed >= SPEED_AGGR_KMH:
        return "AGGRESSIVE"
    if rpm >= RPM_AGGR and speed > RPM_AGGR_MIN_SPEED:
        return "AGGRESSIVE"
    if throttle >= THROTTLE_AGGR_PCT:
        return "AGGRESSIVE"
    if accel_kmh_per_s is not None and accel_kmh_per_s >= ACCEL_AGGR_KMH_PER_S:
        return "AGGRESSIVE"
    if (
        rpm >= RPM_URBAN_AGGR
        and SPEED_URBAN_AGGR_LOW < speed < SPEED_URBAN_AGGR_HIGH
    ):
        return "AGGRESSIVE"

    if speed <= SPEED_SLOW_KMH and throttle <= THROTTLE_SLOW_PCT and rpm <= RPM_SLOW:
        return "SLOW"

    return "NORMAL"


def load_and_prepare() -> list[RowIn]:
    rows: list[RowIn] = []
    with open(DATASET, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            ts = _parse_ts(r.get("timestamp", ""))
            spd = _parse_float(r.get("SPEED", ""))
            rpm = _parse_float(r.get("RPM", ""))
            thr = _parse_float(r.get("THROTTLE_POS", ""))
            if ts is None or spd is None or rpm is None or thr is None:
                continue
            seg = (r.get("segment_id") or "").strip() or "0"
            rows.append(
                RowIn(
                    segment_id=seg,
                    ts=ts,
                    speed=spd,
                    rpm=rpm,
                    throttle=thr,
                    coolant=_parse_float(r.get("COOLANT_TEMP", "") or ""),
                    fuel=_parse_float(r.get("FUEL_LEVEL", "") or ""),
                    intake=_parse_float(r.get("INTAKE_TEMP", "") or ""),
                )
            )

    rows.sort(key=lambda x: (x.segment_id, x.ts))

    # Прямое заполнение пропусков внутри сегмента
    by_seg: dict[str, list[RowIn]] = {}
    for row in rows:
        by_seg.setdefault(row.segment_id, []).append(row)

    filled: list[RowIn] = []
    for seg, seg_rows in by_seg.items():
        last_c: Optional[float] = None
        last_f: Optional[float] = None
        last_i: Optional[float] = None
        for row in seg_rows:
            c = row.coolant if row.coolant is not None else last_c
            fu = row.fuel if row.fuel is not None else last_f
            it = row.intake if row.intake is not None else last_i
            if c is not None:
                last_c = c
            if fu is not None:
                last_f = fu
            if it is not None:
                last_i = it
            filled.append(
                RowIn(
                    segment_id=row.segment_id,
                    ts=row.ts,
                    speed=row.speed,
                    rpm=row.rpm,
                    throttle=row.throttle,
                    coolant=c,
                    fuel=fu,
                    intake=it,
                )
            )

    filled.sort(key=lambda x: (x.segment_id, x.ts))
    return filled


def assign_labels(rows: list[RowIn]) -> list[tuple[RowIn, str]]:
    out: list[tuple[RowIn, str]] = []
    prev: Optional[RowIn] = None
    for row in rows:
        accel: Optional[float] = None
        if prev is not None and prev.segment_id == row.segment_id:
            dt = (row.ts - prev.ts).total_seconds()
            if dt > 1e-3:
                accel = (row.speed - prev.speed) / dt
        label = classify(row.speed, row.rpm, row.throttle, accel)
        out.append((row, label))
        prev = row
    return out


def main() -> None:
    if not os.path.isfile(DATASET):
        raise SystemExit(f"Нет файла: {DATASET}")

    prepared = load_and_prepare()
    labeled = assign_labels(prepared)

    complete: list[tuple[RowIn, str]] = []
    for row, lab in labeled:
        if row.coolant is None or row.fuel is None or row.intake is None:
            continue
        complete.append((row, lab))

    if len(complete) < TARGET_ROWS:
        raise SystemExit(
            f"После фильтрации только {len(complete)} полных строк, нужно >= {TARGET_ROWS}. "
            "Ослабьте фильтр (например, разрешите импутацию топлива) или уменьшите TARGET_ROWS."
        )

    # Равномерная выборка по всему логу, если строк больше TARGET_ROWS
    step = max(1, len(complete) // TARGET_ROWS)
    sampled: list[tuple[RowIn, str]] = []
    for i in range(0, len(complete), step):
        sampled.append(complete[i])
        if len(sampled) >= TARGET_ROWS:
            break
    if len(sampled) > TARGET_ROWS:
        sampled = sampled[:TARGET_ROWS]

    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    header = [
        "speed_kmh",
        "engine_rpm",
        "throttle_pos",
        "coolant_temp",
        "fuel_level",
        "intake_air_temp",
        "label",
    ]
    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for row, lab in sampled:
            w.writerow(
                [
                    round(row.speed, 4),
                    round(row.rpm, 4),
                    round(row.throttle, 4),
                    round(row.coolant, 4),
                    round(row.fuel, 4),
                    round(row.intake, 4),
                    lab,
                ]
            )

    counts: dict[str, int] = {"SLOW": 0, "NORMAL": 0, "AGGRESSIVE": 0}
    for _, lab in sampled:
        counts[lab] = counts.get(lab, 0) + 1

    print(f"Записано строк: {len(sampled)} -> {OUTPUT}")
    print(f"Распределение меток: SLOW={counts['SLOW']} NORMAL={counts['NORMAL']} AGGRESSIVE={counts['AGGRESSIVE']}")


if __name__ == "__main__":
    main()
