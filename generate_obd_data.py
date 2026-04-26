"""
Точка входа по формулировке задания (вариант Б): генерирует CSV с 5000 строками.

Запуск: python generate_obd_data.py

Данные строятся из data/dataset.csv; см. scripts/build_obd_labeled_csv.py.
"""

import subprocess
import sys
from pathlib import Path


def main() -> None:
    script = Path(__file__).resolve().parent / "scripts" / "build_obd_labeled_csv.py"
    r = subprocess.run([sys.executable, str(script)], check=False)
    raise SystemExit(r.returncode)


if __name__ == "__main__":
    main()
