#!/usr/bin/env python3
"""
Склеивает ONNX-модель с внешними весами (*.onnx + *.onnx.data) в один файл.

Нужно, если при экспорте PyTorch/ONNX веса вынесены в отдельный файл, а вы хотите
один driver_classifier.onnx без отдельного .data (удобно для деплоя).

Требование: pip install onnx

Пример:
  python scripts/merge_onnx_external_data.py driver_classifier.onnx -o driver_classifier_inline.onnx
  move /Y driver_classifier_inline.onnx driver_classifier.onnx
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "input",
        type=Path,
        help="Путь к .onnx (рядом должен лежать .onnx.data, если модель с external data)",
    )
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Куда записать (по умолчанию: <stem>_inline.onnx рядом с входом)",
    )
    args = p.parse_args()

    try:
        import onnx
    except ImportError:
        print("Установите пакет: pip install onnx", file=sys.stderr)
        return 1

    inp = args.input.resolve()
    if not inp.is_file():
        print(f"Не найден файл: {inp}", file=sys.stderr)
        return 1

    out = args.output.resolve() if args.output else inp.with_name(f"{inp.stem}_inline.onnx")

    try:
        model = onnx.load(str(inp), load_external_data=True)
    except Exception as e:
        print(f"Ошибка загрузки (есть ли .onnx.data рядом с моделью?): {e}", file=sys.stderr)
        return 1

    onnx.save(model, str(out))
    print(f"OK: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
