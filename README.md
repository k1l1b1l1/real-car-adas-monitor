# Real Car ADAS Monitor

Небольшая ADAS-демонстрация: телеметрия OBD из CSV, классификация стиля вождения (ONNX), мониторинг водителя по веб-камере (OpenCV DNN + Haar), приборная панель и HUD.

В текущей сборке итоговое окно приложения — **640×480**: сверху приборная панель, снизу DMS-оверлей с камерой.

## Стек

| Компонент        | Технология                          |
|------------------|-------------------------------------|
| Язык             | C++17                               |
| Сборка           | CMake                               |
| UI / видео       | OpenCV (core, imgproc, dnn, videoio)|
| ИИ (стиль)       | ONNX Runtime                        |
| Тесты            | Google Test                         |
| Документация API | Doxygen                             |

## Сборка (Windows, MSVC + OpenCV vc16)

```powershell
cd real-car-adas-monitor
mkdir build
cd build
cmake .. -G "Visual Studio 17 2022" -A x64 -DOpenCV_DIR=C:/opencv/opencv/build
cmake --build . --config Release
```

При необходимости: `-DONNXRUNTIME_ROOT=...` (см. `CMakeLists.txt`).

## Запуск

Из **корня** репозитория (чтобы находились `data/`, `models/` и т.д.):

**Главное приложение** (OBD-поток + камера + запись + лог):

```powershell
.\build\Release\RealCarMonitor.exe
```

Аргументы (опционально):  
`[csv] [onnx] [json] [deploy.prototxt] [caffemodel] [haarcascade_eye.xml] [camera_index]`  
Камера: восьмой аргумент или `REALCAR_CAMERA` (например `1`). На Windows перебираются индексы `0…7` и backend по умолчанию, затем DirectShow, затем MSMF. Без веб-камеры можно подставить файл: `set REALCAR_VIDEO=C:\path\demo.mp4`.

**Демо приборной панели:** `.\build\Release\DashboardDemo.exe`  
**Демо DMS:** `.\build\Release\DMSDemo.exe`  
**Тесты:** `ctest -C Release --test-dir build` или `.\build\Release\RunTests.exe` (рабочая директория — корень проекта).

**Проверка ONNX только по CSV** (без камеры): после пересборки CMake — `.\build\Release\OnnxCsvEval.exe` или с путями  
`.\build\Release\OnnxCsvEval.exe data\obd_assignment_carla.csv models\driver_classifier.onnx models\normalization_params.json 20`

Управление в `RealCarMonitor`: **Q** — выход, **SPACE** — пауза, **S** — скриншот в `output/`.

## Скриншот работы

Добавьте сюда скриншот окна `RealCarADAS integrated` после прогона (файл можно сохранить клавишей **S**).

## Типовые результаты (заполнить после эксперимента)

| Метрика              | Значение |
|----------------------|----------|
| Средний FPS          | —        |
| Точность ONNX (оценка) | —     |
| Алертов (всего)      | —        |

## Doxygen

```powershell
doxygen Doxyfile
```

Откройте `docs/doxygen/html/index.html`.

## Модели и данные

- `data/obd_assignment_carla.csv` — телеметрия по умолчанию для `RealCarMonitor` (можно передать другой CSV первым аргументом); также используется `data/obd_assignment.csv` при генерации через скрипты  
- `models/driver_classifier.onnx`, `models/normalization_params.json` — классификатор  
- Если при экспорте веса вынесены наружу, рядом с `models/driver_classifier.onnx` должен лежать **`driver_classifier.onnx.data`** (тот же каталог). Чтобы оставить один файл: `python scripts/merge_onnx_external_data.py models/driver_classifier.onnx -o driver_classifier_inline.onnx` (нужен `pip install onnx`), затем замените исходный `.onnx`.  
- `models/deploy.prototxt`, `res10_300x300_ssd_iter_140000.caffemodel`, `haarcascade_eye.xml` — DMS (если папки нет или файлы не скачаны: `powershell -ExecutionPolicy Bypass -File scripts/fetch_dms_models.ps1` из корня проекта)  

Запись: `output/result_situation2.mp4`, лог алертов: `output/dms_alerts.log`.
