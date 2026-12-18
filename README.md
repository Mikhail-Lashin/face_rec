# face_rec

Лёгкий встраиваемый модуль детекции, распознавания и трекинга лиц.

Работает поверх **OpenCV YuNet + SFace** и **NumPy**. Совместим с OpenCV `4.5.4` (`face_detection_yunet_2022mar.onnx`) и OpenCV `>= 4.8` (`face_detection_yunet_2023mar.onnx`).

## Структура

- `face_rec/` — импортируемая библиотека.
- `tools/` — автономные CLI-утилиты, не требующиеся при встраивании.
- `models/` — ONNX-веса YuNet и SFace.
- `data/` — галерея эталонов (`known/<Имя>/*.jpg`) и собранная база `faces_db.npz`.

## Подключение в другой репозиторий

### 1. Как `git submodule` (или `pip install -e`)

```bash
git submodule add <URL_РЕПОЗИТОРИЯ> external/face_rec
pip install -e ./external/face_rec          # или pip install -e "./external/face_rec[opencv]"
```

Если OpenCV уже установлен в системе, `pip install -e ./external/face_rec` не перезаписывает системный `cv2` (в зависимостях ядра только `numpy`). Либо можно просто добавить путь к `external/face_rec` в `sys.path`.

После подключения скачайте ONNX-веса в `models/` командой `python -m tools.download_models --all` (или передайте `auto_download=True` в `FaceRecConfig.create` при наличии интернета).

### 2. Использование `FaceEngine` в вашем цикле камеры

```python
from face_rec import FaceEngine, FaceRecConfig

engine = FaceEngine(FaceRecConfig.create(
    models_dir="external/face_rec/models",
    faces_db_path="path/to/faces_db.npz",
    hfov_deg=75.0,
))

# Внутри существующего цикла камеры/подписчика:
result = engine.process(frame_bgr, timestamp=t)
target = result.select_target(name="Neo")  # или name=None -> знакомый / ближайшее лицо
if target is not None:
    # Система координат (+X вперёд, +Y влево, +Z вверх): azimuth_rad > 0 влево, elevation_rad > 0 вверх
    print(target.identity, target.azimuth_rad, target.elevation_rad)
```

### 3. Drop-in адаптер под single-target детектор

```python
from face_rec import FaceRecConfig, SingleTargetAdapter

det = SingleTargetAdapter(
    config=FaceRecConfig.create(models_dir="...", faces_db_path="..."),
    target_name="Neo",
)
target_dict, mask = det.detect(frame_bgr)  # -> ({cx, cy, area, bbox, ...} | None, mask)
```

### 4. Опциональный HTTP MJPEG-дашборд для отладки

```python
from face_rec import WebDashboard

web = WebDashboard("0.0.0.0", 8000).start()
# внутри цикла:
web.push(frame_bgr, result)
# при завершении (в finally):
web.stop()
```

## Автономная подготовка моделей, базы и локальный тест

```bash
pip install -r requirements.txt

# Скачать ONNX-веса (с --all дополнительно скачает 2022mar для OpenCV 4.5.4)
python -m tools.download_models --all

# Собрать data/faces_db.npz из фото в data/known/<Имя>/*.jpg
python -m tools.enroll

# Локальный стенд (вебкамера или видеофайл) + веб-интерфейс http://127.0.0.1:8000
python -m tools.demo
python -m tools.demo --video path/to/video.mp4

# Тесты
python -m unittest discover -s tests -v
```
