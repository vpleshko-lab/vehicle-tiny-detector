# Запуск підготовки даних і авторозмітки

Запускайте команди з кореня репозиторію. Для Python 3.12 встановіть залежності через `uv sync --locked`. Вхідні відео мають лежати в `data/raw/` під іменами A, B, C, D і eval з підтримуваним розширенням. Для авторозмітки підготуйте локальні файли ваг.

## Кадри

```bash
uv run python src/extract_frames.py
```

За замовчуванням A–C записуються в `data/train/` із цільовими 3 fps, D у `data/val/D/` із 5 fps, eval у `data/eval/eval/` із 10 fps. У кожній папці зберігаються JPEG та `index.csv` з часом кадру. Загальні метадані записуються в `data/video_meta.json`. Повторний запуск замінює JPEG для вибраних кліпів, тому перед ним звірте сумісність з наявними мітками.

## Порівняння моделей на D

```bash
uv run python src/autolabel.py --weights yolo11l.pt
uv run python src/autolabel.py --weights rtdetr-l.pt --model-type rtdetr
```

Результати з’являються в `data/preview/D/<model>/<run_id>/`. Кожен запуск створює `labels/`, `frame_counts.csv`, `summary.json` і до семи JPEG у `frames/`.

## Повна авторозмітка і зведення

```bash
for model in rtdetr-x rtdetr-l yolo11l yolo11x; do
    model_type=ultralytics
    case "$model" in rtdetr-*) model_type=rtdetr ;; esac
    uv run python src/autolabel.py --weights "$model.pt" --model-type "$model_type" \
        --only A B C D eval --labels-root data/labels/pseudo --conf 0.15 --keep-conf 0.25
done
```

Для окремого відео передайте каталоги конкретних прогонів через `--runs` у порядку RT-DETR-X, RT-DETR-L, YOLO11-L, YOLO11-X. Зведення очікує поріг збереження 0,25 у кожному `summary.json`.

```bash
uv run python src/merge_previews.py --video A --labels-root data/labels/pseudo \
    --runs path/to/rtdetr-x/run path/to/rtdetr-l/run path/to/yolo11l/run path/to/yolo11x/run
```

Повторіть для B, C, D і eval. Мітки окремих моделей лежать у `data/labels/pseudo/<split>/<video>/models/<model>/<run_id>/`, зведені мітки — у `data/labels/pseudo/<split>/<video>/merged-rtdetr-x-<run_id>/`. У режимі `--labels-root` JPEG для перегляду не створюються. Зведення додає `added_boxes.csv` із джерелами підтримки кожного доданого боксу. Рядки псевдоміток містять шість полів `class cx cy w h confidence` з нормалізованими координатами. Для стандартного тренувального формату YOLO після перевірки експортуйте п’ять полів без confidence.

## Ручна перевірка в Label Studio

```sh
uv run python src/review_labels.py prepare
uv run python src/label_studio_review.py tasks
export LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
export LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="$PWD/data"
export LABEL_STUDIO_SENTRY_DSN='' LABEL_STUDIO_FRONTEND_SENTRY_DSN=''
export LABEL_STUDIO_COLLECT_ANALYTICS=false LABEL_STUDIO_LATEST_VERSION_CHECK=false
uvx --python 3.12 label-studio==1.23.2 start \
  --data-dir data/labels/label_studio_state --internal-host 127.0.0.1 --no-browser
```

Відкрийте http://localhost:8080. Створіть проєкт для кожного кліпу,
вставте в налаштування розмітки вміст `data/labels/review/label_studio/labeling_config.xml`
і через **Import** завантажте відповідний `A.json`, `B.json`, `C.json`,
`D.json` або `eval.json` з того самого каталогу.

У кожному проєкті додайте **Settings → Cloud Storage → Add Source Storage
→ Local Files**. Укажіть абсолютний шлях до каталогу кадрів відповідного
кліпу під коренем репозиторію (`data/train/A`, `data/train/B`,
`data/train/C`, `data/val/D` або `data/eval/eval`). Збережіть
підключення. Label Studio потребує цього підключення, щоб віддавати
JPEG за шляхами з JSON. Синхронізація сховища створює завдання окремо,
тому після імпорту JSON її не запускайте.

Перший кадр eval містить уже виправлені бокси й статус повторного огляду
з попереднього сеансу.

Збережіть кожен переглянутий кадр через **Submit**, включно з порожніми.
Редагуйте межі наявного прямокутника, щоб зберегти його ID. Видалення
й створення нового прямокутника зараховуються як дві окремі дії.
Для сумнівних кадрів виберіть **Needs second pass**. Після повторного
огляду оновіть ту саму анотацію зі статусом **Second pass complete**.

Експортуйте проєкти у форматі **JSON** і збережіть файли під
`data/labels/review/label_studio/exports/`. Імпортуйте звідти лише
найсвіжіший експорт кожного кліпу.

```sh
uv run python src/label_studio_review.py import-reviews data/labels/review/label_studio/exports/*.json
uv run python src/review_labels.py status
uv run python src/review_labels.py export --eval-sample --output data/labels/verified_first150
```

Ця команда експортує всі перевірені кадри A–D і зафіксовану вибірку зі 150 кадрів eval. Каталог `data/labels/verified_first150/` використовують команди навчання та фінального оцінювання нижче.

## Локальний редактор OpenCV

```sh
uv run python src/review_labels.py prepare
uv run python src/review_labels.py status
uv run python src/review_labels.py review A
```

Повторіть перегляд для B, C, D і `eval`. Початковий оверлей побудовано з
зафіксованих міток ансамблю. Маніфест і копія YOLO зберігаються під
`data/labels/review/`. Підготовка звіряє файли з індексами й зведеннями.
Вона прибирає confidence і затискає до меж кадру відхилення до 0,000001,
спричинені округленням у псевдомітках.

- Правою кнопкою виберіть бокс. Перетягніть лівою, щоб перемалювати його,
  або натисніть `x`, щоб видалити. Для додавання скиньте вибір через `c`
  й перетягніть лівою кнопкою.
- `+` і `-` змінюють масштаб навколо курсора, `0` повертає повний кадр.
  `a` та `d` відкривають сусідні кадри. `b` перемикає поточний оверлей,
  початковий оверлей і зображення без боксів.
- `s` зберігає кадр як перевірений, навіть якщо всі бокси вже правильні
  або кадр порожній. `u` повертає останній збережений стан, `q` закриває
  вікно. Збережені кадри пропускаються під час вибору стартової позиції.
- Позначте сумнівні кадри клавішею `f` і збережіть їх. Для повторного
  огляду запустіть `review eval --recheck` і збережіть кожен знову після
  перевірки. `status` показує кількість кадрів, які чекають другого проходу.
  Використовуйте один сеанс редагування на кліп.

```sh
uv run python src/review_labels.py export
uv run python src/review_labels.py review eval --exported data/labels/verified
```

Експорт перевіряє статус усіх кадрів і повторний огляд позначених кадрів.
Він пише п'ятипольові YOLO-мітки в `data/labels/verified/labels/` та
`data/labels/verified/label_edits.csv`. Бокс зберігає ідентифікатор під
час перемальовування, тому зміна геометрії рахується як виправлення.
Огляньте оверлей експорту в режимі читання для кожного кліпу. Після
додаткових правок повторіть експорт.

Якщо точні дублікати прибрано з прогнозів до ручного перегляду, їхні
ID записуються в `data/labels/review/automatic_removals/<clip>.json`.
Для цих кадрів `boxes_before` у `label_edits.csv` означає кількість
боксів безпосередньо перед ручним переглядом. Вилучення з журналу
автоматичного очищення не входять до ручних `removed`. Для звірки
з оригінальними прогнозами використовуйте зафіксований маніфест і журнал.

## Навчання компактного детектора

```sh
uv sync --locked
uv run --locked python src/train_vehicle.py --prepare-only
uv run --locked python src/train_vehicle.py --name vehicle_baseline_mps
```

Скрипт звіряє кадри за індексами та перевіряє YOLO-мітки. Датасет
`data/vehicle_dataset/` включає A–C для train і D для val. Базова
конфігурація навчається з нуля протягом 20 епох, із розміром входу 640,
batch 8 і seed 42. Для навчання потрібен MPS із доступом до Metal.
Налаштування, метрики й ваги зберігаються в
`data/runs/vehicle_baseline_mps/` або в наступному каталозі з числовим суфіксом.

Порівняння глибини за однакового розміру входу 960 на MPS.

```sh
uv run --locked python src/train_vehicle.py --imgsz 960 --name vehicle_960_mps
uv run --locked python src/train_vehicle.py --imgsz 960 --depth 1.5 --name vehicle_960_depth15_mps
```

Діагностичний прогін на тих самих 12 кадрах для навчання й перевірки.
Скрипт рівномірно бере по чотири кадри з A, B і C, вимикає аугментації
та оновлює ваги після кожного батча.

```sh
uv run --locked python src/train_vehicle.py --overfit --imgsz 960 --epochs 80 --batch 4 --name vehicle_overfit_12_step_mps
```

Повний прогін A–C із перевіркою на D та оновленням ваг після кожного батча.

```sh
uv run --locked python src/train_vehicle.py --imgsz 960 --batch 8 --nbs 8 --name vehicle_960_step_mps
```

Довший прогін із достроковою зупинкою за результатом на D.

```sh
uv run --locked python src/train_vehicle.py --imgsz 960 --batch 16 --nbs 16 --epochs 125 --patience 25 --name vehicle_960_b16_e125_mps
```

## Фінальне оцінювання

Потрібні локальні ваги з 89-ї епохи, канонічний індекс eval, відповідні JPEG, еталонні мітки й метадані кліпу. Скрипт перевіряє хеш ваг і відповідність вибірки зафіксованим кадрам.

```bash
uv sync --locked
uv run python src/evaluate_vehicle.py \
  --weights data/runs/vehicle_960_b16_e125_mps/weights/best.pt \
  --frames data/eval/eval \
  --labels data/labels/verified_first150/labels/eval/eval \
  --metadata data/video_meta.json \
  --output data/runs/final_eval
```

Виходи — `metrics.json`, п'ять кадрів `overlay_*.jpg` і `demo.mp4`. Зелені бокси з підписом `GT` позначають еталон, помаранчеві — прогнози зі смугою дистанції та confidence. У відео кожен оцінений кадр тримається до часу наступного, щоб зберегти тривалість кліпу.
