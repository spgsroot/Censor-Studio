# Censor Studio

[English](README.md) · **Русский** · [Windows x64](https://github.com/spgsroot/Censor-Studio/releases/latest/download/Censor-Studio-win64.zip) · [Linux x64](https://github.com/spgsroot/Censor-Studio/releases/latest/download/Censor-Studio-linux-x64.tar.gz) · [macOS arm64](https://github.com/spgsroot/Censor-Studio/releases/latest/download/Censor-Studio-macos-arm64.tar.gz) · [Релизы и SHA-256](https://github.com/spgsroot/Censor-Studio/releases/latest)

Censor Studio находит чёрные и белые полосы и мозаику, показывает маску и заполняет выбранные области с помощью локальной модели. Модель создаёт правдоподобное изображение, а не восстанавливает скрытые исходные пиксели.

| [Оригинал · 1.png](docs/images/1.png) | [Маска поверх](docs/images/overlay.png) | [Результат Qwen](docs/images/result.png) |
|:---:|:---:|:---:|
| ![Банан с чёрными полосами](docs/images/1.png) | ![Красным отмечены области обработки](docs/images/overlay.png) | ![Результат локальной генерации](docs/images/result.png) |

Проект основан на [spgsroot/koharu](https://github.com/spgsroot/koharu) и [koharu-rs/koharu](https://github.com/koharu-rs/koharu). Доступны:

- **GPUI desktop-приложение** (`censor-studio.exe`) — `https://gpui.rs`;
- **CLI** (`censor.exe`) — детект, inpainting, планирование окон, MCP-сервер;
- **MCP-сервер** (stdio и Streamable HTTP) — все функции доступны агенту;
- **хуки** — внешние команды на события (`detection.finished`, `inpaint.finished` и др.).

## Быстрый запуск (Linux x64 и macOS arm64)

Скачайте свой `.tar.gz` по ссылке вверху, проверьте SHA-256 и распакуйте архив. Откройте терминал в папке `Censor-Studio`: `./censor-studio` запускает GUI, `./censor status --json` проверяет окружение, `./censor mcp` запускает MCP по stdio. Для детекции выберите **Медиа → Файлы → Детекция**. В примерах для Windows заменяйте `censor.exe` на `./censor`.

- **Linux**: сборка на Ubuntu 24.04 с X11 и Wayland. Для GUI нужны графическая сессия, XKB, fontconfig, драйвер Vulkan или OpenGL, для файловых диалогов — desktop portal. Если в Ubuntu не найдена библиотека `libxkbcommon-x11.so.0`, установите пакет `libxkbcommon-x11-0`.
- **Mac**: только Apple Silicon. В архиве исполняемые файлы, а не пакет `.app` с проверкой Apple (notarization). macOS может запросить разрешение в разделе «Конфиденциальность и безопасность». Разрешайте запуск только после проверки загрузки.
- В обе сборки входят встроенная детекция и LaMa Manga. Оставьте `models/` и `runtime/` рядом с программой. Интернет, Python и Torch для запуска не нужны. Нативный Qwen в эти сборки не входит. Для внешней модели доступны `comfyui` и `command`.

## Быстрый запуск для пользователя (Windows x64)

1. Распакуйте **весь** `Censor-Studio-win64.zip` в обычную папку, запустите `censor-studio.exe`. Устанавливать Koharu, Python, Rust или ComfyUI не нужно. По умолчанию интерфейс английский. Нажмите **Русский** справа от вкладок, чтобы сразу сменить язык. Обратно — **English**. Выбор сохраняется в `%APPDATA%\censor-studio\language.txt`.
2. Откройте **Медиа**, добавьте изображения и запустите детекцию. Проверьте маску и нажмите **Inpaint**. По умолчанию LaMa Manga заполняет выделение по окружению, без промптов и загрузок. Если у вас уже выбран другой движок, для переключения нажмите **Модели → Выбрать LaMa**.
3. Для работы по промпту можно установить Qwen через **Модели → Скачать и выбрать**. Нужны NVIDIA с драйвером CUDA 13 и до **12,01 ГБ** на NTFS. Программа проверит видеокарту, диск, пять файлов и загрузку модели в память. Папка по умолчанию: `%LOCALAPPDATA%\censor-studio\models\qwen-2.1`. [Лицензия Qwen](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE) без отдельного разрешения допускает только исследования и оценку.

**Уже скачали GGUF?** Нажмите **Выбрать GGUF…**, укажите основной `qwen-image-2.1-step90000-*.gguf` (ChatR Labs Omni) и подтвердите выбор. Это не универсальный загрузчик GGUF. Приложение ищет совместимые LoRA, VAE, Qwen3-VL и mmproj рядом, в том числе в подпапке `vae`, в установленных моделях и в кэше Koharu. Если есть только основной файл, остальные занимают до 7,54 ГБ. Полностью настроенный native и другие выбранные бэкенды сразу открывают «Медиа».

**Детекция** полос и мозаики работает сразу. В публичный архив не входят веса Er0mangaSeg. Если у вас есть [совместимый экспорт](docs/releasing.md), откройте **Модели → Выбрать детектор ONNX…**. Программа выполнит пробный запуск на CPU и сохранит выбор только после успеха. Загружайте только файлы из доверенного источника.

**Загрузки** начинаются только по кнопке. Можно остановить и продолжить, выбрав ту же папку. Для стандартного комплекта проверяются размер и SHA-256 по фиксированным ревизиям Hugging Face (`crates/censor-core/src/model_pack.rs`); у альтернативной локальной квантизации проверяются имя, заголовок и минимальный размер, но не SHA-256. Существующие файлы не перезаписываются. Выбор сохраняется в `%APPDATA%\censor-studio\config.json` после проверки. Если модель перенесли, выберите её повторно.

## Как обрабатывается страница

Если результат уже есть, [скилл Pi](skills/censor-studio/SKILL.md) **сразу переходит к проверке**. Для нового результата он сначала проверяет маску. На схеме показан обычный режим и дополнительная ветка исправления по запросу. При прямом запуске из GUI или CLI повторная генерация может заменить готовый файл.

```mermaid
flowchart TD
    Source["Импорт исходника"] --> Exists{"Уже есть результат?"}
    Exists -->|Да| QA{"Эту версию уже одобрили с теми же проверками?"}
    Exists -->|Нет| Detect["Прочитать разметку или найти полосы и мозаику"]
    Detect --> Mask["Проверить наложение и уточнить контуры"]
    Mask --> Plan{"Маска одобрена и есть окна?"}
    Plan -->|Нет| Skip["Пропустить и указать причину"]
    Plan -->|Да| Generate["Запустить Inpaint от исходника и сохранить"]
    Generate --> QA
    QA -->|Да| Report
    QA -->|Нет| Visual["Изучить находки, сравнить 1:1 и записать вердикт"]
    Visual --> Repair{"Дефект подтверждён и есть запрос на правку?"}
    Repair -->|Нет| Report["Сообщить вердикт без перезаписи"]
    Repair -->|Да| Backup["Проверить резервную копию до правок"]
    Backup -->|Копия есть| Candidate["Уточнить маску или настройки и повторить Inpaint"]
    Candidate --> Compare["Повторить проверку и сравнить обе версии"]
    Backup -->|Ошибка| Stop["Остановиться и сообщить об ошибке"]
```

**Какие пиксели изменятся?** Детектор предлагает области. Из включённых регионов и ручных контуров приложение собирает **фактическую маску**. Локальная Qwen перерисовывает окно с окружением по исходнику, а Censor Studio переносит изменения только под маской назначенных этому окну регионов. Уже сохранённый файл проверяется отдельно. [Пример проверки 2×2 с видимым сдвигом](docs/artifact-qa.md#worked-example-a-shifted-strip).

## Работа через Pi: достаточно указать папку

После настройки GUI открывать не нужно. Введите в Pi:

```text
/skill:censor-studio C:\Изображения\Глава 01
```

Укажите один файл или папку с исходниками. Агент обходит вложенные папки и учитывает сохранённые правки. Режим указывается **перед путём**, например `/skill:censor-studio проверка результатов C:\Изображения\Глава 01`.

| Инструкция | Что сделает Pi |
|---|---|
| Только путь | Создаст недостающие результаты, затем проверит и новые, и готовые файлы. |
| `только детекция` | Найдёт области на новых страницах и сохранит разметку без генерации. |
| `проверка масок` | Проверит маски без внесения правок. |
| `проверка результатов` | Сравнит готовые файлы с исходниками, отдельно отметит отсутствующие. Может создать временные PNG для сравнения. |
| `проверка результатов, строго только чтение` | Без записи файлов, хуков, временных вырезок и запуска нейросетей. Только математическая и визуальная проверка. |
| `автоисправление` | При подтверждённом дефекте сохранит предыдущую версию, создаст новый вариант и сравнит оба. Новый вариант может заменить текущий файл. На восстановление старого нужно отдельное разрешение. |

**Первичная установка для Pi с `pi-mcp-adapter`.** Из корня проекта или распакованного архива скопируйте [скилл](skills/censor-studio/SKILL.md) в пользовательскую папку:

```powershell
$skills = "$HOME\.agents\skills"
New-Item -ItemType Directory -Force $skills | Out-Null
Copy-Item -Recurse -Force .\skills\censor-studio $skills
```

Добавьте запись `censor-studio` из [раздела MCP](#mcp) в `mcpServers` файла `%USERPROFILE%\.pi\agent\mcp-adapter.json`, сохранив другие серверы. Укажите абсолютный путь к **`censor.exe`**, а не к `censor-studio.exe`. Перезапустите Pi. Команда `/mcp-adapter reconnect censor-studio` должна показать **43 инструмента и 7 ресурсов**. После правок только скилла достаточно `/reload`. Сервер stdio хранит собственный список файлов в памяти, не делит его с GUI и перечитывает настройки после переподключения.

## Пример на `1.png`

Скопируйте [образец](docs/images/1.png) в отдельную папку, например `C:\Images\Banana`. Не запускайте обработку всей `docs/images`: там также лежат скриншоты. В Pi вызовите `/skill:censor-studio C:\Images\Banana` или выполните следующие шаги в GUI.

1. **Файлы… → 1.png → Детекция → Маска поверх**. На изображении 424 × 626 модель Torch вместе с эвристиками нашла одну группу `black_bar`: начало `(109, 23)`, размер `267 × 455`. Изменяется область под маской, а не весь прямоугольник.

![Проверка маски в русском интерфейсе](docs/images/overlay-ru.png)

2. Выберите регион справа, установите `seed = 42`, вставьте промпт ниже и нажмите **Применить**:

> Remove all black strips and the black triangle. Restore a single continuous curved ripe yellow banana with natural peel texture on a pure white background. Keep the existing lighting and silhouette.

3. Нажмите **Inpaint**. В примере Qwen-Image 2.1 Omni обработал одно окно. Вкладка **Результат** показывает `1_decensored.png`. Сравните с **Оригиналом**. Рядом сохраняются `1.png.censor.json`, `1.png.censor-mask.png` и `1.png.censor-overlay.png`. Повторный запуск в GUI или CLI может заменить прежний результат.

![Результат обработки в русском интерфейсе](docs/images/result-ru.png)

## Что внутри

### NVIDIA CUDA (Windows и Linux x64)

В **Настройки → Детектор и LaMa** режим `auto` сначала пробует CUDA для LaMa Manga и ONNX-детектора. Нужен драйвер с поддержкой CUDA 13 и видеокарта NVIDIA поколения Turing или новее. Библиотеки CUDA и cuDNN входят в архив. Устанавливать CUDA Toolkit не нужно. `cuda:1` выбирает вторую карту, `cpu` отключает ускорение. Встроенные алгоритмы детекции работают на CPU.

### Apple Silicon (macOS ARM64)

В нативной сборке для процессоров Apple серии M режим `auto` сначала пробует Core ML. macOS распределяет поддерживаемые операции между GPU, Neural Engine и CPU. Если ускоритель не запустился или не справился с вычислением, приложение повторяет обработку на CPU. Для принудительного запуска на CPU используйте `./censor inpaint page.png --device cpu --json`. Поле `onnx_provider` показывает, какой движок выполнил Inpaint.

### Детектор цензуры (`crates/censor-core/src/eromanga_seg`)

Детектор сочетает необязательную нейросеть из форка Koharu и геометрические проверки, которые работают и без Torch:

- **Er0mangaSeg** — нейросетевая сегментация (`crates/koharu-ml/src/eromanga_seg.rs` в форке):
  модель TorchScript `eromanga-seg` (`2f1d5210459c751ed716b4887be906dffbb4f034`), вход 1024×1024, softmax по классам, апскейл до страницы, порог `threshold`, уровни SUPPORTED/CONFIDENT.
- **Детектор мозаики** — порт `comfyui-fast-mosaic-detector` (MIT, Takahiro Yano) + собственная проверка плоских плиток:
  Детектор ищет сетки разного размера на странице и в отдельных фрагментах. Он сверяет границы плиток по обеим осям. Для слабоконтрастной мозаики есть дополнительная проверка: каждая плитка должна быть однотонной, а за всеми четырьмя краями должна продолжаться фактура рисунка. На плавном градиенте такая мозаика может остаться незамеченной.
- **Чёрные полосы**: встроенный детектор ищет в том числе пересекающиеся штрихи и полосы у края страницы. Для сплошной чёрной заливки он проверяет резкость границ и фактуру вокруг штриха. Проверьте маску на участках с густой тушью.
- **Полупрозрачные тёмные полосы** — `eromanga_seg/dark_bars.rs`: эвристика для стопок из ≥3 серых/полупрозрачных полос, которые не ловит Er0mangaSeg; проверяет параллельные края, затемнение внутри относительно соседних полос и выравнивание стопки.
- **Белые полосы**: детектор ищет группы от трёх параллельных штрихов. У сплошных белых полос на исходном масштабе маска повторяет контур без отступа. Для менее чётких штрихов детектор проверяет 36 направлений и может добавить узкое поле по краям. Одиночные полосы и просветы на белой бумаге проверяйте вручную.
- **Пост-обработка**: `mask_grow` (дилатация L∞), `mask_blur` (гауссово размытие), фильтр `min_region_area`, слияние регионов через `merge_gap`. По умолчанию включена **«Адаптивная маска»**: полосы и сплошные прямоугольные маски мозаики сохраняют контур детектора без расширения и размытия. Для мозаики сложной формы отступ зависит от короткой стороны рамки, а заданные значения служат верхними пределами. Для фиксированного отступа отключите переключатель в настройках или передайте `--adaptive-mask false`.
- **Типы регионов**: `mosaic`, `black_bar`, `white_bar`, `manual`. Повторный детект сохраняет `manual`. У автоматических регионов с тем же типом и точным совпадением рамки сохраняются ID, включение, подпись, промпт и настройки. Если рамка или тип изменились, правки не переносятся.
- Для тёмных полос учитывается реальная ширина штриха без пропусков между линиями. Детектор проверяет соединённые V-образные окончания и не закрашивает просвет между ними.
- **Повторный обход папки** пропускает `*.censor-mask.png`, `*.censor-overlay.png`, результаты с суффиксом `_decensored` или заданным в настройках, а также вложенную папку экспорта. Если имя исходника совпадает с шаблоном, откройте файл явно. При `detection.enabled=false` детект возвращает ошибку, не стирая разметку.

### Логика inpainting в стиле Koharu + Qwen-Image 2.1

Из апстрима (ветка origin) перенесены принципы inpainting-окон:

- `plan.rs` — планирование окон: контекст 256 px, слияние регионов в пределах панели до ~1 MP, ограничение по стороне/площади, `window_max_pixels`, `window_context`, `merge_windows`.
- `inpaint.rs` — для каждого окна:
  - кроп окна с контекстом, маска только своих регионов;
  - `lama` (по умолчанию) использует [веса LaMa Manga из Koharu](https://huggingface.co/mayocream/lama-manga). Censor Studio формирует собственные окна и обрабатывает их при 512 × 512. Мелкие детали проверяйте в масштабе 1:1;
  - `native` запускает Qwen-Image 2.1 через `stable-diffusion.cpp`. Поддерживает промпты, `steps`, `cfg`, `seed`, `denoise`, `output_resolution`, `vae_tile`, `lora_scale`, `device`, `int8`, `mmap`;
  - бэкенд `fill` (заполнение ближайшим цветом + сглаживание) — быстрый локальный превью-режим;
  - бэкенд `comfyui` — загрузка image/mask в ComfyUI, рендер workflow (по умолчанию `assets/qwen_inpaint_workflow.json`), опрос `/history`, скачивание результата;
  - бэкенд `command` — вызов внешнего скрипта с плейсхолдерами (можно подключить локальный `diffusers`/`DiffSynth`/свой раннер Qwen-Image 2.1);
  - выравнивание результата (аффинное выравнивание по краям окна + tone-matching) и вставка только под маску.
- **Qwen-Image 2.1**: `model` (по умолчанию `Qwen-Image-2.1-Turbo`), `steps=8`, `true_cfg_scale=1.0`, `denoise`, `seed` (-1 = случайный), `output_resolution=1024`, `negative_prompt`.
- **Кастомные промпты**: глобальный `qwen.prompt`, промпты по типам регионов `qwen.prompts` (mosaic/black_bar/white_bar), и индивидуальный `prompt`/`negative_prompt`/`settings` у каждого региона.
- **Плейсхолдеры шаблонов**: `{name}` и `{{name}}` — `prompt`, `negative_prompt`, `steps`, `cfg`, `true_cfg_scale`, `denoise`, `seed`, `width`, `height`, `target_width`, `target_height`, `window_x`, `window_y`, `window_width`, `window_height`, `bbox`, `window_index`, `window_count`, `region_id`, `region_ids`, `kind`, `media_id`, `media_path`, `full_width`, `full_height`, `merged`, `model`, `output_resolution`, `image`, `mask`, `model_file`, `clip_file`, `vae_file`.

### Контроль артефактов и история

**Перед генерацией.** Для одной полосы задайте рамку с запасом, нажмите **Уточнить полосу в рамке** → **Применить** и проверьте **Маску поверх**. Без единственной надёжной подсказки форма не меняется. В поле **Полигон** можно указать абсолютные координаты, например `[[20,20],[60,20],[20,60]]`. Рамка вычисляется по вершинам. Пустое поле возвращает прямоугольник. **Маска** и **Маска поверх** учитывают включённые регионы, а `*.censor-mask.png` не содержит ручных правок. Вставка учитывает силу маски 0–255. Выравнивание и подбор тона исключают активные области.

**После сохранения.** Нажмите **Проверка**. Сверху в сетке 2×2 — исходник и маска, снизу — результат и подозрительные места. Сама проверка не изменяет исходник и результат.

| Метки | Что проверить |
|---|---|
| Красные — математические проверки | Швы, сдвиги, изменения за пределами маски, остатки тёмных и белых полос, сохранившаяся сетка мозаики. Работают без Python. |
| Оранжевые — HADM-L/G | Локальные и общие деформации фигуры. При проверке в GUI или MCP установленные модели выбираются автоматически для непустой маски. |
| Голубые — PAL/VST | Дополнительные сигналы при явном выборе этих моделей через CLI или MCP. |

Для автоматического выбора HADM в CLI нужен `--detectors auto`. Автовыбор отключается через `CENSOR_QA_AUTO=0` или `detectors:[]` в MCP. Веса для проверки не скачиваются автоматически. **Нулевой балл не гарантирует качество.** Сравните края и содержимое каждой области с оригиналом в масштабе 1:1. Отдельно отметьте дефекты и участки, которые не удалось проверить.

**Ручная маска.** В GUI новый регион по умолчанию выключен. Выделяйте каждую полосу отдельно, не заполняйте промежутки или весь объект под полосами. Проверьте наложение и `preview_plan`: `mask_check.blocked_at` указывает на подозрительное сплошное перекрытие деталей, при котором генерация блокируется. Значение `null` не заменяет визуальную проверку. Объединение окон не должно означать объединение масок в сплошной прямоугольник.

**Перед исправлением.** Найдите предыдущую версию через `list_results` или вызовите `snapshot_result` до изменения старой разметки. Без резервной копии остановитесь. После правок проверьте маску и `preview_plan`, затем сравните обе версии через `compare_results` и визуально. Для отката используйте `restore_result`, а не копирование одной картинки. Снимки в `.censor-versions` рядом с результатом содержат приватные данные и не очищаются автоматически. [Настройка, примеры запросов и сравнение детекторов](docs/artifact-qa.md).

**Как продолжить проверку папки после перезапуска Pi**

Локальные правки без генерации: `sharpen_result` повышает резкость в выбранной области, `import_result_candidate` принимает готовую копию. Оба инструмента создают отдельные версии, не заменяя текущий файл. Нужна проверенная история PNG/WebP. Даже отличие в одном канале на единицу вне маски отклоняется. [Примеры и ограничения](docs/artifact-qa.md#verified-candidates).

1. Импортируйте нужные страницы. `audit_results` принимает от 1 до 64 явных `media_ids`. В режиме `status` он только читает журнал, в `run` проверяет недостающие версии. `refresh` сбрасывает предыдущий вердикт и запускает проверку заново. Не используйте его для обычного продолжения.
2. Для `needs_review` откройте листы `render_review_sheet`: в каждой строке показаны только увеличенные области обработки с полями до и после в масштабе 1:1 (слева исходник, справа результат). Просмотрите все листы. Для подробной диагностики используйте `render_comparison`. Отношение резкости и непрерывность контуров в `math.detail` помогают заметить размытие, но не заменяют просмотр.
3. Скопируйте поля `rows[].record_args` для нужной версии в `record_review`, добавьте `verdict`, `visual_checked` и `note`. Смена версии или набора проверок не переносит одобрение. `rank_results` сортирует 2–8 вариантов, но не подменяет результат. Если в `status.capabilities` есть `review_report`, используйте `audit_results` с `mode:"report"` для итоговой сводки без повторной проверки.
4. Когда `ready_to_report:true`, сообщите итоги по выбранным ID, включая ошибки и непроверенные страницы. Только `all_passed:true` означает, что все выбранные результаты одобрены. Проверьте, что охвачены все страницы импорта.

Журнал отчётов и заметок хранится в `%LOCALAPPDATA%\censor-studio\reviews`, отдельно от изображений. При строгом запрете записи используйте только `status` и `inspect_artifacts` с `detectors:[]`. [Примеры запросов и правила повторной проверки](docs/artifact-qa.md#resumable-folder-review).

### Медиа

- Поддержка файлов и папок: `png, jpg, jpeg, jpe, jfif, webp, gif, bmp, tif, tiff, tga, ico, pnm`.
- Рекурсивный обход папок, групповой детект/инпейнт.
- Для изображения рядом сохраняются:
  - `<name>.censor.json` — сайдкар с регионами и настройками;
  - `<name>.censor-mask.png` — итоговая маска (чёрно-белая);
  - `<name>.censor-overlay.png` — красная подсветка при `save_overlay`.
- Результат inpainting: `<name>_decensored.<ext>` (суффикс/формат/папка настраиваются). `auto` сохраняет полное разрешение без потерь при кодировании: WebP для исходных WebP, PNG для остальных, включая JPEG. Старые результаты JPEG по-прежнему распознаются. Явный JPEG даже при качестве 100 (по умолчанию в новых настройках) остаётся форматом с потерями. Экспорт копирует готовые файлы без перекодирования, пропускает идентичные и добавляет номер при конфликте.

### Дополнительные ресурсы и совместимость с Koharu

Portable использует собственную папку `runtime` рядом с EXE. Для ручной установки или повторного использования кэша Koharu доступны следующие пути:

- Torch runtime: `packages\torch\v2.13.0.3\cuda\koharu-torch.dll` (+ `torch_*.dll`, `c10*.dll`, CUDA DLL из `packages\cuda\...`). Переопределение: `CENSOR_TORCH_DIR`. Загрузчик сам предзагружает зависимости (torch + CUDA DLL) по полным путям, поэтому DLL не обязаны лежать в `PATH`.
- Модель: `packages\eromanga-seg\2f1d5210459c751ed716b4887be906dffbb4f034\model.pt`. Переопределение: `CENSOR_EROMANGA_MODEL`.
- Путь в настройках имеет приоритет перед `CENSOR_EROMANGA_MODEL`, затем проверяется `models/eromanga-seg/model.onnx` рядом с программой и кэш Koharu. При отсутствии модели встроенная детекция работает без предупреждения. Ошибка явно указанного пути или загрузки модели сопровождается предупреждением.
- Нативный Qwen: `stable-diffusion.dll` из `%LOCALAPPDATA%\koharu\store\diffusion\<release>\x86_64-pc-windows-msvc-cuda\stable-diffusion.dll` (переопределение `CENSOR_DIFFUSION_DLL`). C++ SDK собирать не нужно.
- Qwen-ассеты: `%LOCALAPPDATA%\koharu\store\huggingface\models` — репозитории `chatrlabs--Qwen-Image-2.1-Uncensored-Omni-Quantized` (`qwen-image-2.1-step90000-Q4_K_M.gguf`), `chatrlabs--Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1` (`chatrlabs-omni-turbo-8step-fp32.safetensors`), `Comfy-Org--Qwen-Image-2.1` (`vae/qwen_image_2.1_vae_bf16.safetensors`), `Qwen--Qwen3-VL-8B-Instruct-GGUF` (`Qwen3VL-8B-Instruct-Q4_K_M.gguf` + `mmproj-Qwen3VL-8B-Instruct-F16.gguf`). Переопределение путями — ключи `qwen.comfyui_extra` (`transformer`, `lora`, `vae`, `text_encoder`, `vision`, `models_root`, `device`, `int8`, `mmap`, `vae_tile`, `lora_scale`) или переменные `CENSOR_QWEN_MODEL/LORA/VAE/TEXT_ENCODER/VISION/MODELS_ROOT/DEVICE`.

## Сборка для разработчиков

Требования (Windows, MSVC toolchain):

- Rust **nightly** (проверено на `nightly-2026-10-06`, rustc 1.101): GPUI 0.3 использует нестабильный `std::mem::drop_guard`.
- LLVM/clang для `bindgen` (`koharu-torch-sys`): задайте `LIBCLANG_PATH` (например `C:\Program Files\LLVM\bin`) и добавьте его в `PATH`.
- Вендоренные крейты `vendor/koharu-torch`, `vendor/koharu-torch-sys`, `vendor/koharu-bindgen` и патч `vendor/gpui-macros` уже включены в workspace.

```powershell
$env:LIBCLANG_PATH = "C:\Program Files\LLVM\bin"
$env:PATH = "C:\Program Files\LLVM\bin;$env:PATH"

cargo +nightly-2026-10-06 build --release -p censor-app   # -> target\release\censor-studio.exe
cargo +nightly-2026-10-06 build --release -p censor-cli   # -> target\release\censor.exe
cargo +nightly-2026-10-06 test -p censor-core
```

> Примечание: `gpui-macros 0.3.0` использует `trim_prefix_suffix`; для стабильного 1.99 применён локальный патч, но GPUI всё равно требует nightly из-за `drop_guard`.

### Упаковка portable для Windows

[GitHub Actions](https://github.com/spgsroot/Censor-Studio/actions/workflows/release.yml) сверяет тег `vX.Y.Z` с `Cargo.toml`, собирает и проверяет GUI и CLI на трёх ОС и публикует три архива с отдельными SHA-256 после успеха всех сборок. Ручной запуск ничего не публикует. [Инструкция для выпуска релиза](https://github.com/spgsroot/Censor-Studio/blob/main/docs/releasing.md).

На машине сборщика установите зависимости экспортёра: `python -m pip install numpy==2.5.3 onnx==1.22.0 safetensors==0.8.0`. После release-сборки запустите `python scripts/package_windows.py` из корня проекта. Команда создаёт `target/portable/Censor-Studio-win64.zip` и распакованную копию рядом. Скрипт проверяет контрольные суммы, собирает граф LaMa Manga и запускает детекцию и Inpaint из архива. Настройки и пользовательские модели в публичный архив не попадают.

По умолчанию используются Microsoft Visual Studio `VC/Redist`, Koharu `master-1236-da52b0f` и проверенные библиотеки CUDA из `--onnx-cache`. Можно указать доверенные папки через `--crt` и `--diffusion`. До публичного распространения проверьте условия и комплект уведомлений для сторонних библиотек. Памятка пользователю: `docs/portable-windows.txt`.

## Запуск из дерева сборки

```powershell
.\target\release\censor-studio.exe          # GUI
.\target\release\censor.exe --help          # CLI
```

### GUI (GPUI)

- Вкладка **Модели**: выбор детектора ONNX, LaMa и установка Qwen. Поле «Имя для шаблонов» в настройках не является путём к GGUF.
- Вкладка **Медиа**: добавление файлов/папки, список медиа, статус, превью оригинала, оверлея, маски и результата. После inpaint приложение автоматически переключается на вкладку **Результат**.
- Вкладка **Результат**: готовая inpaint-версия изображения; при выборе медиа подгружается его `output_path`, если файл существует.
- Панель **Регионов**: список регионов, включение/выключение («нужен / не нужен»), тип, bbox, confidence; редактирование промпта и настроек (steps, CFG, denoise, seed, resolution, negative prompt) по каждому региону. Выбранный регион подсвечивается на оверлее: amber — включён, steel blue — выключен, вокруг рамки рисуется bbox.
- **Настройки → Детекция**: порог, grow/blur, min area, merge gap, детект мозаики, использование модели, устройство (`auto/cuda/cpu`).
- **Настройки → Inpaint**: движок (`lama/native/fill/comfyui/command`), параметры генерации и вывода. Доступны выбор папки экспорта (`output.dir`) и кнопка **Экспортировать все результаты**.
- Вкладка **MCP / Хуки**: мониторинг задач, статус MCP-сервера, список событий и результатов хуков, конфиг хуков.

### CLI

```powershell
# Детект файлов/папок (модель + эвристики)
censor detect "C:\images\folder" --json

# Без нейромодели (только эвристики мозаики/полос)
censor detect testdata\page.png --no-model --json
# Задать верхние пределы расширения и размытия для текущего запуска
censor detect testdata\page.png --adaptive-mask true --grow 12 --blur 4 --json
# Включить модель независимо от сохранённого use_model; --model <путь> также включает её.
censor detect testdata\page.png --use-model --json

# План окон перед инпейнтом
censor plan testdata\page.png --json

# Inpaint локальной моделью Qwen-Image 2.1 Uncensored (по умолчанию используется LaMa)
censor inpaint "C:\images\page.png" --backend native --output-dir out --suffix _dec

# Быстрый превью-режим без модели
censor inpaint "C:\images\page.png" --backend fill --output-dir out --suffix _dec

# Проверка с фактической маской; panels.png должен быть новым файлом
censor inspect before.png after.png --mask effective.png --detectors auto --comparison panels.png

# Экспорт готовых результатов в папку (по умолчанию output.dir)
censor export "C:\images\page.png" --dir D:\export --json

# Оверлей с подсветкой выбранного региона (id или 0-based индекс)
censor overlay testdata\page.png --region-id 0 --out overlay.png --json

# Inpaint через ComfyUI (Qwen-Image 2.1)
censor inpaint "C:\images\folder" --backend comfyui --comfyui-url http://127.0.0.1:8188 `
  --prompt "Remove censor bars and reconstruct the original artwork" --steps 8 --cfg 1.0

# Inpaint через внешнюю команду (qwen.command и qwen.command_args задаются в config.json; плейсхолдеры {image} {mask} {output} и др.)
censor inpaint page.png --backend command

# Конфиг
censor config path
censor config show
censor config reset

# Статус
censor status --json
```

### ComfyUI/Qwen-Image 2.1

- Шаблон workflow: `assets/qwen_inpaint_workflow.json` (LoadImage/LoadImageMask → UNETLoader/CLIPLoader/VAELoader → TextEncodeQwenImageEditPlus → ModelSamplingAuraFlow → InpaintModelConditioning → KSampler → VAEDecode → SaveImage).
- Имена файлов моделей по умолчанию: `qwen_image_2.1_fp8_e4m3fn.safetensors`, `qwen_2.5_vl_7b_fp8_scaled.safetensors`, `qwen_image_vae.safetensors`. Переопределяются ключами `qwen.comfyui_extra`:
  `{"model_file": "...", "clip_file": "...", "vae_file": "..."}` (а также `headers` для авторизации).
- Свой workflow: `qwen.comfyui_workflow` (путь к JSON) или `qwen.comfyui_workflow_json`. Поддерживаются плейсхолдеры из списка выше; `image` и `mask` подставляются после загрузки в ComfyUI.
- **Нативный бэкенд (`native`)**: реальный прогон на RTX 5070 Ti (16 ГБ) выполнен — 1 окно 928×1152, 8 шагов Euler с Turbo LoRA, загрузка контекста ~11 с, генерация ~21.5 с (итого inpaint ~23 с). Если локальные ассеты не найдены, ошибка перечисляет ожидаемые пути и ключи `qwen.comfyui_extra`/переменные окружения. ComfyUI-бэкенд оставлен опционально; живой ComfyUI-сервер не требуется.

### MCP

Stdio-сервер:

```powershell
censor mcp
```

Пример конфигурации агента/клиента MCP:

```json
{
  "mcpServers": {
    "censor-studio": {
      "command": "C:/Apps/Censor-Studio-win64/censor.exe",
      "args": ["mcp"],
      "toolPrefix": "server",
      "lifecycle": "lazy-keep-alive",
      "requestTimeoutMs": 1800000
    }
  }
}
```

В `add_media` параметры `limit` и `offset` ограничивают страницу ответа, а не сам импорт. Используйте `next_offset` до значения `null`. `output_path` показывает уже существующий результат. В `detect_all` и `inpaint_all` передавайте конкретные `media_ids`: без этого поля команда обработает всю библиотеку.

Если в `status.capabilities` есть `scoped_batch`, вызывайте `detect_and_inpaint` в два этапа:

1. Передайте `{"media_ids":["id1","id2"]}` (от 1 до 64 уникальных ID). Сервер найдёт и сохранит маски новых страниц, сохранённые правки оставит на месте, готовые результаты пропустит. Проверьте наложение маски, окна `rows[].preview.windows` и `mask_check`. Просмотрите страницы `zero_hits` на случай пропусков.
2. Для проверенных страниц передайте `{"media_ids":["id1"],"generate":true,"approvals":[{"media_id":"id1","preview_id":"…"}]}`. Скопируйте `preview.preview_id` из ответа для этой страницы. После правок запросите новый предпросмотр. Обработка локальная, без хуков и внешних движков. После перезапуска повторите импорт и первый этап. Проверьте `exceptions` и `rows[].audit`: автоматическая проверка включена по умолчанию, но не заменяет визуальную оценку.

Streamable HTTP (альтернатива stdio, не запускайте два сервера на одном порту). Не открывайте незащищённый сервер в сеть: инструменты имеют доступ к файлам и настройкам.

```powershell
censor mcp --http --host 127.0.0.1 --port 17321
# с токеном: server.token в config.json; заголовок Authorization: Bearer <token>
```

Эндпоинты: `GET /health`, `GET /mcp` (подсказка), `POST /mcp` (JSON-RPC 2.0, также принимается batch). Методы: `initialize`, `ping`, `tools/list`, `tools/call`, `resources/list`, `resources/read`, `prompts/list`.

`get_regions` возвращает короткие ID (`R01`, `R02` и т. д.) для одной страницы в текущем сеансе. После переподключения или конфликта записей заново импортируйте файл и запросите актуальные ID. `confidence` показывает поддержку маски, а не вероятность цензуры. `refine_region` предлагает полигоны без записи и объясняет пустой ответ в `reason`. Для полигона не указывайте bbox. `render_comparison` создаёт сравнительный PNG с необязательной вырезкой 1:1.

`update_regions_batch` проверяет до 128 правок одной страницы перед сохранением. В `regions` только изменённые области, а `total_count` и `enabled_count` относятся ко всей странице. Для короткого ответа без вершин, промптов и настроек передайте `compact:true` в `get_regions` или `update_regions_batch`. При блокировке маски `mask_check.overlapping_region_ids` указывает регионы, чьи рамки пересекают проблемный участок.

**43 MCP-инструмента**: `sharpen_result`, `import_result_candidate`, `audit_results`, `record_review`, `render_review_sheet`, `rank_results`, `refine_region`, `update_regions_batch`, `render_comparison`, `inspect_artifacts`, `render_artifact_overlay`, `list_results`, `snapshot_result`, `compare_results`, `restore_result`, `status`, `get_config`, `set_config`, `reset_config`, `add_media` (paths: файлы/папки), `list_media`, `get_media`, `remove_media`, `clear_media`, `detect_media`, `detect_all`, `get_regions`, `add_region`, `update_region` (bbox/kind/label/enabled/prompt/negative_prompt/steps/true_cfg_scale/denoise/seed/output_resolution/window_context/merge_windows/model/extra), `remove_region`, `preview_plan`, `inpaint_media`, `inpaint_all`, `detect_and_inpaint`, `list_jobs`, `get_job`, `cancel_job`, `list_events`, `list_hooks`, `list_hook_results`, `render_overlay` (media_id, region_id — подсветка выбранного региона), `set_export_dir` (dir, export_existing — задать папку экспорта и при необходимости сразу экспортировать готовые результаты), `export_outputs` (dir — скопировать готовые inpaint-результаты в папку).

**MCP-ресурсы**: `censor://config`, `censor://status`, `censor://media`, `censor://jobs`, `censor://events`, `censor://hooks`, `censor://regions/{media_id}`.

### Хуки

В `config.json`:

```json
{
  "hooks": {
    "enabled": true,
    "hooks": [
      {
        "event": "detection.finished",
        "command": "python",
        "args": ["on_detect.py", "{media_id}", "{data}"],
        "enabled": true,
        "timeout_secs": 120
      },
      {
        "event": "inpaint.finished",
        "command": "cmd",
        "args": ["/C", "echo done > done.txt"],
        "enabled": true,
        "timeout_secs": 30
      }
    ]
  }
}
```

Поддерживаются wildcard-шаблоны в `event` (`*`, `detection.*`, `*.finished`). Переменные: `{event}`, `{event_id}`, `{ts}`, `{timestamp}`, `{media_id}`, `{data}` и поля `data` (в т.ч. `output_path`, `detected`, `windows` и др.). Результаты (stdout/stderr/exit code/duration) доступны через MCP `list_hook_results` и ресурс `censor://hooks`.

События: `config.updated`, `media.scanned`, `media.removed`, `media.cleared`, `regions.updated`, `detection.started`, `detection.finished`, `detection.failed`, `inpaint.before`, `inpaint.finished`, `inpaint.failed`, `outputs.exported`, `job.started`, `job.finished`.

Для CLI хуки дожидаются завершения перед выходом; в MCP/приложении они выполняются асинхронно (результаты — в `list_hook_results`).

## Конфигурация

Файл: `%APPDATA%\censor-studio\config.json`. Основные секции:

- `detection`: `enabled`, `detect_mosaic`, `threshold` (0..1), `mask_grow`, `mask_blur`, `adaptive_mask`, `use_model`, `model_path`, `device`, `min_region_area`, `merge_gap`.
- `qwen`: `backend` (`native`/`fill`/`comfyui`/`command`), `prompt`, `negative_prompt`, `prompts` (по типам регионов), `steps`, `true_cfg_scale`, `denoise`, `output_resolution`, `window_context`, `window_max_pixels`, `merge_windows`, `seed`, `model`, `comfyui_url`, `comfyui_workflow`, `comfyui_workflow_json`, `comfyui_timeout_secs`, `comfyui_poll_interval_ms`, `comfyui_extra`, `command`, `command_args`, `command_timeout_secs`.
- Перед импортом проверьте `output.dir`: там могла остаться папка другого задания. Для независимых сеансов можно запускать процессы с разными абсолютными путями `CENSOR_CONFIG_DIR` (отдельные `config.json` и язык интерфейса). Журнал проверок при необходимости разделяется через `CENSOR_REVIEW_DIR`.
- `output`: `dir` (папка результатов inpaint и экспорта по умолчанию), `suffix`, `format` (`auto`/`png`/`jpeg`/`webp` и др.), `jpeg_quality`, `save_mask`, `save_overlay`.
- `hooks`, `server` (`mcp_http`, `host`, `port`, `token`).

## Лицензии

- Детектор мозаики: MIT, Copyright (c) 2025 Takahiro Yano (`LICENSE-MOSAIC-DETECTOR`).
- Torch-биндинги и вендоренные крейты: см. `vendor/koharu-*` (MIT OR Apache-2.0).
- Остальной код — MIT OR Apache-2.0.

## Проверки

- `cargo +nightly-2026-10-06 test --workspace` — тесты приложения, CLI, ядра и зависимостей рабочего пространства.
- `python scripts/eval_mosaic.py --jpeg` — синтетические сетки и JPEG (нужен Pillow). `python scripts/eval_detect.py --dataset-dir D:\Datasets\Tokai` и повтор с `--model` — внешний набор размеченных изображений.
- `python -B scripts/eval_artifacts.py --detectors math --holdout --out holdout.json` — сравнение пар с внесёнными дефектами. [Результаты и ограничения выборки](docs/artifact-qa.md#comparison).
- Синтетический детект: `testdata/page.png` (мозаика + чёрная полоса, `--no-model`) → мозаика `bbox x=133 y=205 260×252 conf=0.8986`.
- Реальный нативный прогон Qwen-Image 2.1 Uncensored: `censor inpaint testdata/page.png --backend native --output-dir testdata/out --suffix _dec --json` → `windows=1`, `backend=native`, `duration_ms≈22959`, результат `testdata/out/page_dec.png`; `stable-diffusion.dll` и все 5 ассетов разрешились из кэша Koharu автоматически.
- Проверены MCP stdio (initialize → tools/list → add_media → detect_media → get_regions → render_overlay с region_id → inpaint_media → set_export_dir → export_outputs → list_events с `outputs.exported`), хуки событий (CLI и MCP), загрузка модели Torch с предзагрузкой CUDA DLL, сборка GPUI-приложения и его запуск.
- CLI: `censor export` копирует готовые результаты (`copied_count`), `censor overlay --region-id/--out` пишет PNG с подсветкой (`--region-id` принимает id или 0-based индекс); ошибка на неизвестный `region_id`/индекс возвращается явно.
