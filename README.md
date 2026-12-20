# RussianDocsOCR-ports — порты на Go, .NET 8 и Kotlin/JVM

Порты библиотеки и сервиса [`RussianDocsOCR`](https://github.com/protei300/RussianDocsOCR)
(`document_processing/` и `service/`) на **Go**, **.NET 8** и **Kotlin/JVM**. Каждый шаг
базового конвейера сверяется с Python-эталоном в [`reference/`](https://github.com/protei300/RussianDocsOCR)
автоматическим харнессом до последней цифры, а не «на глаз».

- Основной репозиторий (Python-эталон, модели, фронтенд, сверка):
  [github.com/protei300/RussianDocsOCR](https://github.com/protei300/RussianDocsOCR)
- [**Вики проекта**](https://github.com/protei300/RussianDocsOCR/wiki)
- Лицензия [**MIT**](LICENSE) (сторонняя обёртка Gradle Wrapper — Apache-2.0, см. [`NOTICE`](NOTICE)).
- Безопасность и персональные данные — [`SECURITY.md`](SECURITY.md).

---

## Клонирование (нужен submodule `reference/`)

Python-эталон, набор сверки (`conformance/`), общий веб-интерфейс (`web/`), обезличенные образцы
и манифест весов подключены как git submodule `reference/`:

```bash
git clone --recursive https://github.com/protei300/RussianDocsOCR-ports.git
cd RussianDocsOCR-ports
```

Если уже склонировали без `--recursive`:

```bash
git submodule update --init --recursive
```

Скачать веса ONNX-моделей в `reference/document_processing/models`:

```bash
python reference/scripts/fetch_models.py --jobs 8
```

---

## Совместимость

| Функциональность портов | Проверено против `RussianDocsOCR` (`reference/`) | Набор весов |
|---|---|---|
| Конвейер и сервис уровня `4.17` (прямое строковое чтение кириллицы/латиницы/СНИЛС, облегчённые `DocDetect`/`Borders`, 7-классовые штампы прописки с `StampOCR v4`, калиброванный гейт качества `QualityNet v2`, связанное сканирование двух сторон и автономный Android-сканер `v0.4.0`) | `v4.17.1` | `models-v20` |

> Порты развиваются в собственном ритме и не тормозят выпуски Python-библиотеки. Все три серверных
> порта (Go, .NET 8, Kotlin/JVM) полностью сверены с эталоном `RussianDocsOCR@v4.17.1` и набором
> весов `models-v20` (`17/17 CLEAN`), единым кросс-языковым контрактом фотометрии
> (`base/contracts/laplacian_photometry.json`) и матрицей входных форматов. Автономное
> Android-приложение (`android/`, `arm64-v8a`, без `INTERNET`) дополнительно проверяется на
> KVM-эмуляторе в CI. Слой проверок подлинности и штрихкодов `authenticity/` пока доступен в Python.

---

## Сравнение четырёх реализаций

| Реализация | Стек | Порт сервиса | Сверка с Python | Docker-образ |
|---|---|---|---|---|
| [`reference/`](https://github.com/protei300/RussianDocsOCR) | **Python 3.12** (эталон) | 8002 | задаёт эталоны | 7,72 ГБ (общий GPU/CPU), не от `root` |
| [`go/`](go/) | Go 1.24+, cgo, gocv, `onnxruntime_go` | 8003 | **все стадии, CPU и GPU** | 902 МБ (CPU) / 6,73 ГБ (GPU) |
| [`dotnet/`](dotnet/) | .NET 8, OpenCvSharp4, `Microsoft.ML.OnnxRuntime` | 8004 | **все стадии, CPU и GPU** | 2,31 ГБ (CPU) / 7,56 ГБ (GPU) |
| [`java/`](java/) | Kotlin 2.4 на JDK 21, `org.opencv`, ORT 1.21.1 | 8005 | **все стадии, CPU и GPU** | 2,01 ГБ (CPU) / 7,21 ГБ (GPU) |
| `cpp` | — | — | не начат | — |

Все четыре сервиса отдают одинаковый REST-интерфейс и одну и ту же веб-страницу (`reference/web/`),
так что для клиента и браузера они неотличимы. Список стадий сверки —
[`reference/conformance/spec/stages.md`](reference/conformance/spec/stages.md), допуски —
[`reference/conformance/spec/tolerances.md`](reference/conformance/spec/tolerances.md)
(числа с плавающей точкой `abs <= 1e-3`, дискретные выходы — точно).

Что показали реальные замеры:

- **По скорости распознавания на CPU — паритет.** Один и тот же документ на одной машине: Python
  595 мс, Kotlin 592 мс, .NET 824 мс. Основную работу делают одни и те же C++-библиотеки ONNX
  Runtime и OpenCV.
- **Сильно меньше только CPU-образ.** Go CPU — 902 МБ против ~7,72 ГБ у единого образа Python.
  На GPU все четыре образа близки: 6,73 / 7,21 / 7,56 / 7,72 ГБ (Go, Kotlin, .NET, Python), потому
  что основной объём занимают одинаковые CUDA и cuDNN.
- **Порты выигрывают по старту и памяти.** 12 ONNX-сессий поднимаются за 531 мс (Go), 665 мс
  (.NET) и 513–803 мс (Kotlin) против ~15 с у Python-сервиса на GPU.
- **Kotlin CPU весит 2,01 ГБ** из-за `onnxruntime_gpu` внутри fat-jar (~450 МБ ядер CUDA) — это
  осознанно оставлено, чтобы один jar обслуживал и CPU, и GPU (подробнее — в шапке
  `java/docker/Dockerfile`).
- **Только Kotlin пинит точную версию ONNX Runtime эталона (1.21.1).**

---

## Быстрый старт в Docker

Команды выполняются из корня `RussianDocsOCR-ports` при инициализированном submodule `reference/`:

```bash
# 1. Один раз собрать общий слой весов (переиспользуется всеми портами)
docker build -f base/Dockerfile.models -t russiandocs-models:latest .

# 2. Собрать нужный сервис (runtime-cpu или runtime-gpu)
docker build -f go/build/Dockerfile --target runtime-cpu -t russiandocs-go:cpu .
docker build -f dotnet/build/Dockerfile --target runtime-cpu -t russiandocs-dotnet:cpu .
docker build -f java/docker/Dockerfile --target runtime-cpu -t russiandocs-java:cpu .

# 3. Запустить (пример для Go на порту 8003)
docker run --rm --init -p 8003:8003 \
  -e JWT_SECRET="замените-на-случайный-секрет" \
  -e DEFAULT_API_KEY="замените-на-ваш-ключ" \
  russiandocs-go:cpu
```

---

## Локальная сборка и сверка с эталоном

Подробные требования для каждой платформы — в `README.md` конкретного порта
([`go/README.md`](go/README.md), [`dotnet/README.md`](dotnet/README.md),
[`java/README.md`](java/README.md)). После сборки бинарника сверка запускается одинаково из корня
репозитория:

```bash
export RDOCS_MODELS_ROOT="$PWD/reference"
export RDOCS_REPO_ROOT="$PWD/reference"
export PYTHONPATH="$PWD/reference"

# Пошаговая сверка всех стадий и viewmodel
python -m conformance.runner run --port go --ports-file ports.json        # или dotnet, java
python -m conformance.runner run --port go --ports-file ports.json --profile gpu --device gpu

# Чёрно-ящичные HTTP-контракты (авторизация и режим без хранения)
python -m conformance.auth_contract --port go --ports-root .
python -m conformance.memory_contract --port go --ports-root .

# Проверка утечек памяти и многопоточности (одиночный прогон сверки утечки не видит)
./go/bin/rdocs-conform soak --rounds 4 --threads 8
```

---

## Документация

Общие нормативные документы для всех портов:

| Документ | О чём |
|---|---|
| [`CONVENTIONS.md`](CONVENTIONS.md) | правила портирования: числовые ловушки, параллельные группы, жизненный цикл конвейера |
| [`MAPPING.md`](MAPPING.md) | соответствие файлов Python и трёх портов, порядок веток в загрузчиках |
| [`AUTH.md`](AUTH.md) | единый контракт аутентификации и ролей (`conformance.auth_contract`) |
| [`MEMORY.md`](MEMORY.md) | единый контракт разбора в памяти без хранения (`conformance.memory_contract`) |
| [`PORTING-LESSONS.md`](PORTING-LESSONS.md) | уроки готовых портов для будущих реализаций |
| [`base/Dockerfile.models`](base/Dockerfile.models) | общий слой весов ONNX для всех контейнерных образов |

Внутри каждого порта (`go/`, `dotnet/`, `java/`) лежат `README.md`, `ARCHITECTURE.md`,
`DEVIATIONS.md` и `PLAN.md`.

---

## Обязательные правила

- **Никаких моделей, настоящих документов и собранных бинарников в git.** Порты берут веса из
  `reference/` (или `RDOCS_MODELS_ROOT`); OpenCV и JDK держатся вне дерева. CI проверяет это
  автоматически (единственное исключение — `java/gradle/wrapper/gradle-wrapper.jar`, любой
  отслеживаемый файл больше 1 МБ роняет сборку).
- **Харнесс сверки не импортирует порты.** Взаимодействие идёт только через CLI (`exec`, `stdout`
  и временный каталог дампов).

## Лицензия

MIT — см. [`LICENSE`](LICENSE) и [`NOTICE`](NOTICE).
