# switcher

TUI для быстрого переключения между разными сборками `llama.cpp` / strata:
добавил путь один раз — билд появился в списке, выбираешь профиль (модель + аргументы + порт) и запускаешь `llama-server`.

## Установка

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e .
```

## Запуск

```powershell
.\.venv\Scripts\switcher            # TUI
.\.venv\Scripts\switcher list       # что уже добавлено
.\.venv\Scripts\switcher run main qwen3   # headless-запуск профиля
```

## Горячие клавиши TUI

| Клавиша | Действие |
|---------|----------|
| `a` | добавить билд (путь к чекауту или `build/bin`) |
| `n` | добавить профиль к выбранному билду |
| `Enter` | на билде — перейти к профилям; на профиле — запустить |
| `Tab` | переключение между панелями |
| `s` | остановить |
| `r` | перезапустить |
| `d` | удалить профиль / билд |
| `m` | экран моделей |
| `p` | процессы и билды |
| `v` | dry run: показать команду |
| `q` | выход |

Бинарник (`llama-server` / `llama-server.exe`) ищется автоматически в самом пути,
`build/bin`, `build/Release`, `bin`, `build` и рекурсивно.

## Теги

У билда в списке показываются авто-теги (в фоне, кешируются в конфиг):

- **движок** — `llama.cpp` / `strata` (по имени чекаута);
- **форк** — `owner/repo`, если `.git` рядом и remote не апстрим (b0nsai/prism и т.п.);
- **ОС** — `win` / `linux` / `mac` по расширению бинарника;
- **бэкенды** — по соседним `ggml-*.dll/.so` (`cuda`, `rocm`, `vulkan`, `metal`, `sycl`, ...);
- **версия** — `b4723` из `build-info.cpp` / `CMakeCache.txt` / `--version` (в этом порядке);
- **коммит** — короткий hash из `build-info` / `CMakeCache` / `git rev-parse`.

`t` в TUI — перечитать теги выбранного билда (или всех, если ничего не выбрано).
`switcher list` тоже показывает теги.

## Модели

`m` открывает экран моделей: дерево всех `.gguf` из отслеживаемых папок.

- путь папки можно **перетащить в окно** (область «drop folders…») или ввести строкой
  в поле под деревом и нажать Enter;
- `d` — убрать выбранную папку из отслеживания;
- `r` — пересканировать;
- Enter на файле — скопировать путь в буфер.

Папки хранятся в `config.toml` (`model_dirs`) и сканируются один раз при старте и после
изменений (в фоне, `.gguf`/`.ggml`, без скрытых каталогов, до 8 уровней вглубь).

При создании профиля (`n`) модель выбирается из выпадающего списка — путь подставляется
в `-m` автоматически, имя профиля берётся из имени файла.

## Флаги и движки

Профиль хранит **именованные флаги**, а не готовую строку argv. Команда собирается
слоями (`engine defaults → preset → model → profile → cli`), где следующий слой
перекрывает предыдущий, а `null` снимает унаследованный флаг.

```toml
[[build.profile]]
name = "qwen3-fast"
port = 8080

[build.profile.flags]
model = "D:/models/qwen3-30b.gguf"
ctx-size = 8192
gpu-layers = 99
flash-attn = true

[[build.profile.extra_args]]
# escape hatch для уникальных флагов форка, не валидируется
```

- **Возможности движка** берутся из `llama-server --help` конкретного бинарника
  (кэш по mtime/size, `~/.cache/switcher/engines.json`), поверх статического сида.
  Поэтому версии и форки различаются без правок кода.
- **Валидация до запуска**: неизвестный флаг блокирует старт и предлагает похожий
  (`--ctxx-size: not supported ... did you mean --ctx-size?`).
- **Пресеты**: `fast`, `quality`, `cpu`, `long-context` — наборы флагов, которые
  профиль может перекрыть.
- `v` в TUI — dry run: печатает точную команду и проблемы, не запуская.
- Старые профили с `args = [...]` продолжают работать: они конвертируются в
  именованные флаги с учётом алиасов (`-c` → `ctx-size`, `-ngl` → `gpu-layers`).
- Бинарник не-llama (например `python`) не распознаётся как движок и запускается
  с аргументами как есть.

## Процессы и билды

`p` — экран «builds & running servers»:

- сканирует все отслеживаемые билды и показывает, найден ли бинарник (`ok` / `missing`);
- находит живые процессы движков (`llama-server`, `strata`, ...) и показывает
  `pid`, порт из `--port`, статус (`listening` если порт открыт, иначе `starting`),
  путь к exe и к какому билду он относится;
- `r` — пересканировать, `k` — остановить выбранный процесс.

При добавлении билда (`a`) есть выбор движка: `auto (detect)` / `llama.cpp` / `strata`.
`auto` определяет по имени бинарника и тегам, явный выбор сохраняется в конфиг
(`engine = "strata"`) и переопределяет детект.

## Сохранение

Всё лежит в `%APPDATA%\switcher\config.toml`: билды (`path`, `binary`, `engine`, `tags`, `env`),
профили (`flags`, `extra_args`, `port`, `env`), `model_dirs`. Кэш возможностей движков —
в `~/.cache/switcher/engines.json` (по mtime/size бинарника), его можно снести в любой момент.

Путь к конфигу можно переопределить через `SWITCHER_CONFIG` (файл), кэш движков —
`SWITCHER_CACHE_DIR` (каталог). Это же используют тесты: они никогда не трогают
настоящий конфиг.

## Запуск тестов

```powershell
.\.venv\Scripts\python tests\start_test.py
```

Каждый тест сначала импортирует `tests/_isolate.py`, который выставляет
`SWITCHER_CONFIG` и `SWITCHER_CACHE_DIR` во временный каталог, и вызывает
`self_check()` — если изоляция не применилась, тест падает с явной ошибкой,
а не пишет в реальный конфиг.

## Где описание движков

Движки — **данные**, один файл: `switcher/data/engines.toml`. В нём для каждого:
имена бинарников, набор флагов по умолчанию, флаги-маркеры идентичности,
признаки пути, нужен ли `--port`/`--host` (или флаг сервера `--serve`),
откуда брать версию, health-path, имена процессов и пресеты.

Добавить движок = дописать блок в TOML, Python трогать не нужно:

```toml
[[engine]]
family     = "myengine"
label      = "myengine"
binaries   = ["my-engine"]          # без .exe, ищется и `my-engine.exe`
seed       = "llama"                # какой набор флагов взять за основу
markers    = ["ctx-size", "gpu-layers"]   # по ним проверяем, что это он
path_markers = ["myengine"]         # по подстроке в пути
needs_host_port = true
server_flag = ""                    # "" = сервер по умолчанию
version_files = ["--version", "BUILD.json"]
health_path = "/health"
process_names = ["my-engine"]
args_hint = "--max-context 8192"    # подсказка в поле аргументов профиля
port_hint = "8080"                  # "" = у движка нет порта, поле скрыто
```

Свой файл `%APPDATA%\switcher\engines.toml` (или `~/.config/switcher/engines.toml`)
накладывается сверху: тот же `family` — заменяет, новый — добавляет.
После правки перезапусти TUI (или сбрось кэш `~/.cache/switcher/engines.json`).

В Python остаётся только то, что не данные: парсер `--help`, слияние с сидом
и рендер argv (`flags.py`, `spec.py`, `engines.py`).

Подсказки в UI тоже берутся из данных: поле «Add build» показывает бинарники
выбранного движка, а форма профиля — пример аргументов из `args_hint` и скрывает
поле порта, если `port_hint` пуст (у strata порта нет).

## Движки

Движки отличаются не только флагами, но и CLI. Поддержаны:

| | llama.cpp | strata (PolyStrata) |
|---|---|---|
| точка входа | `llama-server(.exe)` | `python terminal/serve/server.py --engine strata` |
| модель | `-m/--model` | в run config `strata-<model>.json` |
| контекст | `-c/--ctx-size` | `--max-context` в том же JSON |
| порт | `--port`/`--host` | `--port` у обёртки |
| версия | `build-info.cpp` / `--version` | `BUILD.json` |

**Важно про strata:** бинарник `strata-poly.exe` — не сервер, он общается по
stdin/stdout. HTTP API поднимает Python-обёртка, ровно как в их `run-*.bat`.
Модель, контекст и все настройки карты живут в JSON, который пишет их `setup.py`
(поля `tokenizer`, `lib_dirs`, `expert-profile` снаружи не воспроизвести), поэтому
switcher эти файлы **выбирает**, а не генерирует.

Если в папке билда есть `terminal/serve/server.py`, форма профиля предлагает
список `terminal/strata-*.json` и берёт порт из выбранного файла. При запуске
switcher вызывает обёртку с `--ready-file`, чтобы точно знать, что API поднялся.
Если обёртки нет, strata запускается напрямую (как обычный движок).

Возможности каждого бинарника читаются из его `--help` (поддерживаются оба
формата — один флаг на строку и несколько; у strata ещё и продолжения описаний).
Поэтому `--gpu-layers` для strata отклоняется, а `--max-context` для llama.cpp — тоже.

## Drag & drop

Перетащи путь в окно терминала — TUI перехватит вставку:

- каталог (чекаут или `build/bin`) → откроется форма «Add build» с уже заполненным путём и
  живым превью найденного `llama-server`;
- `.gguf` → добавится профиль (`-m <модель>`) к выбранному билду.

Понимает кавычки Windows Terminal (`"C:\path with spaces"`), PowerShell (`& 'C:\...'`),
`file://` URI и несколько путей сразу. Внутри поля ввода обычная вставка работает как раньше.

## Конфиг

`%APPDATA%\switcher\config.toml` (Windows) или `~/.config/switcher/config.toml`.

```toml
[[build]]
name = "llama.cpp main (CUDA)"
path = "D:/src/llama.cpp/build/bin"
binary = "llama-server"
env = { CUDA_VISIBLE_DEVICES = "0" }

[[build.profile]]
name = "qwen3-30b"
args = ["-m", "D:/models/qwen3.gguf", "-c", "8192", "-ngl", "99"]
port = 8080
```

Порт и хост добавляются, только если их нет в `args`. Health-check идёт на
`http://127.0.0.1:<port>/health`.
