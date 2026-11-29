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
| `Enter` | запустить выбранный профиль |
| `s` | остановить |
| `r` | перезапустить |
| `d` | удалить профиль / билд |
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
