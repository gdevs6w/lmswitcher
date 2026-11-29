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
