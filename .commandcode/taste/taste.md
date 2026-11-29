# Taste

## Communication

- Communicates in casual, informal Russian, including swearing for emphasis; replies should be in Russian and conversational rather than formal. Confidence: 0.75

## UI

- Prefers minimal, calm TUI/UI design: no multicolored borders around blocks and no top header/clock bar — just neutral separators and plain panels. Confidence: 0.7

## Architecture

- Suspects hardcoding in extensible areas and wants per-engine/per-variant specifics expressed as data (config/TOML descriptors) rather than hardcoded constants, duplicated defaults, or `if family == ...` branches spread across files. Confidence: 0.65

## Tooling

- Wants code style/whitespace handled by an automated formatter (ruff, configured in pyproject.toml) instead of hand-editing spacing. Confidence: 0.7
