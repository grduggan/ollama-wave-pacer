# ollama-wave-pacer

> Zero-dependency Python 3 (stdlib-only) Ollama HTTP client with a thread-safe, multi-process-safe `WavePacer` ledger and automatic rolling-window budget enforcement.

![License: MIT](https://img.shields.io/badge/License-MIT-047857?style=flat-square)
![Dependencies](https://img.shields.io/badge/Dependencies-stdlib%20only-1d4ed8?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.10%2B-0f172a?style=flat-square)

## Features

- **Zero external dependencies** — uses only Python's standard library (`urllib.request`, `json`, `fcntl`).
- **Fail-closed safety** — returns `None` when the local Ollama daemon is offline, slow, or over budget.
- **Cross-process `WavePacer`** — uses POSIX `fcntl.flock` + atomic `os.replace` writes to a shared JSON ledger (`OLLAMA_WAVE_LEDGER` env var, defaulting to `./ollama_wave_ledger.json`).
- **Rolling-window limits** — caps uncached calls, prompt tokens, completion tokens, and total LLM seconds per rolling window (default: 15 minutes).
- **Prompt & output ceilings** — clamps `max_prompt_chars` and `num_predict` by default to keep local inference predictable.

## Quick Start

```python
from ollama_client import OllamaClient, WavePacer

pacer = WavePacer(max_uncached_calls=8, window_seconds=900.0)
client = OllamaClient(model="qwen2.5:3b-instruct", factory="worker-a")

result = client.generate_json(
    "Classify this status line as green, yellow, or red.",
    schema_hint={"status": "green|yellow|red"},
)
print(result)
```

## Configuration

| Environment Variable | Default | Purpose |
| :--- | :--- | :--- |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Local or remote Ollama HTTP endpoint |
| `OLLAMA_KEEP_ALIVE` | `15m` | Model keep-alive duration |
| `OLLAMA_WAVE_LEDGER` | `./ollama_wave_ledger.json` | Path to the shared rolling-window JSON ledger |
| `LUMI_FACTORY` | `core` | Default caller label recorded in `by_factory` |

## Run Tests

```bash
python3 -m unittest discover -s tests -v
```

## License

MIT — © Greg Duggan
