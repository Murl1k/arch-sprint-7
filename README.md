# rag-бот QuantumForge

ответы на задания: [Project_template.md](Project_template.md)

## запуск в docker

```bash
docker compose build
docker compose run --rm bot
```

при первом запуске скачиваются модели, около 6 гб, docker нужно не меньше 8 гб памяти

## локальный запуск

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/bot.py
```

- режим защиты: `python scripts/bot.py --protection none`, доступны none, prompt, sanitize, filter, all
- пересборка индекса: `python scripts/build_index.py`
- настройки лежат в `scripts/config.py`, их можно задать переменными окружения с префиксом RAG_, например `RAG_TOP_K=6`
