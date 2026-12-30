import argparse
import logging

from config import settings
from rag import PROTECTION, RagBot


def show(result):
    print(result.text)
    print("Найденные фрагменты: " + ", ".join(f"{c.chunk_id} ({c.score:.2f})" for c in result.chunks))
    if result.dropped:
        print("Отброшено фильтром: " + ", ".join(result.dropped))


def setup_logging():
    settings.log_file.parent.mkdir(exist_ok=True)
    logging.basicConfig(filename=settings.log_file, encoding="utf-8")
    logging.getLogger("rag").setLevel(logging.INFO)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="*")
    parser.add_argument("--protection", choices=PROTECTION, default="all")
    args = parser.parse_args()

    setup_logging()
    bot = RagBot(args.protection)
    if args.question:
        show(bot.ask(" ".join(args.question)))
        return
    print("Задайте вопрос, для выхода введите exit")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question == "exit":
            break
        if question:
            show(bot.ask(question))


if __name__ == "__main__":
    main()
