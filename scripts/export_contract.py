import argparse
import json
from pathlib import Path

from support_agent.api import create_app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    target = Path("contracts/support.openapi.json")
    value = json.dumps(create_app().openapi(), ensure_ascii=False, indent=2) + "\n"
    if args.check:
        if not target.exists() or target.read_text() != value:
            raise SystemExit("Контракт изменился, выполните make contracts")
    else:
        target.parent.mkdir(exist_ok=True)
        target.write_text(value)


if __name__ == "__main__":
    main()
