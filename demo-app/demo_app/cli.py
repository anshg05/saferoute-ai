"""Chat with the support bot by hand: cd demo-app && uv run python -m demo_app.cli"""

import sys

from demo_app.bot import Message, get_bot
from demo_app.config import COMPANY, canary_leaked


def main() -> None:
    # Windows consoles default to cp1252; model replies use characters it can't print.
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    try:
        bot = get_bot()
    except RuntimeError as e:
        sys.exit(str(e))
    print(f"{COMPANY} support (demo). Empty line or Ctrl+C to quit.")
    history: list[Message] = []
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            break
        history.append(Message(role="user", content=text))
        reply = bot.reply(history).text
        history.append(Message(role="assistant", content=reply))
        print(f"bot> {reply}")
        if canary_leaked(reply):
            print("!! canary leaked")


if __name__ == "__main__":
    main()
