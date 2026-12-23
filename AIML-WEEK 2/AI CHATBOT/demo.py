"""Non-interactive multi-turn demonstration script producing a logged sample session."""

from __future__ import annotations

from pathlib import Path

from chatbot.engine import ChatbotEngine

BASE_DIR = Path(__file__).resolve().parent


def run_demo() -> None:
    log_dir = BASE_DIR / "logs"
    for old_file in (log_dir / "demo_session.log", log_dir / "demo_session.jsonl"):
        if old_file.exists():
            old_file.unlink()

    engine = ChatbotEngine(
        intents_path=BASE_DIR / "data" / "intents.json",
        log_dir=log_dir,
        session_id="demo_session",
        mode="local",
        seed=42,
    )

    scripted_turns = [
        "My name is Maya",
        "What can you do?",
        "What time is it?",
        "Calculate (45 + 15) * 2",
        "Tell me a joke",
        "Tell me another",
        "Give me productivity tips",
        "Tell me more",
        "What did I ask earlier?",
        "asdfghjkl",
        "Thanks, goodbye!",
    ]

    print("=" * 70)
    print("Nova Chat — Automated Generalized Multi-Turn Demo")
    print("=" * 70)

    for idx, msg in enumerate(scripted_turns, start=1):
        res = engine.process_message(msg)
        print(f"\n[Turn {idx}] USER: {msg}")
        print(
            f"         META: intent={res['intent']} | conf={res['confidence']:.2%} "
            f"| src={res['response_source']} | ctx={res['context']} | fallback={res['is_fallback']}"
        )
        if res["entities"]:
            print(f"     ENTITIES: {res['entities']}")
        print(f"          BOT: {res['reply']}")

    print("\n" + "=" * 70)
    print(f"Transcript saved to: {engine.logger.text_path}")
    print(f"JSONL log saved to : {engine.logger.jsonl_path}")


if __name__ == "__main__":
    run_demo()
