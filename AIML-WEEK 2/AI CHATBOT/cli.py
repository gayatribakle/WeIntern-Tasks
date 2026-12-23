"""Interactive command-line chat interface for Nova Chat."""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

from colorama import Fore, Style, init as colorama_init

from chatbot.engine import ChatbotEngine
from chatbot.llm import load_env_files

BASE_DIR = Path(__file__).resolve().parent


def print_banner(engine: ChatbotEngine) -> None:
    llm_info = engine.llm.status()
    llm_label = f"{llm_info['provider']}/{llm_info['model']}" if llm_info["ready"] else "offline-nlp"
    print(f"\n{Fore.CYAN}{'=' * 64}")
    print("  Nova Chat — General-Purpose AI Chatbot (CLI)")
    print(f"{'=' * 64}{Style.RESET_ALL}")
    print(
        f"{Fore.LIGHTBLACK_EX}Session: {engine.context.session_id} | Mode: {engine.mode} | "
        f"LLM: {llm_label} | Log: {engine.logger.text_path}{Style.RESET_ALL}"
    )
    print("Commands: /help  /intents  /context  /history  /mode  /model  /reset  /quit\n")


def handle_command(cmd: str, engine: ChatbotEngine) -> bool:
    """Execute a slash command. Returns False if the CLI should exit."""
    parts = cmd.strip().split(maxsplit=1)
    normalized = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if normalized in {"/quit", "/exit", "quit", "exit"}:
        print(f"{Fore.CYAN}Nova:{Style.RESET_ALL} Goodbye! Session saved to {engine.logger.text_path}")
        return False

    if normalized == "/help":
        print(
            f"\n{Fore.YELLOW}Available CLI Commands:{Style.RESET_ALL}\n"
            "  /help                    Show this command reference\n"
            "  /intents                 List all supported intents and triggers\n"
            "  /context                 Show current dialogue topic and captured entities\n"
            "  /history                 Print all turns logged in this session\n"
            "  /mode <hybrid|llm|local> Switch response mode\n"
            "  /model                   Show active LLM provider status\n"
            "  /reset                   Clear conversation memory and start a new log\n"
            "  /quit                    Exit the chat session\n"
        )
        return True

    if normalized == "/intents":
        print(f"\n{Fore.YELLOW}Supported Intents ({len(engine.intents)}):{Style.RESET_ALL}")
        for item in engine.get_supported_intents():
            ctx = f" [requires ctx: {', '.join(item['context_filter'])}]" if item["context_filter"] else ""
            print(f"  - {Fore.GREEN}{item['tag']}{Style.RESET_ALL}{ctx}: {item['description']} ({item['sample_count']} patterns)")
        print()
        return True

    if normalized == "/context":
        print(f"\n{Fore.YELLOW}Current Session Context:{Style.RESET_ALL}")
        for k, v in engine.context.to_summary().items():
            print(f"  {k}: {v}")
        print()
        return True

    if normalized == "/mode":
        if not arg:
            print(f"\nCurrent mode: {engine.mode}. Usage: /mode <hybrid|llm|local>\n")
            return True
        try:
            updated = engine.set_mode(arg)
            print(f"\n{Fore.YELLOW}Mode updated to:{Style.RESET_ALL} {updated}\n")
        except ValueError as exc:
            print(f"\n{Fore.RED}{exc}{Style.RESET_ALL}\n")
        return True

    if normalized == "/model":
        status = engine.llm.status()
        print(f"\n{Fore.YELLOW}LLM Status:{Style.RESET_ALL}")
        for k, v in status.items():
            print(f"  {k}: {v}")
        print()
        return True

    if normalized == "/history":
        turns = engine.logger.read_history()
        if not turns:
            print(f"\n{Fore.LIGHTBLACK_EX}No turns logged yet.{Style.RESET_ALL}\n")
        else:
            print(f"\n{Fore.YELLOW}Session Transcript ({len(turns)} turns):{Style.RESET_ALL}")
            for t in turns:
                print(f"  [{t['turn']}] You: {t['user_message']}")
                print(f"      Nova ({t['intent']} @ {t['confidence']:.0%}): {t['bot_reply']}\n")
        return True

    if normalized == "/reset":
        new_id = f"cli_{uuid.uuid4().hex[:8]}"
        engine.reset_session(new_session_id=new_id)
        print(f"\n{Fore.YELLOW}Session reset.{Style.RESET_ALL} New session ID: {new_id}\n")
        return True

    print(f"{Fore.RED}Unknown command '{cmd}'. Type /help for available commands.{Style.RESET_ALL}\n")
    return True


def main() -> int:
    load_env_files(BASE_DIR)
    colorama_init(autoreset=True)
    session_id = f"cli_{uuid.uuid4().hex[:8]}"
    engine = ChatbotEngine(
        intents_path=BASE_DIR / "data" / "intents.json",
        log_dir=BASE_DIR / "logs",
        session_id=session_id,
        enable_llm_fallback=True,
        mode=os.getenv("CHATBOT_MODE", "hybrid"),
    )
    print_banner(engine)

    while True:
        try:
            user_input = input(f"{Fore.BLUE}You:{Style.RESET_ALL} ").strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n{Fore.CYAN}Nova:{Style.RESET_ALL} Session ended. Log saved to {engine.logger.text_path}")
            break

        if not user_input:
            continue

        if user_input.startswith("/") or user_input.lower() in {"quit", "exit"}:
            if not handle_command(user_input, engine):
                break
            continue

        result = engine.process_message(user_input)
        tag = result["intent"]
        conf = result["confidence"]
        ctx = result["context"] or "none"
        src = result.get("response_source", "intent-engine")
        badge_color = Fore.RED if result["is_fallback"] else Fore.GREEN

        print(f"\n{Fore.CYAN}Nova:{Style.RESET_ALL} {result['reply']}")
        print(
            f"{Fore.LIGHTBLACK_EX}  [{badge_color}{tag}{Fore.LIGHTBLACK_EX} | "
            f"conf={conf:.0%} | src={src} | ctx={ctx}"
            + (f" | entities={result['entities']}" if result["entities"] else "")
            + f"]{Style.RESET_ALL}\n"
        )

        if tag == "goodbye":
            break

    return 0


if __name__ == "__main__":
    sys.exit(main())
