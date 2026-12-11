"""Interactive CLI for the rule-based conversational chatbot."""

import os
import sys

# Ensure local imports work regardless of working directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from chatbot import RuleBasedChatbot


def main():
    bot = RuleBasedChatbot()
    print("PyBot: Hello! I'm a simple rule-based chatbot.")
    print("PyBot: Ask me about Python, study tips, weather, or jokes. Type 'quit' to exit.\n")

    while True:
        try:
            user_input = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print("\nPyBot: Goodbye!")
            break

        reply, intent = bot.get_response(user_input)
        print(f"PyBot [{intent}]: {reply}\n")

        if intent == "goodbye":
            break


if __name__ == "__main__":
    main()
