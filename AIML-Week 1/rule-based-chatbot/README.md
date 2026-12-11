# Rule-Based Conversational Chatbot

A minimal conversational chatbot built using **Python**, **Regex**, and basic **NLP preprocessing** (lowercasing, tokenization, and keyword mapping).

## Features Implemented

- **Regex Pattern Matching** (`intents.py`, `chatbot.py`): Captures user name introductions (`my name is ...`), mood expressions (`i feel ...`), and bot identity questions.
- **Keyword-Based Intent Recognition** (`chatbot.py`): Preprocesses text with regex tokenization and scores intents across multiple topics:
  1. Greetings & Farewells
  2. Python & Coding Help
  3. Study & Productivity Tips
  4. Weather & Daily Chat
  5. Jokes & Fun
- **Fallback Responses**: Returns helpful fallback prompts when no rule or keyword matches.

## Project Structure

```text
rule-based-chatbot/
├── intents.py        # Regex rules, keyword-to-intent mappings, and fallbacks
├── chatbot.py        # Preprocessing, pattern matching, and intent scoring
├── main.py           # Interactive CLI chat loop
├── test_chatbot.py   # Unit tests for rules, topics, and fallbacks
└── README.md
```

## Run & Test

```bash
python main.py
python -m unittest test_chatbot.py
```
