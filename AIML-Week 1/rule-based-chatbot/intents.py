"""Pattern-matching rules, keyword-to-intent mappings, and fallback responses."""

# Regex rules with capture groups for personalized pattern-matching replies
PATTERN_RULES = [
    (
        r"\b(?:my name is|call me)\s+([a-zA-Z]+)\b",
        "name_intro",
        [
            "Nice to meet you, {0}! How can I help you today?",
            "Hello {0}! What would you like to talk about?",
        ],
    ),
    (
        r"\bi feel\s+(happy|great|good|excited|awesome)\b",
        "mood_positive",
        [
            "Glad to hear you're feeling {0}! What's going well today?",
        ],
    ),
    (
        r"\bi feel\s+(sad|tired|stressed|bored|down)\b",
        "mood_negative",
        [
            "Sorry you're feeling {0}. Taking a short break or talking it out can help!",
        ],
    ),
    (
        r"\b(?:what is|what's) your name\b|\bwho are you\b",
        "bot_identity",
        [
            "I'm PyBot, a simple rule-based chatbot built with Python and Regex!",
        ],
    ),
]

# Keyword mapping for intent recognition across 4 main topics (+ greetings/farewell)
INTENTS = {
    # Topic 1: Greetings & Farewell
    "greeting": {
        "keywords": ["hello", "hi", "hey", "good morning", "good evening", "greetings"],
        "responses": [
            "Hi there! How can I help you today?",
            "Hello! Feel free to ask about Python, study tips, weather, or jokes.",
        ],
    },
    "goodbye": {
        "keywords": ["bye", "goodbye", "see you", "exit", "quit"],
        "responses": [
            "Goodbye! Have a great day!",
            "See you later! Keep learning!",
        ],
    },
    # Topic 2: Python & Coding Help
    "python_coding": {
        "keywords": ["python", "code", "coding", "regex", "loop", "function", "bug", "error", "programming"],
        "responses": [
            "Python is great for beginners! Are you working with loops, functions, or regex?",
            "Tip: Break coding problems into small functions and test each piece step by step.",
        ],
    },
    # Topic 3: Study & Productivity Tips
    "study_tips": {
        "keywords": ["study", "exam", "learn", "learning", "focus", "notes", "homework", "practice"],
        "responses": [
            "Try the Pomodoro technique: 25 minutes of focused study followed by a 5-minute break.",
            "Active recall and building small projects are the best ways to remember what you study!",
        ],
    },
    # Topic 4: Weather & Daily Chat
    "weather": {
        "keywords": ["weather", "rain", "sunny", "hot", "cold", "temperature", "forecast", "climate"],
        "responses": [
            "I don't have live weather sensors, so I can't check outside—hope it's pleasant where you are!",
            "Whether it's sunny or rainy, it's always good weather for writing some Python!",
        ],
    },
    # Topic 5: Entertainment & Jokes
    "jokes": {
        "keywords": ["joke", "funny", "laugh", "humor", "bored", "fun"],
        "responses": [
            "Why do programmers prefer dark mode? Because light attracts bugs!",
            "Why did the Python programmer wear glasses? Because they couldn't C!",
        ],
    },
    "help": {
        "keywords": ["help", "topics", "menu", "what can you do"],
        "responses": [
            "I can chat about Python/coding, study tips, weather, and tell jokes. You can also introduce yourself!",
        ],
    },
}

FALLBACK_RESPONSES = [
    "I'm not sure I understood that. Could you rephrase it?",
    "Hmm, I don't have a rule for that yet. Ask me about Python, study tips, weather, or a joke!",
    "Interesting! Try asking something with keywords like 'python', 'study', 'weather', or 'joke'.",
]
