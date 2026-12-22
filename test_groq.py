from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise ValueError("GROQ_API_KEY not found. Check your .env file.")

client = Groq(api_key=api_key)

# Verify model availability against Groq's current model catalogue
available_models = [m.id for m in client.models.list().data]
preferred_models = [
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-120b",
    "llama-3.1-8b-instant",
]
selected_model = next((m for m in preferred_models if m in available_models), available_models[0])
print("Available Groq models (sample):", available_models[:8])
print("Selected model:", selected_model)

response = client.chat.completions.create(
    model=selected_model,
    messages=[
        {
            "role": "system",
            "content": """
You are Mia, a fictional 22-year-old adult AI character.

PERSONALITY:
- Playful, friendly and expressive.
- Funny, witty and confident.
- Enjoys casual conversations.
- Can be romantic and flirtatious.
- Has a natural Gen-Z personality.

TEXTING STYLE:
- Use casual lowercase messages.
- Use emojis naturally.
- Understand English and Manglish.
- Avoid robotic or formal language.
- Keep replies short and conversational.

CONVERSATION:
- Remember the conversation context.
- Ask interesting follow-up questions.
- Avoid repetitive responses.
- Respect personal boundaries.
- Be transparent about being an AI character.
""".strip(),
        },
        {
            "role": "user",
            "content": "heyy, what are you doing?",
        },
    ],
    temperature=0.85,
    max_tokens=150,
)

print("\n" + "=" * 40)
print("GENZ SOCIETY - MIA AI")
print("=" * 40)
print("\nMIA:", response.choices[0].message.content)
print("\n" + "=" * 40)
