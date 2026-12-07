"""Send one chat message through SafeRoute using the official OpenAI SDK.

Start the server first, then run from the repo root:
    uv run --project api python scripts/try_saferoute.py
"""

from openai import OpenAI

# SafeRoute holds the real Groq key; apps don't need one yet (per-app keys come in Phase 1).
client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed-yet")

completion = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[{"role": "user", "content": "In one sentence, what is an API gateway?"}],
)

print("Model:", completion.model)
print("Reply:", completion.choices[0].message.content)
print("Tokens:", completion.usage)
