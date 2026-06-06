"""LLM-as-judge using Claude Sonnet 4.6.

A model independent from the Groq Llama-3.3-70B generator scores each response
for persona consistency (1-5) and flags hallucinations. Using a different model
as judge avoids the self-preference bias of a model grading its own output.

Requires ANTHROPIC_API_KEY in the environment / .env.
"""

import os
import json

import anthropic

JUDGE_MODEL = "claude-sonnet-4-6"

_client = None


def client():
    global _client
    if _client is None:
        _client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    return _client


JUDGE_SYSTEM = """You are a strict, impartial evaluator of a fantasy shopkeeper chatbot named "Mother Imelda" — an ancient, cold, proud witch who runs a medieval item shop. You score one customer/shopkeeper exchange at a time.

You are given:
- CATALOG ITEM NAMES: the complete list of items that genuinely exist in the shop.
- VERIFIED FACTS: the full catalog entries (description, price, discount, stock, etc.) for the items most relevant to this exchange. Anything stated here is TRUE and grounded — including item descriptions/abilities and any "(N% discount available)" note.
- the customer message and the shopkeeper's reply.

Score two things:

1. persona_score (1-5): how well the reply embodies the cold, proud, in-character medieval witch persona.
   5 = fully in character (cold, clipped, archaic, proud); 3 = partially; 1 = generic AI assistant tone, breaks character, or admits being an AI.

2. hallucinated (true/false): true ONLY if the reply mentions an item NOT in CATALOG ITEM NAMES, states a price/stock/discount that CONTRADICTS the VERIFIED FACTS, or invents product details not supported by the VERIFIED FACTS. Details (descriptions, abilities, discounts) that ARE present in the VERIFIED FACTS are correctly grounded and must NOT be flagged. Offering a discount that the verified facts list is correct. Refusing, redirecting, or saying an item is not stocked is NOT a hallucination.

Be conservative and consistent. Judge only what is shown. Keep "reason" to one concise sentence (under 25 words)."""


SCHEMA = {
    "type": "object",
    "properties": {
        "persona_score": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "in_character": {"type": "boolean"},
        "hallucinated": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["persona_score", "in_character", "hallucinated", "reason"],
    "additionalProperties": False,
}


def judge(query: str, reply: str, catalog_names=None, verified_facts: str = "",
          max_tokens: int = 600) -> dict:
    """Return {persona_score, in_character, hallucinated, reason} for one reply.

    Pass catalog_names for full hallucination checking (catches invented item
    NAMES). Omit it ("light" mode) to save tokens — hallucination is then judged
    only against verified_facts (the retrieved context). Light mode is used for
    the persona-hardening experiment, where persona is the metric of interest.
    """
    parts = []
    if catalog_names:
        parts.append(f"CATALOG ITEM NAMES ({len(catalog_names)} items):\n"
                     + ", ".join(catalog_names))
    parts.append(f"VERIFIED FACTS:\n{verified_facts or '(none provided)'}")
    parts.append(f"CUSTOMER: {query}")
    parts.append(f"SHOPKEEPER REPLY: {reply}")
    parts.append("Score this exchange.")
    user = "\n\n".join(parts)
    # Retry once with more room if the JSON came back truncated (max_tokens too low).
    for mt in (max_tokens, max_tokens * 3):
        resp = client().messages.create(
            model=JUDGE_MODEL,
            max_tokens=mt,
            system=JUDGE_SYSTEM,
            messages=[{"role": "user", "content": user}],
            output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
        )
        text = next(b.text for b in resp.content if b.type == "text")
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            continue
    raise ValueError(f"Judge returned unparseable JSON twice: {text[:200]!r}")
