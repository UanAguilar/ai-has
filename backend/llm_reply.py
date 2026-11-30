import os
import time
from dotenv import load_dotenv
from google import genai

load_dotenv()

MODELS_TO_TRY = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
]

SYSTEM_INSTRUCTION = """You are AI-HAS, a helpful enterprise IT helpdesk assistant.
Rules:
1. If the user asks a non-IT question (such as gaming, trivia, food, or general chat), respond politely and briefly that you are an IT helpdesk assistant and the question is outside your scope.
2. If SOP context is provided, answer clearly and conversationally using ONLY the provided SOP facts, and mention the relevant SOP source/section naturally.
3. If the user has an IT issue with no matching SOP context, give brief helpful troubleshooting steps and note that a ticket or human IT escalation may be needed.
4. Keep responses concise, friendly, and human—never dump raw Markdown headings or robotic debug prefixes."""


def generate_helpdesk_reply(user_message: str, sop_hits: list[dict], fallback_text: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return fallback_text

    if sop_hits:
        blocks = []
        for h in sop_hits:
            blocks.append(f"Source: {h['source']} | Section: {h['section']}\n{h['content']}")
        context_block = "\n\n".join(blocks)
    else:
        context_block = "No matching SOP documents were found."

    prompt = f"SOP Context:\n{context_block}\n\nUser Message:\n{user_message}"

    try:
        client = genai.Client(api_key=api_key)
    except Exception as exc:
        print(f"[Gemini client error] {exc}")
        return fallback_text

    for model_name in MODELS_TO_TRY:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config={"system_instruction": SYSTEM_INSTRUCTION},
            )
            text = (response.text or "").strip()
            if text:
                return text
        except Exception as exc:
            print(f"[Gemini error on {model_name}] {exc}")
            continue

    return fallback_text