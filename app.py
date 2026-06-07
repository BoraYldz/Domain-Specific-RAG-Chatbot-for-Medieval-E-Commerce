import os
import io
import base64
import asyncio
import streamlit as st
import anthropic
import edge_tts
import re
from groq import Groq
from dotenv import load_dotenv
from rag_core import Retriever
from persona import HARDENED_PROMPT as SYSTEM_PROMPT, GEN_MODEL

load_dotenv()

# ── CLAUDE API TOGGLE
USE_CLAUDE = True   # True = Claude API | False = Groq (free)


claude_client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY")) if USE_CLAUDE else None
groq_client   = Groq(api_key=os.getenv("GROQ_API_KEY")) if not USE_CLAUDE else None

CLAUDE_MODEL = "claude-sonnet-4-6"
GROQ_MODEL   = GEN_MODEL  # from persona.py — llama-3.3-70b-versatile

RETRIEVAL_MODE = "hybrid" # dense | bm25 | hybrid
TOP_K = 12

st.set_page_config(page_title="The Vault of Essence", page_icon="🧙‍♀️", layout="centered")
st.title("🧙‍♀️ The Vault of Essence")
st.caption("*You dare enter my shop, do you? Speak your need.*")

@st.cache_resource
def load_retriever():
    return Retriever()

retriever = load_retriever()

# Voice settings (edge-tts — free neural TTS, no API key). Mature British female,
# slowed + lowered for a cold, ancient tone. Try other voices:
#   en-GB-LibbyNeural, en-GB-MaisieNeural, en-IE-EmilyNeural (Irish), en-US-AriaNeural
VOICE = "en-IE-EmilyNeural"
VOICE_RATE = "-12%"    # slower = older/colder
VOICE_PITCH = "-12Hz"  # lower = colder

async def _synthesize(text):
    communicate = edge_tts.Communicate(text, VOICE, rate=VOICE_RATE, pitch=VOICE_PITCH)
    buf = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            buf.write(chunk["data"])
    return buf.getvalue()

def clean_for_tts(text: str) -> str:
    """Cleans markdown formatting and tweaks pronunciation for TTS."""
    
    # Remove all asterisks (handles *, **, ***)
    text = re.sub(r'\*+', '', text)
    # Remove underscores if you ever use them for italics (e.g., _sigh_)
    text = re.sub(r'_+', '', text)
    
    # Replace "Hmph" with "Humph" so the TTS pronounces it as a scoff 
    # rather than spelling it out. re.IGNORECASE handles Hmph, hmph, HMPH.
    text = re.sub(r'\bhmph\b', 'humph', text, flags=re.IGNORECASE)
    
    # Optional: Catch other common vowel-less sighs Mother Imelda might use
    text = re.sub(r'\btch\b', 'tsk', text, flags=re.IGNORECASE)
    text = re.sub(r'\bshh\b', 'shush', text, flags=re.IGNORECASE)
    
    return text

def speak(text: str):
    try:
        # clean_for_tts strips the markdown and fixes pronunciation
        cleaned_text = clean_for_tts(text)
        return asyncio.run(_synthesize(cleaned_text)) or None
    except Exception:
        return None

def autoplay_audio(audio_bytes):
    b64 = base64.b64encode(audio_bytes).decode("utf-8")
    st.html(f"""
    <audio autoplay style="display:none">
        <source src="data:audio/mpeg;base64,{b64}" type="audio/mpeg">
    </audio>
    """)

def generate_reply(system_content, messages):
    if USE_CLAUDE:
        response = claude_client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=1024,
            system=system_content,
            messages=messages,
        )
        return response.content[0].text.strip()
    else:
        groq_messages = [{"role": "system", "content": system_content}] + messages
        response = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=groq_messages,
        )
        return response.choices[0].message.content.strip()

# Session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "voice_on" not in st.session_state:
    st.session_state.voice_on = True
if "pending_audio" not in st.session_state:
    st.session_state.pending_audio = None

# Play pending audio
if st.session_state.pending_audio:
    autoplay_audio(st.session_state.pending_audio)
    st.session_state.pending_audio = None

# Voice toggle
col1, col2 = st.columns([10, 1])
with col2:
    icon = "🔊" if st.session_state.voice_on else "🔇"
    if st.button(icon, help="Toggle Imelda's voice"):
        st.session_state.voice_on = not st.session_state.voice_on
        st.rerun()

# Chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Speak to Mother Imelda..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    results = retriever.retrieve(prompt, k=TOP_K, mode=RETRIEVAL_MODE)
    inventory_context = "\n\n".join(r["text"] for r in results)
    system_content = SYSTEM_PROMPT + f"\n\nCURRENT INVENTORY CONTEXT:\n{inventory_context}"

    claude_messages = []
    for m in st.session_state.messages[-6:]:
        claude_messages.append({"role": m["role"], "content": m["content"]})

    with st.chat_message("assistant"):
        with st.spinner("*Mother Imelda narrows her eyes...*"):
            reply = generate_reply(system_content, claude_messages)
            audio = speak(reply) if st.session_state.voice_on else None
        st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
    if audio:
        st.session_state.pending_audio = audio
    st.rerun()