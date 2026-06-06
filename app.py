import os
import streamlit as st
from groq import Groq
from dotenv import load_dotenv

from rag_core import Retriever
# Use the hardened persona: same grounding rules, stronger in-character voice.
# Validated by eval (persona 3.88->4.03 in-house, 3.77->4.32 external; no rise in hallucination).
from persona import HARDENED_PROMPT as SYSTEM_PROMPT, GEN_MODEL

load_dotenv()

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Retrieval settings — kept here so the demo and the eval harness can be compared.
RETRIEVAL_MODE = "hybrid"  # dense | bm25 | hybrid
TOP_K = 5

st.set_page_config(page_title="The Vault of Essence", page_icon="🧙‍♀️", layout="centered")
st.title("🧙‍♀️ The Vault of Essence")
st.caption("*You dare enter my shop, do you? Speak your need.*")

@st.cache_resource
def load_retriever():
    return Retriever()

retriever = load_retriever()

if "messages" not in st.session_state:
    st.session_state.messages = []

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

    messages_for_groq = [{"role": "system", "content": system_content}]
    for m in st.session_state.messages[-6:]:
        messages_for_groq.append({"role": m["role"], "content": m["content"]})

    with st.chat_message("assistant"):
        with st.spinner("*Mother Imelda narrows her eyes...*"):
            response = groq_client.chat.completions.create(
                model=GEN_MODEL,
                messages=messages_for_groq,
            )
            reply = response.choices[0].message.content.strip()
        st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.rerun()