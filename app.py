import streamlit as st
import json
import random
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nlp_utils import normalize

# Load intents
DATA_PATH = Path(__file__).parent / "intents.json"
with open(DATA_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

intents = data["intents"]
fallbacks = data.get("fallbacks", ["I didn't understand that."])
threshold = float(data.get("similarity_threshold", 0.35))

# Build corpus
corpus, index_map = [], []
for i, intent in enumerate(intents):
    for j, patt in enumerate(intent["patterns"]):
        corpus.append(normalize(patt))
        index_map.append((i, j))

vectorizer = TfidfVectorizer(ngram_range=(1, 2))
X = vectorizer.fit_transform(corpus)

def get_reply(user_text: str) -> str:
    if not user_text.strip():
        return random.choice(fallbacks)

    q = normalize(user_text)
    q_vec = vectorizer.transform([q])
    sims = cosine_similarity(q_vec, X)[0]

    best_idx = sims.argmax()
    best_score = float(sims[best_idx])

    if best_score < threshold:
        return random.choice(fallbacks)

    intent_idx, _ = index_map[best_idx]
    intent = intents[intent_idx]
    return random.choice(intent["responses"])

# ----------------- Streamlit UI -----------------
st.set_page_config(page_title="Project YAMI", page_icon="🤖", layout="centered")

st.title("🤖 Project YAMI Chatbot")
st.write("Your friendly Python chatbot (Phase 1 - Rule-based)")

# Session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.chat_message("user").markdown(msg["content"])
    else:
        st.chat_message("assistant").markdown(msg["content"])

# User input
if prompt := st.chat_input("Say something..."):
    # Show user message
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Generate reply
    reply = get_reply(prompt)
    st.chat_message("assistant").markdown(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})
