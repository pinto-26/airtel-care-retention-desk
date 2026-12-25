
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from guards import guard
from rag import build_chunks, answer_question
from mock_llm import FALLBACK, REFUSAL


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"


st.set_page_config(
    page_title="Care Desk Console",
    page_icon="📞",
    layout="centered"
)


@st.cache_resource
def load_chunk_store():
    """Load and cache the selected retrieval configuration."""

    articles = pd.read_csv(DATA / "kb_articles.csv")

    with open(OUTPUTS / "rag_choice.json", encoding="utf-8") as f:
        choice = json.load(f)

    chunks = build_chunks(articles, choice["strategy"])

    from rag import np, hash_embed

    embeddings = np.array([
        hash_embed(chunk["text"])
        for chunk in chunks
    ])

    return chunks, embeddings, choice


# Initialize session history
if "history" not in st.session_state:
    st.session_state.history = []


# Load cached retrieval data
chunks, embeddings, choice = load_chunk_store()


# Application title
st.title("Customer Care Desk")
st.caption("Grounded customer support assistant")


# Question input
question = st.text_input(
    "Ask the care desk",
    key="question"
)

if st.button("Ask", key="ask"):
    decision = guard(question)

    if decision != "allow":
        outcome = f"Blocked: {decision}"
        st.warning(outcome)

    else:
        answer = answer_question(
            question=question,
            chunks=chunks,
            embeddings=embeddings,
            k=choice["k"],
            threshold=choice["threshold"]
        )

        if answer in (FALLBACK, REFUSAL):
            outcome = answer
            st.error(answer)
        else:
            outcome = answer
            st.success(answer)

    # Record every question and its outcome
    st.session_state.history.append({
        "question": question,
        "outcome": outcome
    })


# Sidebar history
st.sidebar.title("Conversation History")

for index, entry in enumerate(st.session_state.history, start=1):
    st.sidebar.markdown(f"**Question {index}:** {entry['question']}")
    st.sidebar.markdown(f"**Outcome:** {entry['outcome']}")
    st.sidebar.divider()
