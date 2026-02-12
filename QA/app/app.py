# app.py
from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from src.config import TrainConfig, InferenceConfig, build_paths
from src.inference import load_reader, answer_question
from src.utils import normalize_text


# ---------------- Page config ----------------
st.set_page_config(
    page_title="Legal Contract Analysis",
    layout="centered"
)

st.title("📄 Legal Contract Analysis")
st.caption("Extractive Question Answering for Legal Contracts")


# ---------------- Load model once ----------------
@st.cache_resource
def load_model():
    paths = build_paths()
    model_dir = paths.models_dir / "baseline_reader" / "final"

    tokenizer, model = load_reader(model_dir)

    train_cfg = TrainConfig(max_length=384, doc_stride=128)
    infer_cfg = InferenceConfig(null_threshold=0.0)

    return tokenizer, model, train_cfg, infer_cfg


try:
    tokenizer, model, train_cfg, infer_cfg = load_model()
except Exception as e:
    st.error("Model could not be loaded.")
    st.stop()


# ---------------- UI ----------------
st.subheader("Contract")

uploaded_file = st.file_uploader(
    "Upload a contract (.pdf)",
    type=["pdf"],
    label_visibility="collapsed"
)

contract_text = ""
if uploaded_file is not None:
    contract_text = uploaded_file.read().decode("utf-8", errors="ignore")

st.subheader("Question")

question = st.text_input(
    "",
    placeholder="e.g. What is the governing law?",
    label_visibility="collapsed"
)

analyze = st.button("Analyze", use_container_width=True)


# ---------------- Inference ----------------
if analyze:
    context = normalize_text(contract_text)

    if not context or len(context) < 50:
        st.warning("Please upload a valid contract document.")
        st.stop()

    if not normalize_text(question):
        st.warning("Please enter a question.")
        st.stop()

    with st.spinner("Analyzing contract..."):
        result = answer_question(
            context=context,
            question=question,
            tokenizer=tokenizer,
            model=model,
            train_cfg=train_cfg,
            infer_cfg=infer_cfg,
        )

    st.divider()
    st.subheader("Result")

    if result["no_answer"]:
        st.error("NO ANSWER FOUND")
        confidence = 1.0 - min(1.0, result.get("confidence", 0.5))
        st.metric("Confidence", f"{confidence:.2f}")
        st.metric("Clause detected", "NO")
    else:
        st.success(result["answer"])
        confidence = min(1.0, result.get("confidence", 0.8))
        st.metric("Confidence", f"{confidence:.2f}")
        st.metric("Clause detected", "YES")
