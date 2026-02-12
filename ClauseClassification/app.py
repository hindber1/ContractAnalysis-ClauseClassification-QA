 # -*- coding: utf-8 -*-
 """
 =============================================================================
 CLAUSE CLASSIFICATION — WEB APP
 =============================================================================
 Run: streamlit run app.py
 =============================================================================
 """

 from pathlib import Path
 import json

 import streamlit as st
 import torch
 from transformers import AutoTokenizer, AutoModelForSequenceClassification
 import pdfplumber

 # -----------------------------------------------------------------------------
 # CONFIG
 # -----------------------------------------------------------------------------

 DEFAULT_MODEL_DIR = "outputs/clause_classifier"
 MAX_LENGTH = 256


 # -----------------------------------------------------------------------------
 # MODEL LOADING
 # -----------------------------------------------------------------------------

 @st.cache_resource
 def load_model(model_dir: str):
     """Load tokenizer, model, and label2id from saved pipeline output."""
     path = Path(model_dir)
     if not path.exists():
         return None, None, None
     tokenizer = AutoTokenizer.from_pretrained(str(path))
     model = AutoModelForSequenceClassification.from_pretrained(str(path))
     label2id_path = path / "label2id.json"
     if not label2id_path.exists():
         return tokenizer, model, None
     with open(label2id_path) as f:
         label2id = json.load(f)
     id2label = {int(v): k for k, v in label2id.items()}
     return tokenizer, model, id2label


 def predict_clause(tokenizer, model, id2label, text: str, device: str):
     """Predict clause category and return label and logits for top-k."""
     if not text or not text.strip():
         return None, None
     enc = tokenizer(
         text.strip(),
         max_length=MAX_LENGTH,
         padding="max_length",
         truncation=True,
         return_tensors="pt",
     )
     enc = {k: v.to(device) for k, v in enc.items()}
     model.eval()
     with torch.no_grad():
         out = model(**enc)
     logits = out.logits[0].cpu().numpy()
     pred_id = int(logits.argmax())
     label = id2label.get(pred_id, f"Class_{pred_id}")
     # Softmax for probabilities
     probs = torch.softmax(out.logits, dim=1)[0].cpu().numpy()
     top_k = 5
     top_indices = probs.argsort()[-top_k:][::-1]
     top_labels = [(id2label.get(int(i), str(i)), float(probs[i])) for i in top_indices]
     return label, top_labels


 # -----------------------------------------------------------------------------
 # PDF UTILITIES
 # -----------------------------------------------------------------------------

 def extract_text_from_pdf(uploaded_file) -> str:
     """Extract raw text from a PDF using pdfplumber."""
     if uploaded_file is None:
         return ""
     try:
         with pdfplumber.open(uploaded_file) as pdf:
             pages_text = []
             for page in pdf.pages:
                 txt = page.extract_text() or ""
                 pages_text.append(txt)
         return "\n\n".join(pages_text)
     except Exception:
         return ""


 def split_into_clauses(text: str) -> list[str]:
     """
     Very simple clause splitter:
     - Split on double newlines or '.\n'
     - Keep reasonably long chunks only.
     """
     if not text:
         return []

     # Normalize newlines
     norm = text.replace("\r\n", "\n").replace("\r", "\n")

     # First split on blank lines
     raw_chunks = [c.strip() for c in norm.split("\n\n") if c.strip()]
     clauses: list[str] = []
     for chunk in raw_chunks:
         # Further split long paragraphs on sentence boundaries
         pieces = []
         current = []
         for sentence in chunk.split(". "):
             current.append(sentence)
             joined = ". ".join(current).strip()
             if len(joined) >= 300:  # long enough, cut here
                 pieces.append(joined)
                 current = []
         if current:
             pieces.append(". ".join(current).strip())

         for p in pieces:
             if len(p) >= 80:  # drop very short fragments
                 clauses.append(p)

     return clauses


 # -----------------------------------------------------------------------------
 # STREAMLIT UI
 # -----------------------------------------------------------------------------

 def main():
     st.set_page_config(page_title="Clause Classification", page_icon="📜", layout="wide")
     st.title("📜 Clause Classification")
     st.markdown("Classify legal contract clauses into **41 CUAD categories** (e.g. termination, liability, confidentiality, governing law).")

     model_dir = st.sidebar.text_input("Model directory", value=DEFAULT_MODEL_DIR)
     tokenizer, model, id2label = load_model(model_dir)

     if model is None or id2label is None:
         st.warning(
             f"No saved model found at `{model_dir}`. "
             "Run the pipeline first: `python clause_classification_pipeline.py`"
         )
         st.info("After training, the model will be saved in `outputs/clause_classifier/`.")
         return

     device = "cuda" if torch.cuda.is_available() else "cpu"
     model = model.to(device)

     tab_text, tab_pdf = st.tabs(["Single clause", "PDF upload"])

     # ----- Tab 1: manual text input -----
     with tab_text:
         clause_text = st.text_area(
             "Paste clause text",
             height=220,
             placeholder="e.g. This Agreement shall be governed by and construed in accordance with the laws of the State of New York...",
         )

         if st.button("Classify clause"):
             if not clause_text or not clause_text.strip():
                 st.error("Please enter some clause text.")
             else:
                 label, top_labels = predict_clause(tokenizer, model, id2label, clause_text, device)
                 if label is None:
                     st.error("Could not run prediction.")
                 else:
                     st.success(f"**Predicted category:** {label}")
                     st.subheader("Top 5 categories")
                     for cat, prob in top_labels:
                         st.write(f"**{cat}** — {prob:.1%}")
                         st.progress(prob)

     # ----- Tab 2: PDF upload -----
     with tab_pdf:
         st.subheader("Upload a contract PDF")
         uploaded_pdf = st.file_uploader("Choose a PDF file", type=["pdf"])

         if uploaded_pdf is not None:
             if st.button("Extract & classify clauses"):
                 raw_text = extract_text_from_pdf(uploaded_pdf)
                 if not raw_text.strip():
                     st.error("Could not extract text from this PDF.")
                 else:
                     clauses = split_into_clauses(raw_text)
                     if not clauses:
                         st.warning("No sufficiently long clauses were extracted from the PDF.")
                     else:
                         st.write(f"Found **{len(clauses)}** clause-like segments.")
                         results = []
                         for idx, clause in enumerate(clauses, start=1):
                             label, top_labels = predict_clause(tokenizer, model, id2label, clause, device)
                             if label is None:
                                 continue
                             results.append((idx, label, top_labels, clause))

                         # Display in an expandable list
                         for idx, label, top_labels, clause in results:
                             with st.expander(f"Clause {idx}: {label}"):
                                 st.markdown(f"**Predicted category:** {label}")
                                 st.markdown("**Top 5 categories:**")
                                 for cat, prob in top_labels:
                                     st.write(f"- **{cat}** — {prob:.1%}")
                                 st.markdown("---")
                                 st.text(clause)

     st.sidebar.markdown("---")
     st.sidebar.markdown("### Categories (41)")
     if id2label:
         for i in sorted(id2label.keys()):
             st.sidebar.caption(id2label[i])


 if __name__ == "__main__":
     main()

