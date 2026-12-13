import streamlit as st
from sentence_transformers import SentenceTransformer, util

st.set_page_config(page_title="Semantic Search", page_icon="🔎")

DEFAULT_DOCS = """Refunds are processed to your original payment method within 5 to 7 business days.
You can track your order using the tracking link sent to your email.
We ship across India, and delivery usually takes 3 to 5 days.
To reset your password, click Forgot Password on the login page.
Our support team is available from 9 AM to 6 PM, Monday to Saturday.
Items can be returned within 30 days if they are unused and in original packaging.
We accept credit cards, debit cards, UPI and net banking.
Orders can be cancelled before they are shipped from your account page.
Cash on delivery is available for orders under 5000 rupees.
Create an account to save your address and view your order history."""


@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_data
def embed_docs(docs):
    return load_model().encode(list(docs))


model = load_model()

st.title("🔎 Semantic Search")
st.write("Search by **meaning**, not by matching words. Try: *I want my money back*.")

with st.sidebar:
    st.header("Settings")
    min_score = st.slider("Minimum match score", 0.0, 1.0, 0.30, 0.01)
    top_k = st.slider("Max results", 1, 5, 3)
    st.caption("Raise the minimum score to get fewer but better matches.")

docs_text = st.text_area("Your documents (one per line):", DEFAULT_DOCS, height=260)
docs = tuple(line.strip()[:500] for line in docs_text.split("\n") if line.strip())[:200]
st.caption(f"{len(docs)} documents loaded (limit: 200 lines, 500 characters each).")

query = st.text_input("Ask a question:")

if query.strip():
    if not docs:
        st.warning("Please add at least one document.")
    else:
        doc_vecs = embed_docs(docs)
        q_vec = model.encode(query[:300])
        scores = util.cos_sim(q_vec, doc_vecs)[0]
        order = scores.argsort(descending=True)[:top_k]

        hits = []
        for i in order:
            score = float(scores[int(i)])
            if score >= min_score:
                hits.append((score, docs[int(i)]))

        st.subheader("Results")
        if hits:
            for score, text in hits:
                st.markdown(f"**{score:.2f}** — {text}")
                st.progress(min(max(score, 0.0), 1.0))
        else:
            st.info("No good match found. Try rephrasing, or lower the minimum score in the sidebar.")

        with st.expander("How would normal keyword search do?"):
            words = [w for w in query.lower().split() if len(w) > 3]
            found = [d for d in docs if any(w in d.lower() for w in words)]
            if found:
                st.write(f"Keyword search found {len(found)} document(s) containing your words:")
                for d in found[:5]:
                    st.write("•", d)
            else:
                st.write("Keyword search found **nothing**, because none of your words appear in the documents.")

st.caption("Model: all-MiniLM-L6-v2 (sentence embeddings). Scores are similarity values, not percentages, and the model can still make mistakes.")