# Semantic Search (Live App)

**[Try the live app](https://veera-semantic-search.streamlit.app/)**

Search a set of documents by meaning instead of matching words. Paste your own documents (one per line) and ask questions.

## How it works
1. Every document is converted into 384 numbers (an embedding) by the model all-MiniLM-L6-v2
2. The question is embedded with the same model
3. Cosine similarity compares the question with every document
4. The top matches above a minimum score are shown, otherwise the app says "No good match found"

## Example
Query: "I want my money back"
- Semantic search: top result was the refund policy (score 0.39)
- Keyword search: found nothing, because none of the words appear in the documents

## What I learned
- "Money back" and "refund policy" scored 0.50 with no shared words, while "money back" and "the weather is sunny" scored 0.04
- Scores are not percentages: compare them within one search, not across different tests
- Search always returns a "best" result, even when nothing matches, so a minimum score threshold is needed. My test query "What is the capital of France?" scored [0.09], so I set the default threshold to [0.0]
- Embeddings are cached so documents are not re-processed on every click

## Limitations
- Small model: it can rank loosely related text high
- The threshold is chosen by hand from a few tests, not tuned on a large set
- Works best with short, single-idea documents

## Run locally
pip install -r requirements.txt
streamlit run app.py

## Tools
Python, sentence-transformers, PyTorch (CPU), Streamlit, Streamlit Community Cloud
