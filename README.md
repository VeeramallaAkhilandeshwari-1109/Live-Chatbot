# Live Chatbot

An interactive Live Chatbot built with **Python**, **NLTK**, **Scikit-Learn (TF-IDF + Cosine Similarity)**, and a responsive web interface.

## Features

- **6-Step NLP Pipeline**
  1. Import libraries (`numpy`, `scikit-learn`, `nltk`)
  2. NLTK setup (`punkt`, `punkt_tab`, `wordnet`, `omw-1.4`)
  3. Case normalization (lowercasing)
  4. Noise & punctuation removal + WordNet lemmatization
  5. TF-IDF vectorization & cosine similarity matching
  6. Response generation with greeting, identity, thanks, farewell, and fallback intents
- **Live Web UI** (`app.py` + `static/index.html`)
  - Real-time chat with suggested prompt chips
  - **Pipeline Inspector** displaying last intent, cosine similarity score, corpus size, and normalized tokens
  - View saved demo output at `/output` and download chat transcripts
- **Customizable Knowledge Base** — edit `corpus.txt` to tailor the chatbot to any domain.
- **Notebook & CLI** — includes runnable `chatbot_code.ipynb` and terminal chat mode (`python chatbot_engine.py`).

## Quick Start (Local)

```bash
pip install -r requirements.txt
python -c "import nltk; [nltk.download(p, quiet=True) for p in ('punkt', 'punkt_tab', 'wordnet', 'omw-1.4')]"
python app.py
```

Open `http://127.0.0.1:8000` in your browser (or `http://127.0.0.1:8000/output` for the saved demo output).

### CLI & Demo Mode

```bash
python chatbot_engine.py          # Interactive terminal chat
python chatbot_engine.py --demo   # Run scripted demo and save sample_output.txt
```

## Deploy

### One-Click Backend Deploy (Render)

Deploy the full Python + NLTK + Scikit-Learn server using the included `render.yaml`:

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/VeeramallaAkhilandeshwari-1109/Live-Chatbot)

### Static Preview (GitHub Pages)

The `docs/` folder provides a live static preview running TF-IDF + cosine similarity directly in the browser using the same `corpus.txt` knowledge base.

## Project Structure

- `app.py` — HTTP server serving the chat UI, `/api/chat`, `/api/info`, `/health`, and `/output`
- `chatbot_engine.py` — NLTK preprocessing + Scikit-Learn TF-IDF cosine-similarity engine
- `corpus.txt` — Editable knowledge base (36 sentences)
- `static/index.html` — Live chatbot web UI
- `chatbot_code.ipynb` — Complete runnable 6-step Jupyter notebook
- `sample_output.txt` — Saved sample demo output
- `requirements.txt`, `Procfile`, `render.yaml` — Cloud deployment configuration
