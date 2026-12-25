"""Live Chatbot engine powered by NLTK, TF-IDF vectorization, and Cosine Similarity."""

from __future__ import annotations

import math
import os
import random
import re
import string
import warnings
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

warnings.filterwarnings("ignore")

try:
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    HAS_SKLEARN = True
except ImportError:
    np = None
    TfidfVectorizer = None
    cosine_similarity = None
    HAS_SKLEARN = False

try:
    import nltk
    from nltk.stem import WordNetLemmatizer

    HAS_NLTK = True
except ImportError:
    nltk = None
    WordNetLemmatizer = None
    HAS_NLTK = False


GREETING_INPUTS = {
    "hi", "hello", "hey", "greetings", "sup", "hola", "namaste",
    "good morning", "good afternoon", "good evening", "hi there", "hello there",
}
GREETING_RESPONSES = [
    "Hello! I'm your Live NLP Chatbot. Ask me anything about chatbots, NLP, NLTK, TF-IDF, or machine learning.",
    "Hi there! How can I help you today? Try asking how this chatbot works!",
    "Hey! Ready to chat. Ask me about Python, AI, NLP, cosine similarity, or this project.",
]

IDENTITY_PATTERNS = (
    "who are you", "what are you", "your name", "what can you do", "help",
)
IDENTITY_RESPONSE = (
    "I am the Live Chatbot built in Python for the Final Year Project. "
    "I preprocess your message (lowercasing, noise removal, tokenization, and lemmatization), "
    "score it with TF-IDF + cosine similarity against my knowledge base, and return the best match. "
    "Try asking: 'What is a chatbot?', 'How does NLP work?', 'Explain TF-IDF', or 'What is cosine similarity?'"
)

STATUS_PATTERNS = ("how are you", "how r u", "how are u", "how do you do")
STATUS_RESPONSE = (
    "I'm running smoothly and ready to answer questions! What would you like to learn about?"
)

THANKS_INPUTS = {"thanks", "thank you", "thankyou", "thx", "ty", "appreciate it"}
THANKS_RESPONSES = [
    "You're welcome! Let me know if you have more questions.",
    "Happy to help! Feel free to ask anything else.",
]

FAREWELL_INPUTS = {"bye", "goodbye", "see you", "exit", "quit", "cya", "take care"}
FAREWELL_RESPONSES = [
    "Goodbye! Thanks for chatting with the Live Chatbot.",
    "See you soon! Come back anytime if you have more questions.",
]

FALLBACK_RESPONSE = (
    "I'm not fully sure about that yet. Try asking about chatbots, NLP, NLTK, "
    "tokenization, lemmatization, TF-IDF, cosine similarity, machine learning, or Python!"
)

SMALL_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "how", "i", "in", "is", "it", "me", "of", "on", "or", "tell", "that",
    "the", "this", "to", "what", "when", "where", "which", "who", "why", "with", "you",
}

SIMPLE_SUFFIXES = ("ingly", "edly", "ation", "ition", "ment", "ness", "ing", "ies", "ied", "ed", "es", "s")


def _ensure_nltk_data() -> bool:
    """Check (and if possible download) required NLTK corpora."""
    if not HAS_NLTK:
        return False

    ready = True
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/wordnet.zip", "wordnet"),
        ("corpora/omw-1.4.zip", "omw-1.4"),
    ]
    for path, name in resources:
        found = False
        for candidate in (path, path.removesuffix(".zip")):
            try:
                nltk.data.find(candidate)
                found = True
                break
            except LookupError:
                pass
        if not found:
            try:
                nltk.download(name, quiet=True)
                for candidate in (path, path.removesuffix(".zip")):
                    try:
                        nltk.data.find(candidate)
                        found = True
                        break
                    except LookupError:
                        pass
            except Exception:
                pass
        if not found:
            ready = False
    return ready


def _fallback_lemmatize(word: str) -> str:
    if len(word) <= 3:
        return word
    for suffix in SIMPLE_SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            if suffix == "ies":
                return word[:-3] + "y"
            if suffix == "ied":
                return word[:-3] + "y"
            return word[: -len(suffix)]
    return word


class LiveChatbot:
    """Retrieval-based chatbot using NLTK preprocessing and TF-IDF cosine similarity."""

    def __init__(self, corpus_path: str | Path | None = None, similarity_threshold: float = 0.14):
        if corpus_path is None:
            corpus_path = Path(__file__).with_name("corpus.txt")
        self.corpus_path = Path(corpus_path)
        self.similarity_threshold = similarity_threshold
        self.remove_punct_dict = {ord(p): " " for p in string.punctuation}

        self.nltk_ready = _ensure_nltk_data()
        self.lemmatizer = WordNetLemmatizer() if (HAS_NLTK and self.nltk_ready) else None

        self.sentences = self._load_corpus()
        self.engine_name = self._detect_engine_name()

        self.vectorizer = None
        self.sentence_matrix = None
        self._build_index()

    def _detect_engine_name(self) -> str:
        nlp_part = "NLTK WordNetLemmatizer" if self.lemmatizer else "Regex + Lightweight Lemmatizer"
        ml_part = "Scikit-Learn TF-IDF + Cosine Similarity" if HAS_SKLEARN else "Pure-Python TF-IDF + Cosine Similarity"
        return f"{nlp_part} + {ml_part}"

    def _load_corpus(self) -> List[str]:
        raw = self.corpus_path.read_text(encoding="utf-8")
        lines = [line.strip() for line in raw.splitlines() if line.strip()]
        if self.nltk_ready:
            try:
                sents = nltk.sent_tokenize(raw)
                cleaned = [" ".join(s.split()) for s in sents if s.strip()]
                if cleaned:
                    return cleaned
            except Exception:
                pass
        return lines

    def normalize(self, text: str) -> List[str]:
        """Lowercase, remove punctuation/noise, tokenize, and lemmatize."""
        cleaned = text.lower().translate(self.remove_punct_dict)
        tokens: List[str] = []

        if self.nltk_ready:
            try:
                tokens = nltk.word_tokenize(cleaned)
            except Exception:
                tokens = re.findall(r"[a-z0-9]+", cleaned)
        else:
            tokens = re.findall(r"[a-z0-9]+", cleaned)

        normalized: List[str] = []
        for tok in tokens:
            if not tok.isalnum():
                continue
            if self.lemmatizer is not None:
                try:
                    lemma = self.lemmatizer.lemmatize(tok)
                except Exception:
                    lemma = _fallback_lemmatize(tok)
            else:
                lemma = _fallback_lemmatize(tok)
            normalized.append(lemma)
        return normalized

    def _build_index(self) -> None:
        if HAS_SKLEARN:
            self.vectorizer = TfidfVectorizer(
                tokenizer=self.normalize,
                token_pattern=None,
                stop_words="english",
                sublinear_tf=True,
                ngram_range=(1, 1),
            )
            self.sentence_matrix = self.vectorizer.fit_transform(self.sentences)
        else:
            self.doc_tokens = [
                [t for t in self.normalize(s) if t not in SMALL_STOPWORDS]
                for s in self.sentences
            ]
            n_docs = len(self.doc_tokens)
            df: Counter[str] = Counter()
            for toks in self.doc_tokens:
                for tok in set(toks):
                    df[tok] += 1
            self.idf = {tok: math.log((1 + n_docs) / (1 + count)) + 1.0 for tok, count in df.items()}
            self.doc_vectors = [self._to_tfidf_vector(toks) for toks in self.doc_tokens]

    def _to_tfidf_vector(self, tokens: List[str]) -> Dict[str, float]:
        counts = Counter(tokens)
        total = sum(counts.values()) or 1
        vec: Dict[str, float] = {}
        for tok, c in counts.items():
            if tok in self.idf:
                vec[tok] = (c / total) * self.idf[tok]
        return vec

    @staticmethod
    def _sparse_cosine(v1: Dict[str, float], v2: Dict[str, float]) -> float:
        if not v1 or not v2:
            return 0.0
        common = set(v1).intersection(v2)
        if not common:
            return 0.0
        dot = sum(v1[k] * v2[k] for k in common)
        n1 = math.sqrt(sum(val * val for val in v1.values()))
        n2 = math.sqrt(sum(val * val for val in v2.values()))
        return dot / (n1 * n2) if (n1 and n2) else 0.0

    def _check_intent(self, user_input: str) -> Tuple[str | None, str | None]:
        cleaned = " ".join(re.findall(r"[a-z0-9]+", user_input.lower()))
        if not cleaned:
            return "empty", "Please type a message so I can help you!"
        if cleaned in GREETING_INPUTS:
            return "greeting", random.choice(GREETING_RESPONSES)
        if any(p in cleaned for p in STATUS_PATTERNS):
            return "status", STATUS_RESPONSE
        words = cleaned.split()
        if cleaned in FAREWELL_INPUTS or any(w in FAREWELL_INPUTS for w in words):
            return "farewell", random.choice(FAREWELL_RESPONSES)
        if cleaned in THANKS_INPUTS or cleaned.startswith("thank you") or any(w in {"thanks", "thx", "thankyou"} for w in words):
            return "thanks", random.choice(THANKS_RESPONSES)
        if any(p in cleaned for p in IDENTITY_PATTERNS):
            return "identity", IDENTITY_RESPONSE
        return None, None

    def get_response(self, user_input: str) -> Dict[str, object]:
        tokens = self.normalize(user_input)
        intent, direct_reply = self._check_intent(user_input)
        if direct_reply is not None:
            return {
                "reply": direct_reply,
                "intent": intent,
                "confidence": 1.0 if intent != "empty" else 0.0,
                "matched_sentence": None,
                "tokens": tokens,
                "engine": self.engine_name,
            }

        best_idx = -1
        best_score = 0.0

        if HAS_SKLEARN and self.vectorizer is not None and self.sentence_matrix is not None:
            query_vec = self.vectorizer.transform([user_input])
            sims = cosine_similarity(query_vec, self.sentence_matrix).flatten()
            if sims.size > 0:
                best_idx = int(np.argmax(sims))
                best_score = float(sims[best_idx])
        else:
            q_tokens = [t for t in tokens if t not in SMALL_STOPWORDS]
            q_vec = self._to_tfidf_vector(q_tokens)
            scores = [self._sparse_cosine(q_vec, dv) for dv in self.doc_vectors]
            if scores:
                best_idx = max(range(len(scores)), key=lambda i: scores[i])
                best_score = scores[best_idx]

        if best_idx < 0 or best_score < self.similarity_threshold:
            return {
                "reply": FALLBACK_RESPONSE,
                "intent": "fallback",
                "confidence": round(best_score, 4),
                "matched_sentence": None,
                "tokens": tokens,
                "engine": self.engine_name,
            }

        matched = self.sentences[best_idx]
        return {
            "reply": matched,
            "intent": "knowledge_match",
            "confidence": round(best_score, 4),
            "matched_sentence": matched,
            "tokens": tokens,
            "engine": self.engine_name,
        }

    def info(self) -> Dict[str, object]:
        return {
            "engine": self.engine_name,
            "has_sklearn": HAS_SKLEARN,
            "has_nltk": HAS_NLTK,
            "nltk_data_ready": self.nltk_ready,
            "corpus_sentences": len(self.sentences),
            "corpus_file": self.corpus_path.name,
            "similarity_threshold": self.similarity_threshold,
            "sample_prompts": [
                "Hi!",
                "What is a chatbot?",
                "How does NLP work?",
                "Explain TF-IDF",
                "What is cosine similarity?",
                "What is lemmatization?",
                "How can I extend this final year project?",
                "Thanks, bye!",
            ],
        }


def run_demo(bot: LiveChatbot, save_path: Path | None = None) -> str:
    """Run a scripted conversation and return the formatted transcript."""
    prompts = [
        "Hi!",
        "Who are you?",
        "What is a chatbot?",
        "How does NLP work?",
        "What is lemmatization?",
        "Explain TF-IDF",
        "What is cosine similarity?",
        "How can I customize this chatbot?",
        "Tell me about quantum toaster ovens",
        "Thanks, bye!",
    ]
    lines = [
        "============================================================",
        "  LIVE CHATBOT - SAMPLE EXECUTION OUTPUT",
        f"  Engine: {bot.engine_name}",
        f"  Corpus: {bot.corpus_path.name} ({len(bot.sentences)} sentences)",
        "============================================================",
        "",
    ]
    for prompt in prompts:
        result = bot.get_response(prompt)
        lines.append(f"You : {prompt}")
        lines.append(f"Bot : {result['reply']}")
        lines.append(
            f"      [intent={result['intent']}, score={result['confidence']:.4f}, "
            f"tokens={result['tokens']}]"
        )
        lines.append("")
    output = "\n".join(lines)
    if save_path is not None:
        save_path.write_text(output, encoding="utf-8")
    return output


def run_cli(bot: LiveChatbot) -> None:
    print("=" * 60)
    print("  LIVE CHATBOT (Python NLP + TF-IDF Cosine Similarity)")
    print(f"  Engine: {bot.engine_name}")
    print("  Type 'bye' or 'quit' to exit.")
    print("=" * 60)
    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBot: Goodbye!")
            break
        result = bot.get_response(user_input)
        print(f"Bot: {result['reply']}")
        if result["intent"] == "farewell":
            break


if __name__ == "__main__":
    import sys

    chatbot = LiveChatbot()
    if "--demo" in sys.argv:
        out_file = Path(__file__).with_name("sample_output.txt")
        transcript = run_demo(chatbot, save_path=out_file)
        print(transcript)
    else:
        run_cli(chatbot)
