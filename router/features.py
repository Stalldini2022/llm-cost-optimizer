"""Turn prompt text into numbers the classifier can learn from."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class Embedder:
    """`tfidf` needs nothing downloaded. `sentence-transformers` captures meaning better."""

    def __init__(self, backend="tfidf", st_model="all-MiniLM-L6-v2"):
        self.backend = backend
        self.st_model = st_model
        self._model = None

    def fit(self, texts):
        if self.backend == "tfidf":
            self._model = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=20000,
                                          sublinear_tf=True)
            self._model.fit(texts)
        return self

    def transform(self, texts):
        if self.backend == "tfidf":
            X = self._model.transform(texts)
        else:
            if self._model is None:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.st_model)
            X = self._model.encode(list(texts), normalize_embeddings=True)
        return X

    def __getstate__(self):
        # Don't pickle a sentence-transformers model; reload it by name instead.
        state = self.__dict__.copy()
        if self.backend != "tfidf":
            state["_model"] = None
        return state


def length_features(texts):
    """Cheap extra signal: longer prompts are often harder. Not used by default; try adding it."""
    return np.array([[len(t), t.count("\n"), len(t.split())] for t in texts], dtype=float)


def cached_embeddings(texts, model_name="all-MiniLM-L6-v2", cache_dir="data"):
    """Sentence embeddings for a list of texts, saved to disk so repeat runs are instant.
    Raises ImportError if sentence-transformers is not installed."""
    import hashlib
    from pathlib import Path

    texts = list(texts)
    key = hashlib.sha1(("\n".join(texts) + model_name).encode()).hexdigest()[:16]
    path = Path(cache_dir) / f"emb_{key}.npy"
    if path.exists():
        return np.load(path)
    from sentence_transformers import SentenceTransformer
    print(f"Computing sentence embeddings with {model_name} (first time for this data)...")
    X = SentenceTransformer(model_name).encode(texts, normalize_embeddings=True, show_progress_bar=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, X)
    return X
