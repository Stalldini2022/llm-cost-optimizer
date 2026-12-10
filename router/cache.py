"""Semantic cache: reuse a stored answer when a new prompt means the same thing as an earlier one.

An exact-match cache only helps when someone types the identical text. A semantic cache turns
each prompt into a vector and returns a stored answer when the new vector is close enough
(cosine similarity >= threshold) to a stored one.
"""
import time
from dataclasses import dataclass, field

import joblib
import numpy as np
from scipy import sparse


class TextEncoder:
    """Turns text into unit-length vectors, so a dot product is cosine similarity.

    `hashing`: word and word-pair counts hashed into a fixed-size vector. No fitting, no download,
               but it only sees shared words, not shared meaning.
    `sentence-transformers`: a small neural model that places paraphrases close together.
    """

    def __init__(self, backend="hashing", st_model="all-MiniLM-L6-v2"):
        self.backend = backend
        self.st_model = st_model
        self._model = None

    def encode(self, texts):
        texts = list(texts)
        if self.backend == "hashing":
            if self._model is None:
                from sklearn.feature_extraction.text import HashingVectorizer
                # token_pattern keeps 1-character tokens. The default drops them, which makes
                # "square root of 2" and "square root of 7" identical: a silent wrong-answer bug.
                self._model = HashingVectorizer(n_features=2 ** 18, ngram_range=(1, 2),
                                                token_pattern=r"(?u)\b\w+\b",
                                                alternate_sign=False, norm="l2")
            return self._model.transform(texts).tocsr()
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.st_model)
        return np.asarray(self._model.encode(texts, normalize_embeddings=True), dtype=np.float32)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_model"] = None  # rebuilt on first use
        return state


@dataclass
class Entry:
    prompt: str
    response: str
    model: str = ""
    cost_usd: float = 0.0
    created: float = 0.0
    last_used: float = 0.0
    meta: dict = field(default_factory=dict)


class SemanticCache:
    def __init__(self, encoder=None, threshold=0.9, max_entries=10_000, ttl_seconds=None):
        self.encoder = encoder or TextEncoder()
        self.threshold = threshold
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self.entries = []
        self._vectors = []
        self._matrix = None  # stacked vectors, rebuilt lazily after changes
        self.stats = {"hits": 0, "misses": 0, "saved_usd": 0.0}

    # ---- core API -----------------------------------------------------------------
    def lookup(self, prompt, now=None):
        """Return (entry, similarity) on a hit, or (None, best_similarity) on a miss."""
        return self.lookup_vector(self.encoder.encode([prompt]), now)

    def add(self, prompt, response, model="", cost_usd=0.0, meta=None, now=None):
        self.add_vector(self.encoder.encode([prompt]), prompt, response, model, cost_usd, meta, now)

    # ---- vector-level API (lets evaluation encode a whole stream once) ------------
    def lookup_vector(self, vec, now=None):
        now = time.time() if now is None else now
        self._expire(now)
        if not self.entries:
            self.stats["misses"] += 1
            return None, 0.0
        sims = self._similarities(vec)
        i = int(np.argmax(sims))
        best = float(sims[i])
        if best >= self.threshold:
            e = self.entries[i]
            e.last_used = now
            self.stats["hits"] += 1
            self.stats["saved_usd"] += e.cost_usd
            return e, best
        self.stats["misses"] += 1
        return None, best

    def add_vector(self, vec, prompt, response, model="", cost_usd=0.0, meta=None, now=None):
        now = time.time() if now is None else now
        if len(self.entries) >= self.max_entries:
            self._evict_lru()
        self.entries.append(Entry(prompt, response, model, cost_usd, now, now, meta or {}))
        self._vectors.append(vec)
        self._matrix = None

    # ---- housekeeping ---------------------------------------------------------------
    def _similarities(self, vec):
        if self._matrix is None:
            self._matrix = (sparse.vstack(self._vectors).tocsr() if sparse.issparse(self._vectors[0])
                            else np.vstack(self._vectors))
        s = self._matrix @ vec.T
        return s.toarray().ravel() if sparse.issparse(s) else np.asarray(s).ravel()

    def _evict_lru(self):
        i = min(range(len(self.entries)), key=lambda k: self.entries[k].last_used)
        self._remove([i])

    def _expire(self, now):
        if self.ttl_seconds is None:
            return
        old = [i for i, e in enumerate(self.entries) if now - e.created > self.ttl_seconds]
        if old:
            self._remove(old)

    def _remove(self, idx):
        drop = set(idx)
        self.entries = [e for i, e in enumerate(self.entries) if i not in drop]
        self._vectors = [v for i, v in enumerate(self._vectors) if i not in drop]
        self._matrix = None

    def __len__(self):
        return len(self.entries)

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)
