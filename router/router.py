"""The router: predict whether the cheap model is good enough, then pick a model."""
import joblib
from sklearn.linear_model import LogisticRegression

from .features import Embedder


class Router:
    def __init__(self, embedder, clf, threshold=0.5):
        self.embedder = embedder
        self.clf = clf
        self.threshold = threshold

    @classmethod
    def train(cls, prompts, labels, backend="tfidf", st_model="all-MiniLM-L6-v2", seed=42):
        emb = Embedder(backend, st_model).fit(prompts)
        X = emb.transform(prompts)
        # class_weight='balanced' stops the model from just predicting the majority class.
        clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
        clf.fit(X, labels)
        return cls(emb, clf)

    def p_cheap_ok(self, prompts):
        """Probability that the cheap model's answer is good enough, per prompt."""
        return self.clf.predict_proba(self.embedder.transform(prompts))[:, 1]

    def route(self, prompt, threshold=None):
        t = self.threshold if threshold is None else threshold
        p = float(self.p_cheap_ok([prompt])[0])
        return ("cheap" if p >= t else "strong"), p

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)
