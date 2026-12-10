"""Fake data so the whole pipeline runs with no API key and no cost.
Each prompt has a hidden difficulty; the cheap model's score falls faster than the strong one's
as difficulty rises. Good for learning the plumbing. Never report these numbers as results."""
import random

EASY = [
    "What is the capital of {country}?",
    "Translate the word '{word}' into Spanish.",
    "What is {a} plus {b}?",
    "Give me a synonym for '{adj}'.",
    "Is {country} in Europe? Answer yes or no.",
    "Spell '{word}' backwards.",
]
MEDIUM = [
    "Explain how {concept} works to a beginner in a short paragraph.",
    "Write a polite email asking {person} to move our meeting to next week.",
    "Compare {concept} and {concept2} in a short table.",
    "Summarize the pros and cons of remote work for {person}.",
    "Give three tips for improving {skill}.",
]
HARD = [
    "Prove that the square root of {prime} is irrational, step by step.",
    "Write a Python function that {task}, include unit tests and explain the time complexity.",
    "Design a database schema for {system} and explain the tradeoffs of your design.",
    "A train leaves at {a}:00 going {b} mph and another leaves {c} hours later going {d} mph. "
    "When does the second catch up? Show your reasoning.",
    "Explain the difference between {concept} and {concept2}, with a worked numerical example "
    "and common misconceptions.",
    "Debug this approach: a {system} that {task} fails under load. List likely root causes and fixes.",
]

FILL = {
    "country": ["France", "Japan", "Brazil", "Kenya", "Canada", "Norway", "Peru", "Vietnam"],
    "word": ["apple", "window", "river", "dog", "library", "friend"],
    "adj": ["happy", "fast", "large", "quiet", "bright"],
    "concept": ["compound interest", "vaccines", "HTTPS", "inflation", "photosynthesis", "a hash map",
                "gradient descent", "supply and demand"],
    "concept2": ["simple interest", "antibiotics", "SSH", "deflation", "respiration", "a linked list",
                 "Newton's method", "price controls"],
    "person": ["my manager", "a client", "a nurse", "a teacher", "a recruiter"],
    "skill": ["public speaking", "sleep", "writing", "time management"],
    "prime": ["2", "3", "5", "7", "11"],
    "task": ["merges overlapping intervals", "finds the longest palindromic substring",
             "implements an LRU cache", "parses nested JSON safely", "rate-limits API calls"],
    "system": ["a hospital appointment system", "a ride-sharing app", "an online bookstore",
               "a payroll service", "a clinical trial tracker"],
}


def _fill(template, rng):
    out = template
    for key, vals in FILL.items():
        while "{" + key + "}" in out:
            out = out.replace("{" + key + "}", rng.choice(vals), 1)
    for key in "abcd":
        out = out.replace("{" + key + "}", str(rng.randint(2, 90)))
    return out


def make_prompts(n=600, seed=0):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        tier = rng.choices(["easy", "medium", "hard"], weights=[0.45, 0.35, 0.20])[0]
        lo, hi, pool = {"easy": (0.0, 0.3, EASY), "medium": (0.3, 0.65, MEDIUM),
                        "hard": (0.65, 1.0, HARD)}[tier]
        rows.append({"id": f"syn-{i}", "prompt": _fill(rng.choice(pool), rng),
                     "_difficulty": round(rng.uniform(lo, hi), 3)})
    return rows


def fake_answer(row, which, rng):
    d = row["_difficulty"]
    out_tokens = int(rng.gauss(120 + 400 * d, 40))
    return {"text": f"[synthetic {which} answer]", "input_tokens": int(len(row["prompt"].split()) * 1.4) + 8,
            "output_tokens": max(10, out_tokens), "latency_s": round(0.3 + out_tokens / (90 if which == "cheap" else 45), 2)}


def fake_score(row, which, rng):
    d = row["_difficulty"]
    base = 9 - 1.5 * d + rng.gauss(0, 0.8) if which == "strong" else 9 - 5 * d + rng.gauss(0, 1.2)
    return float(min(10, max(1, round(base))))


# ---- Semantic cache demo: a stream of user questions with repeats and paraphrases ----------
# Each question belongs to an "intent". A cache hit is correct only if the stored answer came
# from the same intent. Near-miss intents ("capital of France" vs "capital of Spain") are what
# make a loose threshold dangerous.

FACT_PARAPHRASES = {
    "capital": ["What is the capital of {c}?", "what's the capital of {c}", "Capital of {c}?",
                "Tell me the capital city of {c}.", "Which city is the capital of {c}?"],
    "currency": ["What currency does {c} use?", "what is the currency of {c}", "Currency of {c}?",
                 "Which money is used in {c}?", "What's the official currency in {c}?"],
    "language": ["What language is spoken in {c}?", "what language do people speak in {c}",
                 "Main language of {c}?", "Which language is official in {c}?",
                 "What do they speak in {c}?"],
}
CACHE_COUNTRIES = ["France", "Spain", "Japan", "Brazil", "Kenya", "Canada", "Norway", "Peru",
                   "Vietnam", "Egypt", "Germany", "Italy", "Mexico", "India", "Chile"]
GENERAL_INTENTS = {
    "reset_password": ["How do I reset my password?", "how can i reset my password",
                       "I forgot my password, how do I reset it?", "Password reset steps?"],
    "boil_egg": ["How long do I boil an egg?", "how long to boil eggs",
                 "How many minutes for a hard boiled egg?", "Boiling time for an egg?"],
    "refund_policy": ["What is your refund policy?", "how do refunds work",
                      "Can I get a refund?", "What's the policy for refunds?"],
    "flu_symptoms": ["What are the symptoms of the flu?", "flu symptoms",
                     "How do I know if I have the flu?", "What are common signs of influenza?"],
    "cold_symptoms": ["What are the symptoms of a cold?", "cold symptoms",
                      "How do I know if I have a cold?", "What are common signs of a common cold?"],
}


# Real users add their own twist, which makes most long-tail questions unique.
ADD_ONS = ["", " Keep it short.", " Explain like I'm new to this.", " Use bullet points.",
           " Give an example.", " Be detailed.", " I'm a nurse.", " This is for a work presentation.",
           " Answer in two sentences.", " Assume I know the basics.", " Include sources I could check.",
           " Write it for a 10-year-old."]


def make_cache_stream(n=3000, seed=0, zipf_a=1.15, tail_share=0.6):
    """A mix of popular repeated intents and a long tail of one-off questions, like real traffic.
    `tail_share` of queries are one-offs: the cache can't help with those, it can only get them wrong."""
    rng = random.Random(seed)
    intents = []
    for fact, templates in FACT_PARAPHRASES.items():
        for c in CACHE_COUNTRIES:
            intents.append((f"{fact}:{c}", [t.format(c=c) for t in templates]))
    intents += list(GENERAL_INTENTS.items())
    rng.shuffle(intents)
    weights = [1 / (rank + 1) ** zipf_a for rank in range(len(intents))]
    rows = []
    for i in range(n):
        if rng.random() < tail_share:
            text = _fill(rng.choice(MEDIUM + HARD), rng) + rng.choice(ADD_ONS)
            rows.append({"id": f"q-{i}", "prompt": text, "intent": "oneoff:" + text})
            continue
        name, phrasings = rng.choices(intents, weights=weights)[0]
        # People often repeat the most common phrasing, so weight the first one up.
        text = rng.choices(phrasings, weights=[4] + [1] * (len(phrasings) - 1))[0]
        rows.append({"id": f"q-{i}", "prompt": text, "intent": name})
    return rows
