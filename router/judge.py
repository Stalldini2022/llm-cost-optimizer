"""LLM-as-judge: score one answer from 1 to 10."""
import re

JUDGE_PROMPT = """You are an impartial judge. Rate how well the RESPONSE answers the QUESTION.
Judge correctness first, then helpfulness and completeness. Do not reward length for its own sake.

[QUESTION]
{question}

[RESPONSE]
{answer}

Give one short sentence of reasoning, then your rating on its own line in exactly this format:
Rating: [[N]]   where N is an integer from 1 (useless or wrong) to 10 (excellent)."""

_RATING = re.compile(r"\[\[(\d+(?:\.\d+)?)\]\]")


def parse_rating(text):
    """Pull the number out of 'Rating: [[7]]'. Returns None if the judge broke format."""
    m = _RATING.search(text or "")
    if not m:
        return None
    return max(1.0, min(10.0, float(m.group(1))))


def judge(client, judge_model, question, answer, max_tokens=300, temperature=0.0):
    out = client.complete(judge_model, JUDGE_PROMPT.format(question=question, answer=answer),
                          max_tokens=max_tokens, temperature=temperature)
    return parse_rating(out["text"]), out["text"]
