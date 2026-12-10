"""Decide whether a prompt is too personal to share through a cache.

This is a deliberately conservative HEURISTIC, not a compliance control. It errs toward
"personal" because a missed cache hit costs a few cents, while serving one person's answer
to another can leak private or health information. In a real regulated deployment you would
pair this with a proper PII/PHI detection service and a legal review.
"""
import re

# Identifiers: a match on any of these alone marks the prompt personal.
_IDENTIFIERS = [
    (r"\b\d{3}-\d{2}-\d{4}\b", "ssn"),
    (r"\b[\w.+-]+@[\w-]+\.[\w.]+\b", "email"),
    (r"\(?\b\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b", "phone"),
    (r"\b(?:mrn|medical record|patient id|member id|policy number)\b", "record_id"),
    (r"\b(?:dob|date of birth|born on)\b", "birth_date"),
    (r"\b\d{1,2}/\d{1,2}/\d{2,4}\b", "date"),
]

# First-person health context: "I have ...", "my doctor ...", "my mother's diagnosis ...".
_FIRST_PERSON = r"\b(?:i|i'm|i am|i've|my|me|mine|my (?:son|daughter|wife|husband|mother|father|mom|dad|child|kid|partner))\b"
_HEALTH = (r"\b(?:diagnos\w*|symptom\w*|prescri\w*|medication\w*|dose|dosage|mg|pregnan\w*|"
           r"test results?|lab results?|blood (?:test|pressure|sugar)|biopsy|cancer|diabetes|hiv|"
           r"depress\w*|anxiety|therap\w*|doctor|surgery|pain|allerg\w*|insurance claim|"
           r"fever|rash|vomit\w*|nause\w*|urgent care|emergency room)\b")


def personal_reasons(text):
    """Return the list of reasons a prompt looks personal (empty list = safe to share)."""
    t = text.lower()
    reasons = [name for pattern, name in _IDENTIFIERS if re.search(pattern, t)]
    if re.search(_FIRST_PERSON, t) and re.search(_HEALTH, t):
        reasons.append("first_person_health")
    return reasons


def looks_personal(text):
    return bool(personal_reasons(text))
