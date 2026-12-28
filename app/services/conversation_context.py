"""Resolve common English follow-ups without a separate provider request."""
import re

from app.core.config import HISTORY_MAX_CHARS, MAX_QUESTION_LENGTH

_FOLLOW_UP = re.compile(
    r"\b(it|its|they|them|their|those|these|that one|the former|the latter)\b"
    r"|^(and |why\??$|how so|what about|how about|tell me more|go on|continue\b"
    r"|(?:please )?(?:explain|simplify|expand|summarize|elaborate|rephrase) "
    r"(?:this|that|more|further|again|in simpler terms)\b|give (?:me )?an example)",
    re.I,
)
_REPHRASE = re.compile(
    r"(?:(?:can|could) you )?(?:please )?(?:explain|simplify|rephrase|summarize|repeat)"
    r"(?: (?:it|this|that|the last answer))?(?: again| in (?:simple|simpler) (?:terms|words))?[.!?]*",
    re.I,
)


def _follows(text):
    return _FOLLOW_UP.search(text) or _REPHRASE.fullmatch(text)


def build_context(question, turns):
    if not turns or not _follows(question):
        return question, []

    remaining = HISTORY_MAX_CHARS
    recent = []
    for turn in reversed(turns):
        previous = turn["question"][:remaining]
        remaining -= len(previous)
        answer = turn["answer"][:remaining]
        remaining -= len(answer)
        recent.append({"question": previous, "answer": answer})
        if not remaining or not _follows(previous):
            break
    recent.reverse()
    # Keep the topic and most recent question for a chain of follow-ups.
    topics = [t["question"] for t in recent if not _REPHRASE.fullmatch(t["question"])]
    if not topics:
        return question, recent
    anchors = dict.fromkeys([topics[0], topics[-1]])
    if _REPHRASE.fullmatch(question):
        return " ".join(anchors)[:MAX_QUESTION_LENGTH], recent
    prefix = " ".join(anchors)[:min(500, max(0, MAX_QUESTION_LENGTH - len(question) - 1))]
    return (f"{prefix} {question}" if prefix else question), recent
