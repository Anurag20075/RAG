from dataclasses import dataclass
import math
import os

from app.core.config import ROOT

LIVE = ("limited_live", "full_live")
STATE = ROOT / ".eval_cache" / "evaluation.sqlite3"


@dataclass(frozen=True)
class Limits:
    requests: int
    tokens: int
    rpm: int
    daily: int


@dataclass(frozen=True)
class Settings:
    mode: str = "offline"
    allow_live: bool = False
    stage: str = "retrieval"
    questions: int = 5
    concurrency: int = 1
    delay: float = 15
    cache: bool = True
    resume: bool = True
    retries: int = 1
    output: int = 256
    gemini: Limits = Limits(10, 10000, 4, 10)
    groq: Limits = Limits(5, 5000, 4, 5)

    @classmethod
    def load(cls):
        def read(key, default):
            return os.getenv("EVAL_" + key, str(default)).strip().lower()

        def flag(key, default):
            return {"true": True, "false": False}[read(key, default)]

        def number(key, default, minimum=1):
            value = int(read(key, default))
            if value < minimum:
                raise ValueError(key)
            return value

        def limits(name, requests, tokens):
            return Limits(number(f"MAX_{name}_REQUESTS", requests, 0),
                          number(f"MAX_{name}_TOKENS", tokens, 0),
                          number(name + "_RPM", 4),
                          number(name + "_DAILY_REQUESTS", requests, 0))

        mode = read("MODE", "offline")
        stage = read("STAGE", "retrieval")
        delay = float(read("REQUEST_DELAY_SECONDS", 15))
        if mode not in (*LIVE, "offline", "cached") or stage not in ("retrieval", "answers"):
            raise ValueError("Unknown evaluation mode or stage")
        if not math.isfinite(delay) or delay < 0 or not flag("STOP_ON_RATE_LIMIT", True):
            raise ValueError("Invalid pacing or unsafe rate-limit policy")
        return cls(mode, flag("ALLOW_LIVE_API", False), stage, number("MAX_QUESTIONS", 5),
                   number("CONCURRENCY", 1), delay, flag("CACHE_ENABLED", True),
                   flag("RESUME_ENABLED", True), number("MAX_RETRIES", 1, 0),
                   number("GROQ_MAX_OUTPUT_TOKENS", 256),
                   limits("GEMINI", 10, 10000), limits("GROQ", 5, 5000))
