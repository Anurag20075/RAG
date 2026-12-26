"""Reserve every attempt before network I/O. All times are UTC epoch seconds."""
from email.utils import parsedate_to_datetime
import re
import time

import httpx

from .settings import LIVE


class Stop(Exception):
    """Only fixed, safe messages should be returned by the runner."""


def tokens(text):
    # Conservative local reservation, not a tokenizer or a provider usage claim.
    return len(text.encode("utf8")) + 16


def seconds(value, now):
    value = str(value).strip()
    try:
        n = float(value)
        return max(0, n - now if n > 1e9 else n)
    except ValueError:
        try:
            return max(0, parsedate_to_datetime(value).timestamp() - now)
        except (ValueError, TypeError, OverflowError):
            units = {"ms": .001, "s": 1, "m": 60, "h": 3600, "d": 86400}
            return sum(float(n) * units[u] for n, u in
                       re.findall(r"(\d+(?:\.\d+)?)(ms|s|m|h|d)", value))


def cooldown(headers, now, limited):
    h = {key.lower(): value for key, value in headers.items()}
    wait = seconds(h.get("retry-after", 0), now)
    for suffix in ("", "-requests", "-tokens"):
        if str(h.get("x-ratelimit-remaining" + suffix)) == "0":
            wait = max(wait, seconds(h.get("x-ratelimit-reset" + suffix, 0), now) or 60)
    return wait or (60 if limited else 0)


class Quota:
    def __init__(self, settings, store, clock=time.time, sleep=time.sleep):
        self.cfg, self.store = settings, store
        self.clock, self.sleep = clock, sleep
        self.stopped = None
        self.usage = {p: dict(requests=0, retries=0, reserved_tokens=0,
                              reported_tokens=0, attempts_without_token_usage=0)
                      for p in ("gemini", "groq")}

    def stop(self, message):
        self.stopped = self.stopped or message
        raise Stop(self.stopped)

    def available(self, provider):
        now = self.clock()
        used = self.store.db.execute(
            "SELECT COUNT(*) FROM attempts WHERE provider=? AND started>?",
            (provider, now - 86400)).fetchone()[0]
        row = self.store.db.execute("SELECT until FROM cooldown WHERE provider=?",
                                    (provider,)).fetchone()
        return max(0, getattr(self.cfg, provider).daily - used), max(0, row[0] - now) if row else 0

    def reserve(self, provider, cost, retry):
        cfg = self.cfg
        if not cfg.allow_live or cfg.mode not in LIVE:
            self.stop("Live evaluation is disabled")
        limit = getattr(cfg, provider)
        used = self.usage[provider]
        db = self.store.db
        while True:
            with self.store.lock:
                if self.stopped:
                    raise Stop(self.stopped)
                if used["requests"] >= limit.requests:
                    self.stop(provider + " request budget reached")
                if used["reserved_tokens"] + cost > limit.tokens:
                    self.stop(provider + " token budget reached")
                now = self.clock()
                db.execute("BEGIN IMMEDIATE")
                try:
                    until = db.execute("SELECT until FROM cooldown WHERE provider=?",
                                       (provider,)).fetchone()
                    if until and until[0] > now:
                        self.stop(f"{provider} cooldown until epoch {until[0]:.0f}")
                    times = [r[0] for r in db.execute(
                        "SELECT started FROM attempts WHERE provider=? AND started>? ORDER BY started",
                        (provider, now - 86400))]
                    if len(times) >= limit.daily:
                        self.stop(provider + " rolling daily request budget reached")
                    last = db.execute("SELECT MAX(started) FROM attempts").fetchone()[0]
                    wait = (last + cfg.delay - now) if last is not None else 0
                    if len(times) >= limit.rpm:
                        wait = max(wait, times[-limit.rpm] + 60 - now)
                    if wait <= 0:
                        attempt = db.execute("INSERT INTO attempts VALUES (?,?,?,NULL,'pending')",
                                             (provider, now, cost)).lastrowid
                        used["requests"] += 1
                        used["retries"] += int(retry)
                        used["reserved_tokens"] += cost
                        used["attempts_without_token_usage"] += 1
                        return attempt
                finally:
                    db.commit()
            self.sleep(wait)

    def call(self, provider, cost, operation):
        for retry in range(self.cfg.retries + 1):
            attempt = self.reserve(provider, cost, retry > 0)
            actual, status, transient = None, 200, False
            try:
                value, actual, headers = operation()
            except Exception as exc:
                response = getattr(exc, "response", None)
                headers = getattr(response, "headers", {}) or {}
                status = (getattr(exc, "status_code", None) or getattr(exc, "code", None)
                          or getattr(response, "status_code", None) or 0)
                if not isinstance(status, int) or not 400 <= status < 600:
                    status = 0
                transient = status in (408, 500, 502, 503, 504) or isinstance(
                    exc, (httpx.TransportError, TimeoutError)) or type(exc).__name__ in (
                        "APIConnectionError", "APITimeoutError")
            with self.store.lock:
                now = self.clock()
                wait = cooldown(headers, now, status == 429)
                db = self.store.db
                if wait:
                    db.execute("INSERT INTO cooldown VALUES (?,?) ON CONFLICT(provider) "
                               "DO UPDATE SET until=MAX(until,excluded.until)", (provider, now + wait))
                db.execute("UPDATE attempts SET actual=?,status=? WHERE rowid=?",
                           (actual, str(status), attempt))
                if actual is not None:
                    used = self.usage[provider]
                    used["reported_tokens"] += actual
                    used["attempts_without_token_usage"] -= 1
                    used["reserved_tokens"] += max(0, actual - cost)
                if status == 429:
                    self.stop(f"{provider} HTTP 429; cooldown until epoch {now + wait:.0f}")
                if status == 200:
                    return value
                if not transient or retry == self.cfg.retries:
                    self.stop(f"{provider} request failed ({status})")
            self.sleep(min(2 ** retry, 30))
