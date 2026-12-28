"""Evaluation-only orchestration. Never writes to the application collection."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, replace
from itertools import zip_longest
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from app.core.config import (CHUNK_SIZE, OVERLAP, MAX_L2_DISTANCE, MODEL, ROOT, UPLOAD_DIR)
from app.services.pdf_service import prepare_pdf
from app.services.rag_service import FALLBACK, SYSTEM_PROMPT, filter_context
from .cache import Store, digest, existing_vectors, valid, vector_key
from .metrics import (GUIDES, calibrate, matches, offline_encoder, pdf_cases,
                      retrieval, summarize, write_pdf)
from .providers import Providers
from .quota import Quota, Stop, tokens
from .settings import LIVE, STATE


def select(data, split, maximum):
    """Interleave classes and splits without borrowing held-out labels for tuning."""
    groups = []
    for name in (["calibration", "holdout"] if split == "both" else [split]):
        positives = [r for r in data[name] if r[1] is not None]
        negatives = [r for r in data[name] if r[1] is None]
        groups.append([(name, *r) for pair in zip_longest(positives, negatives)
                       for r in pair if r])
    return [r for pair in zip_longest(*groups) for r in pair if r][:maximum]


def fixtures(guides):
    data = pdf_cases() if guides else json.loads((ROOT / "evaluation.json").read_text())
    chunks, ids = {}, {}
    with TemporaryDirectory() as folder:
        paths = {k: UPLOAD_DIR / v for k, v in GUIDES.items()} if guides else {
            "fixture": Path(folder) / "fixture.pdf"}
        if not guides:
            write_pdf(paths["fixture"], data["pages"])
        for alias, path in paths.items():
            fingerprint, texts, pages = prepare_pdf(str(path))
            for i, (text, page) in enumerate(zip(texts, pages, strict=True)):
                key = f"{alias}{page}:{i}" if guides else page
                if key in chunks:
                    raise ValueError("Ambiguous fixture")
                chunks[key] = text
                ids[f"{fingerprint}:pages-v1:{CHUNK_SIZE}:{OVERLAP}:{i}"] = text
    for _, expected, fact in data["calibration"] + data["holdout"]:
        if expected is not None:
            for key in (expected if guides else [expected]):
                if not matches(fact, chunks.get(key, "")):
                    raise ValueError("Fixture evidence mismatch")
    return data, chunks, ids


def prompt(question, excerpts):
    return json.dumps({"question": question, "excerpts": excerpts}, ensure_ascii=False)


def answer_cost(payload, output):
    return tokens(SYSTEM_PROMPT) + tokens(payload) + output


def scores(rows, cutoff, candidate):
    answers = [r for r in rows if "answer" in r]
    return {"retrieved": len(rows), "answers_scored": len(answers),
            "current": retrieval(rows, cutoff), "unfiltered": retrieval(rows, math.inf),
            "candidate": retrieval(rows, candidate) if candidate is not None else None,
            "answers": summarize(answers) if answers else None}


class Session:
    def __init__(self, cfg, store, providers, guides, split):
        self.cfg, self.store, self.providers = cfg, store, providers
        self.quota = Quota(cfg, store)
        self.offline = cfg.mode == "offline"
        self.answers = cfg.stage == "answers" and cfg.mode != "cached"
        data, self.text, self.ids = fixtures(guides)
        maximum = min(cfg.questions, 5) if cfg.mode == "limited_live" else cfg.questions
        self.cases = select(data, split, maximum)
        self.corpus = digest("top3-l2-v1", self.text, list(self.ids))
        self.docs = {vector_key("document", t): t for t in self.text.values()}
        self.queries = {vector_key("query", q): q for _, q, _, _ in self.cases}
        self.vectors = {}
        self.encode = offline_encoder(self.text.values()) if self.offline else None
        reused = {}
        if not self.offline and cfg.cache:
            for key in self.docs | self.queries:
                vector = store.get(key)
                if valid(vector):
                    self.vectors[key] = vector
            missing = {i: t for i, t in self.ids.items()
                       if vector_key("document", t) not in self.vectors}
            reused = existing_vectors(missing)
            for key, vector in reused.items():
                self.vectors[key] = vector
                store.put(key, vector)
        self.report = {
            "mode": "offline simulation" if self.offline else cfg.mode,
            "stage": "answers" if self.answers else "retrieval",
            "dataset": "guides" if guides else "synthetic",
            "selected": len(self.cases), "chunks": len(self.text),
            "production_vectors_reused": len(reused),
            "current_cutoff": MAX_L2_DISTANCE, "usage": self.quota.usage,
            "calibration": [], "holdout": [], "resumed_retrievals": 0,
            "reused_answers": 0, "skipped": 0, "status": "complete",
            "split": split, "live_enabled": cfg.mode in LIVE and cfg.allow_live,
        }

    def checkpoint(self, split, question):
        return digest("retrieval", self.corpus, split, vector_key("query", question))

    def saved(self, key):
        if not self.offline and self.cfg.resume:
            return self.store.get(key)
        return None

    def generation(self, name, q, neighbors):
        excerpts = [self.text[k] for k, d in neighbors if d <= MAX_L2_DISTANCE]
        payload = prompt(q, excerpts)
        key = digest(self.corpus, name, MODEL, SYSTEM_PROMPT, payload, self.cfg.output)
        return key, payload, excerpts

    def estimate(self):
        cfg = self.cfg
        missing = {k: t for k, t in self.docs.items() if k not in self.vectors}
        queries = {}
        output_costs = []
        longest = sorted(self.text.values(), key=lambda x: len(json.dumps(x).encode()), reverse=True)[:3]
        for name, q, _, _ in self.cases:
            neighbors = self.saved(self.checkpoint(name, q))
            key = vector_key("query", q)
            if neighbors is None and key not in self.vectors:
                queries[key] = q
            if self.answers:
                if neighbors is not None:
                    answer_id, payload, excerpts = self.generation(name, q, neighbors)
                    if not excerpts or self.saved(answer_id) is not None:
                        continue
                else:
                    payload = prompt(q, longest)
                output_costs.append(answer_cost(payload, cfg.output))
        if all(self.saved(self.checkpoint(n, q)) is not None for n, q, _, _ in self.cases):
            required = {}
        else:
            required = missing | queries
        plan = {"document_hits": len(self.docs) - len(missing), "document_misses": len(missing),
                "query_hits": len(self.queries.keys() & self.vectors.keys()),
                "query_requests_needed": len(queries), "delay_seconds": cfg.delay,
                "concurrency": cfg.concurrency, "max_retries": cfg.retries}
        for provider, costs in (("gemini", [tokens(t) for t in required.values()]),
                                ("groq", output_costs)):
            limits = getattr(cfg, provider)
            remaining, cooldown = self.quota.available(provider)
            plan[provider] = dict(limits=asdict(limits), remaining_daily=remaining,
                                  cooldown_seconds=cooldown, estimated_requests=len(costs),
                                  estimated_tokens=sum(costs),
                                  attempts_including_retries=len(costs) * (1 + cfg.retries),
                                  tokens_including_retries=sum(costs) * (1 + cfg.retries),
                                  exceeds_budget=(len(costs) > min(limits.requests, remaining)
                                                  or sum(costs) > limits.tokens))
        return plan

    def embed(self, key, text):
        if key in self.vectors:
            return self.vectors[key]
        if self.offline:
            value = self.encode(text)
        elif self.cfg.mode == "cached":
            return None
        else:
            value = self.quota.call("gemini", tokens(text), lambda: self.providers.embed(text))
            if self.cfg.cache:
                self.store.put(key, value)
        self.vectors[key] = value
        return value

    def index(self, stack):
        import chromadb
        from chromadb.config import Settings

        missing = [(k, t) for k, t in self.docs.items() if k not in self.vectors]
        if missing and self.cfg.mode == "cached":
            raise Stop("Incomplete document cache; no partial index scored")
        width = self.cfg.concurrency
        with ThreadPoolExecutor(max_workers=width) as pool:
            for offset in range(0, len(missing), width):
                jobs = [pool.submit(self.embed, k, t) for k, t in missing[offset:offset + width]]
                for job in jobs:
                    job.result()
        db = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
        collection = db.create_collection("eval-" + uuid4().hex, embedding_function=None)
        stack.callback(db.delete_collection, collection.name)
        collection.add(ids=list(map(str, self.text)), documents=list(self.text.values()),
                       metadatas=[{"source": str(k), "label": k} for k in self.text],
                       embeddings=[self.vectors[vector_key("document", t)] for t in self.text.values()])
        return collection

    def execute(self, stack):
        index = None
        for name, q, expected, fact in self.cases:
            key = self.checkpoint(name, q)
            neighbors = self.saved(key)
            query_key = vector_key("query", q)
            origin = "checkpoint"
            if neighbors is None and index is None:
                start = perf_counter()
                index = self.index(stack)
                self.report["ingestion_ms"] = round((perf_counter() - start) * 1000, 2)
            start = perf_counter()
            if neighbors is None:
                origin = "offline" if self.offline else "cached" if query_key in self.vectors else "live"
                query = self.embed(query_key, q)
                if query is None:
                    self.report["skipped"] += 1
                    continue
                result = index.query(query_embeddings=[query], n_results=3,
                                     include=["documents", "distances", "metadatas"])
                _, distances, metadata = filter_context(result, math.inf)
                neighbors = [(m["label"], d) for m, d in zip(metadata, distances, strict=True)]
                if self.cfg.resume and not self.offline:
                    self.store.put(key, neighbors)
            else:
                self.report["resumed_retrievals"] += 1
            sources = [k for k, d in neighbors if d <= MAX_L2_DISTANCE]
            row = dict(question=q, expected_page=expected, neighbors=neighbors, sources=sources,
                       retrieval_origin=origin,
                       fallback=not sources, ms=round((perf_counter() - start) * 1000, 2))
            self.report[name].append(row)
            if not self.answers:
                continue
            answer_key, payload, excerpts = self.generation(name, q, neighbors)
            if not excerpts:
                answer = FALLBACK
                row["answer_origin"] = "local fallback"
            elif self.offline:
                answer = excerpts[0]
                row["answer_origin"] = "offline"
            elif (answer := self.saved(answer_key)) is not None:
                self.report["reused_answers"] += 1
                row["answer_origin"] = "checkpoint"
            else:
                output = self.cfg.output
                answer = self.quota.call("groq", answer_cost(payload, output),
                                         lambda: self.providers.answer(SYSTEM_PROMPT, payload, output))
                row["answer_origin"] = "live"
                if self.cfg.resume:
                    self.store.put(answer_key, answer)
            if answer == FALLBACK:
                row["sources"] = []
            labels = expected if isinstance(expected, list) else [expected]
            row.update(answer=answer, fallback=answer == FALLBACK,
                       supported_fact=bool(fact and matches(fact, answer)
                                           and set(labels).intersection(row["sources"])),
                       ms=round((perf_counter() - start) * 1000, 2))


def evaluate(cfg, guides=False, split="holdout", dry_run=False, path=STATE):
    if cfg.mode in LIVE and not cfg.allow_live and not dry_run:
        raise PermissionError("Live evaluation disabled")
    with ExitStack() as stack:
        store = Store(path if dry_run or cfg.mode != "offline" else None, preview=dry_run)
        stack.callback(store.db.close)
        providers = Providers()
        stack.callback(providers.close)
        # Preview the real cache, even when live execution is disabled.
        preview = replace(cfg, mode="full_live", allow_live=False) if dry_run and cfg.mode == "offline" else cfg
        session = Session(preview, store, providers, guides, split)
        report = session.report
        if not session.offline:
            report["live_cost_estimate"] = session.estimate()
        if dry_run:
            report["mode"] = cfg.mode
            report["live_enabled"] = False
            report["status"] = "dry run"
            return report
        try:
            session.execute(stack)
            if report["skipped"]:
                raise Stop("Missing query embeddings")
        except (Stop, KeyboardInterrupt) as exc:
            report.update(status="partial", reason=str(exc) or "Interrupted")
        except Exception as exc:
            report.update(status="partial", reason=type(exc).__name__)
        candidate = calibrate(report["calibration"], MAX_L2_DISTANCE)
        report["candidate_cutoff"] = candidate
        report["summary"] = {s: scores(report[s], MAX_L2_DISTANCE, candidate)
                             for s in ("calibration", "holdout")}
        return report
