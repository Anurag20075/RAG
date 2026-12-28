"""Reorder admitted hits locally while preserving retrieval scores and metadata."""
import logging
import math
from threading import Lock

from app.core.config import lazy_resource

MODEL_ID = "cross-encoder/ms-marco-MiniLM-L-6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
_inference = Lock()
_log = logging.getLogger(__name__)


@lazy_resource
def _load():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    options = dict(revision=REVISION, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **options)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, use_safetensors=True, **options)
    return tokenizer, model.cpu().eval()


def _scores(query, hits):
    import torch

    tokenizer, model = _load()
    scores = []
    with torch.inference_mode():
        for start in range(0, len(hits), 8):
            texts = [hit.text for hit in hits[start:start + 8]]
            inputs = tokenizer([query] * len(texts), texts, padding=True,
                               truncation=True, max_length=512, return_tensors="pt")
            scores.extend(model(**inputs).logits.flatten().tolist())
    return scores


def rerank(query, hits):
    if len(hits) < 2:
        return hits
    try:
        with _inference:
            scores = _scores(query, hits)
        if len(scores) != len(hits) or not all(map(math.isfinite, scores)):
            raise ValueError("Invalid cross-encoder output")
        order = sorted(range(len(hits)), key=scores.__getitem__, reverse=True)
        return [hits[i] for i in order]
    except Exception as exc:
        _log.warning("Local reranking unavailable (%s), keeping retrieval order.",
                     type(exc).__name__)
        return hits
