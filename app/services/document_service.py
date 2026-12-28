"""Document identities and file ownership derived from indexed metadata."""
from hashlib import file_digest, sha256
from pathlib import Path, PureWindowsPath

from app.core.config import UPLOAD_DIR, WRITE_BATCH_SIZE
from app.retrieval.index import index_lock, updating, write_lock


class DocumentMissing(Exception):
    pass


def _catalog(collection):
    # Prevent offset pagination from skipping rows across concurrent writes.
    with index_lock:
        return _read_groups(collection)


def _read_groups(collection):
    groups = {}
    for offset in range(0, collection.count(), 500):
        page = collection.get(include=["metadatas"], offset=offset, limit=500)
        for key, meta in zip(page["ids"], page["metadatas"], strict=True):
            if not meta or not meta.get("source"):
                continue
            source = meta["source"]
            identity = meta.get("document_id") or "legacy-" + sha256(source.encode()).hexdigest()
            groups.setdefault(identity, {})[key] = meta
    return groups


def _require(groups, identity):
    if identity not in groups:
        raise DocumentMissing
    return groups[identity]


def documents(collection, identity=None):
    groups = _catalog(collection)
    result = []
    names = sorted(groups) if identity is None else [identity]
    for name in names:
        rows = _require(groups, name)
        source = next(iter(rows.values()))["source"]
        pages = {m["page_number"] for m in rows.values() if isinstance(m.get("page_number"), int)}
        result.append(dict(document_id=name, filename=PureWindowsPath(source).name,
                           indexed_pages=sorted(pages), chunk_count=len(rows)))
    return result


def selected_chunks(collection, identities):
    groups = _catalog(collection)
    return [key for name in dict.fromkeys(identities) for key in _require(groups, name)]


def _remove_owned_file(identity, rows, groups):
    sources = {m["source"] for m in rows.values()}
    if len(sources) != 1 or identity.startswith("legacy-"):
        return "retained"
    source = Path(sources.pop().replace("\\", "/"))
    if source.parent != Path("uploads") or source.suffix.lower() != ".pdf" or ":" in source.name:
        return "retained"
    path = UPLOAD_DIR / source.name
    try:
        if path.is_symlink() or path.resolve().parent != UPLOAD_DIR.resolve():
            return "retained"
        for other, entries in groups.items():
            if other != identity and any(PureWindowsPath(m["source"]).name.casefold()
                                         == path.name.casefold() for m in entries.values()):
                return "retained"
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != identity:
                return "retained"
        path.unlink()
        return "deleted"
    except FileNotFoundError:
        return "missing"
    except (OSError, RuntimeError):
        return "cleanup_failed"


def delete_document(collection, identity):
    with write_lock, updating(collection):
        groups = _catalog(collection)
        rows = _require(groups, identity)
        keys = list(rows)
        for start in range(0, len(keys), WRITE_BATCH_SIZE):
            batch = keys[start:start + WRITE_BATCH_SIZE]
            collection.delete(ids=batch)
            if collection.get(ids=batch, include=[])["ids"]:
                raise RuntimeError("Index deletion incomplete")
        return dict(document_id=identity, chunks_deleted=len(keys),
                    file_status=_remove_owned_file(identity, rows, groups))
