"""Chunking and vector-store operations shared by the rebuild and staging paths."""
import logging
import os
import shutil
import tempfile
import time
from datetime import datetime, timezone
from typing import Any, List, Optional, Tuple

from vet_ai_tutor.config import (
    ALLOW_FAISS_DESERIALIZATION, BACKUP_KEEP, BACKUPS_DIR, CHUNK_OVERLAP, CHUNK_SIZE,
    MAX_INDEX_CHUNKS, MAX_INDEX_MB, PATCH_PUBLIC_KEY_PATH, PATCH_SIGNING_KEY_PATH, VECTOR_BACKEND, VECTOR_PATH, project_path,
)
from vet_ai_tutor.embeddings import check_index_profile, read_index_info, write_index_info
from vet_ai_tutor.signing import load_faiss_index, sign, sign_faiss_index

logger = logging.getLogger(__name__)

EMBED_BATCH = 100
# Files inside the index directory that a rebuild carries over to the new index.
PRESERVED_FILES = ("quiz_bank.json",)


def vectorstore_class() -> Tuple[Any, str]:
    """Return (VectorStore class, backend name): Chroma, else FAISS."""
    if VECTOR_BACKEND == "chroma":
        try:
            from langchain_chroma import Chroma
            return Chroma, "chroma"
        except ImportError:
            logger.info("ChromaDB not installed; falling back to FAISS.")
    try:
        from langchain_community.vectorstores import FAISS
        return FAISS, "faiss"
    except ImportError as exc:
        raise RuntimeError("Neither ChromaDB nor FAISS is installed") from exc


def chunk_documents(documents: List, chunk_size: int = CHUNK_SIZE,
                    chunk_overlap: int = CHUNK_OVERLAP) -> List:
    """Split page/slide documents into chunks numbered in order."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(documents)
    for i, chunk in enumerate(chunks):
        chunk.metadata.setdefault("source", "unknown")
        chunk.metadata["chunk"] = i
    return chunks


def open_vectorstore(embeddings, path: str = VECTOR_PATH):
    """Open (or lazily create) the active index. FAISS returns None until first add."""
    VectorStore, backend = vectorstore_class()
    if backend == "chroma":
        db = VectorStore(persist_directory=path, embedding_function=embeddings)
        logger.info("Opened ChromaDB at %s (%d existing docs)", path, db._collection.count())
        return db
    if os.path.exists(os.path.join(path, "index.faiss")):
        return load_faiss_index(
            VectorStore, path, embeddings,
            allow_deserialization=ALLOW_FAISS_DESERIALIZATION,
            public_key_path=project_path(PATCH_PUBLIC_KEY_PATH),
        )
    return None


def _require_faiss_build_signing() -> None:
    if not ALLOW_FAISS_DESERIALIZATION:
        raise RuntimeError("FAISS is disabled; enable VET_ALLOW_FAISS_DESERIALIZATION only for trusted build work.")
    signing_key = project_path(PATCH_SIGNING_KEY_PATH)
    if not os.path.isfile(signing_key):
        raise RuntimeError(f"FAISS build requires a trusted signing key: {signing_key}")
    sign(b"", signing_key)


def add_documents(db, documents: List, embeddings, path: str = VECTOR_PATH):
    """Add documents to the active index in batches; returns the (possibly new) db."""
    if not documents:
        return db
    VectorStore, backend = vectorstore_class()
    if backend == "faiss":
        _require_faiss_build_signing()
    if backend == "chroma":
        for i in range(0, len(documents), EMBED_BATCH):
            logger.info("  Embedding batch %d–%d / %d...", i, min(i + EMBED_BATCH, len(documents)), len(documents))
            db.add_documents(documents[i:i + EMBED_BATCH])
        logger.info("Added %d documents to ChromaDB (total: %d)", len(documents), db._collection.count())
    else:
        new_db = VectorStore.from_documents(documents, embeddings)
        if db is None:
            db = new_db
        else:
            db.merge_from(new_db)
        os.makedirs(path, exist_ok=True)
        db.save_local(path)
        logger.info("Added %d documents to FAISS.", len(documents))
    _record_index_profile(path)
    if backend == "faiss":
        sign_faiss_index(path, project_path(PATCH_SIGNING_KEY_PATH))
    return db


def _record_index_profile(path: str) -> None:
    """Write index_info.json on first add; warn if the index uses another profile."""
    if read_index_info(path) is None:
        write_index_info(path)
        return
    warning = check_index_profile(path)
    if warning:
        logger.warning(warning)


class IndexLimitError(ValueError):
    """A new index would exceed VET_MAX_INDEX_CHUNKS or VET_MAX_INDEX_MB."""


def directory_size(path: str) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def check_index_limits(chunk_count: Optional[int] = None, path: Optional[str] = None,
                       max_chunks: Optional[int] = None, max_mb: Optional[int] = None) -> None:
    """Refuse an index that would grow past the configured limits."""
    max_chunks = MAX_INDEX_CHUNKS if max_chunks is None else max_chunks
    max_mb = MAX_INDEX_MB if max_mb is None else max_mb
    if chunk_count is not None and chunk_count > max_chunks:
        raise IndexLimitError(
            f"The new index would hold {chunk_count} chunks, over VET_MAX_INDEX_CHUNKS={max_chunks}. "
            "Remove documents or raise the limit.")
    if path is not None:
        size_mb = directory_size(path) / 1024**2
        if size_mb > max_mb:
            raise IndexLimitError(
                f"The new index is {size_mb:.0f} MB, over VET_MAX_INDEX_MB={max_mb}. "
                "Remove documents or raise the limit.")


def prune_backups(backups_dir: str = BACKUPS_DIR, keep: Optional[int] = None,
                  backend: Optional[str] = None) -> List[str]:
    """Delete all but the newest `keep` index backups. Returns the deleted paths.

    Only folders named ``backup_<backend>_*`` are touched; other folders in
    the backups directory (e.g. catalog backups) are left alone.
    """
    keep = BACKUP_KEEP if keep is None else keep
    backend = backend or VECTOR_BACKEND
    root = project_path(backups_dir)
    if keep < 1 or not os.path.isdir(root):
        return []
    backups = [os.path.join(root, name) for name in os.listdir(root)
               if name.startswith(f"backup_{backend}_") and os.path.isdir(os.path.join(root, name))]
    backups.sort(key=lambda path: (os.path.getmtime(path), path), reverse=True)
    removed = []
    for path in backups[keep:]:
        shutil.rmtree(path, ignore_errors=True)
        removed.append(path)
        logger.info("Removed old index backup %s", path)
    return removed


def build_index(chunks: List, embeddings, target: str = VECTOR_PATH,
                backups_dir: str = BACKUPS_DIR, progress=print) -> Optional[str]:
    """Build a new index beside `target`, back up the old one, and swap atomically.

    Returns the backup path (None if there was no previous index). On any
    failure the previous index stays in place.
    """
    if not chunks:
        raise ValueError("No chunks to index; refusing to replace the current vector database.")
    check_index_limits(chunk_count=len(chunks))
    VectorStore, backend = vectorstore_class()
    if backend == "faiss":
        _require_faiss_build_signing()
    target = os.path.abspath(project_path(target))
    os.makedirs(os.path.dirname(target), exist_ok=True)
    build_path = tempfile.mkdtemp(prefix=".vet-index-rebuild-", dir=os.path.dirname(target))
    try:
        if backend == "chroma":
            db = None
            started = time.time()
            for i in range(0, len(chunks), EMBED_BATCH):
                batch = chunks[i:i + EMBED_BATCH]
                if db is None:
                    db = VectorStore.from_documents(documents=batch, embedding=embeddings,
                                                    persist_directory=build_path)
                else:
                    db.add_documents(batch)
                done = i + len(batch)
                rate = done / max(time.time() - started, 1e-6)
                progress(f"  Indexed {done}/{len(chunks)} chunks "
                         f"(~{(len(chunks) - done) / rate / 60:.0f} min left)")
        else:
            VectorStore.from_documents(chunks, embeddings).save_local(build_path)
        write_index_info(build_path, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        for name in PRESERVED_FILES:
            if os.path.isfile(os.path.join(target, name)):
                shutil.copy2(os.path.join(target, name), os.path.join(build_path, name))
        if backend == "faiss":
            sign_faiss_index(build_path, project_path(PATCH_SIGNING_KEY_PATH))
        check_index_limits(path=build_path)

        backup_path = None
        previous_path = target + ".previous"
        if os.path.exists(target):
            backup_root = project_path(backups_dir)
            os.makedirs(backup_root, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
            backup_path = os.path.join(backup_root, f"backup_{backend}_rebuild_{stamp}")
            shutil.copytree(target, backup_path)
            if os.path.exists(previous_path):
                shutil.rmtree(previous_path)
            os.replace(target, previous_path)
        try:
            os.replace(build_path, target)
        except Exception:
            if os.path.exists(previous_path) and not os.path.exists(target):
                os.replace(previous_path, target)
            raise
        if os.path.exists(previous_path):
            shutil.rmtree(previous_path)
        if backup_path:
            prune_backups(backups_dir, backend=backend)
        return backup_path
    finally:
        if os.path.exists(build_path):
            shutil.rmtree(build_path, ignore_errors=True)
