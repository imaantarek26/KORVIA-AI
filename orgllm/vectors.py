"""Embedding cache in SQLite. Vectors are created the first time they are needed."""
from array import array

from . import db

BATCH = 32


def chunk_text(chunk):
    return f"{chunk['title']} - {chunk['section']}\n{chunk['text']}"


def load_vectors(path, llm, chunks):
    """Return {chunk_id: vector} for the given chunks, or {} if embedding is unavailable."""
    wanted = {c["id"] for c in chunks}
    with db.connect(path) as conn:
        stored = {
            row["chunk_id"]: array("f", row["vector"]).tolist()
            for row in conn.execute(
                "SELECT chunk_id, vector FROM embeddings WHERE model=?", (llm.embed_model,))
            if row["chunk_id"] in wanted}
    missing = [c for c in chunks if c["id"] not in stored]
    for start in range(0, len(missing), BATCH):
        batch = missing[start:start + BATCH]
        vectors = llm.embed([chunk_text(c) for c in batch], "document")
        if vectors is None:
            return {}
        with db.connect(path) as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO embeddings(chunk_id, model, vector) VALUES(?,?,?)",
                [(c["id"], llm.embed_model, array("f", v).tobytes())
                 for c, v in zip(batch, vectors)])
        stored.update({c["id"]: v for c, v in zip(batch, vectors)})
    return stored
