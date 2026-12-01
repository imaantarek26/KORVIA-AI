"""SQLite storage for users, documents, chunks, embeddings and run traces."""
import sqlite3
from contextlib import contextmanager

ROLES = ("employee", "hr", "admin")

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(
  id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL,
  password_hash TEXT NOT NULL, role TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS profiles(
  user_id INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
  display_name TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS documents(
  id INTEGER PRIMARY KEY, title TEXT NOT NULL, filename TEXT NOT NULL,
  department TEXT NOT NULL, version INTEGER NOT NULL, roles TEXT NOT NULL,
  is_current INTEGER NOT NULL DEFAULT 1,
  uploaded_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS chunks(
  id INTEGER PRIMARY KEY,
  document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  section TEXT NOT NULL, text TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS questions(
  id INTEGER PRIMARY KEY, username TEXT, role TEXT, question TEXT,
  answered INTEGER, asked_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS embeddings(
  chunk_id INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
  model TEXT NOT NULL, vector BLOB NOT NULL, PRIMARY KEY(chunk_id, model));
CREATE TABLE IF NOT EXISTS traces(
  id INTEGER PRIMARY KEY, username TEXT NOT NULL, role TEXT NOT NULL,
  question TEXT NOT NULL, answered INTEGER NOT NULL, mode TEXT NOT NULL,
  latency_ms INTEGER NOT NULL, steps TEXT NOT NULL, feedback INTEGER,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP);
"""


@contextmanager
def connect(path):
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init(path):
    with connect(path) as c:
        c.executescript(SCHEMA)


def current_document(c, title):
    return c.execute(
        "SELECT * FROM documents WHERE lower(title)=lower(?) AND is_current=1",
        (title,)).fetchone()


def add_document(c, title, filename, department, roles, chunks):
    """Store a document. A repeated title becomes the next version."""
    unknown = set(roles) - set(ROLES)
    if unknown:
        raise ValueError(f"Unknown role(s): {', '.join(sorted(unknown))}")
    if not chunks:
        raise ValueError("No readable text found (scanned PDFs need OCR).")
    roles = sorted(set(roles) | {"admin"})
    previous = current_document(c, title)
    version = previous["version"] + 1 if previous else 1
    if previous:
        c.execute("UPDATE documents SET is_current=0 WHERE id=?", (previous["id"],))
    doc_id = c.execute(
        "INSERT INTO documents(title,filename,department,version,roles) VALUES(?,?,?,?,?)",
        (title, filename, department, version, ",".join(roles))).lastrowid
    c.executemany(
        "INSERT INTO chunks(document_id,section,text) VALUES(?,?,?)",
        [(doc_id, section, text) for section, text in chunks])
    return doc_id, version


def visible_chunks(c, role):
    """Only current documents that this role may read. Runs BEFORE any search."""
    return [dict(r) for r in c.execute(
        """SELECT ch.id, ch.section, ch.text, d.title, d.version, d.department
           FROM chunks ch JOIN documents d ON d.id = ch.document_id
           WHERE d.is_current = 1 AND instr(',' || d.roles || ',', ',' || ? || ',') > 0
           ORDER BY ch.id""", (role,))]
