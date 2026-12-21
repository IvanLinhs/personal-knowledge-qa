import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path


def postgres():
    return bool(os.getenv("DATABASE_URL"))


@contextmanager
def database():
    if postgres():
        import psycopg
        from psycopg.rows import dict_row
        conn = psycopg.connect(os.environ["DATABASE_URL"], row_factory=dict_row)
    else:
        path = Path(os.getenv("KB_PATH", "data/knowledge.sqlite3"))
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, timeout=20)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
    try:
        def query(sql, args=()):
            return conn.execute(sql.replace("?", "%s") if postgres() else sql, args)
        yield query
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.close()


def initialize():
    with database() as q:
        if postgres():
            q("CREATE EXTENSION IF NOT EXISTS vector")
        embedding = "vector" if postgres() else "TEXT"
        binary = "BYTEA" if postgres() else "BLOB"
        q("CREATE TABLE IF NOT EXISTS libraries(id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE)")
        q("""CREATE TABLE IF NOT EXISTS docs(id TEXT PRIMARY KEY, lib TEXT NOT NULL REFERENCES libraries(id),
             name TEXT NOT NULL, active TEXT, UNIQUE(lib,name))""")
        q(f"""CREATE TABLE IF NOT EXISTS versions(id TEXT PRIMARY KEY, doc TEXT NOT NULL REFERENCES docs(id),
             digest TEXT NOT NULL, original {binary} NOT NULL, model TEXT NOT NULL, UNIQUE(doc,digest,model))""")
        q(f"""CREATE TABLE IF NOT EXISTS chunks(id TEXT PRIMARY KEY, version TEXT NOT NULL REFERENCES versions(id),
             heading TEXT NOT NULL, position INTEGER NOT NULL, body TEXT NOT NULL, embedding {embedding})""")
        q("CREATE INDEX IF NOT EXISTS chunks_by_version ON chunks(version)")
