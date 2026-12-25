import hashlib
import json
from contextlib import asynccontextmanager
from pathlib import PureWindowsPath
from uuid import uuid4

from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel, Field
from backend import engine, store


@asynccontextmanager
async def lifespan(app):
    store.initialize()
    yield


app = FastAPI(title="个人知识库问答", lifespan=lifespan)


class Library(BaseModel):
    name: str = Field(min_length=1, max_length=100)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


def uid():
    return uuid4().hex


def require_library(q, lib):
    if not q("SELECT id FROM libraries WHERE id=?", (lib,)).fetchone():
        raise HTTPException(404, "找不到知识库。")


@app.get("/status")
def status():
    return {"mode": "Ollama" if engine.model_key() else "本地原文摘录",
            "database": "PostgreSQL" if store.postgres() else "SQLite"}


@app.get("/libraries")
def libraries():
    with store.database() as q:
        return [dict(r) for r in q("SELECT id,name FROM libraries ORDER BY name").fetchall()]


@app.post("/libraries")
def create_library(payload: Library):
    name = payload.name.strip()
    if not name:
        raise HTTPException(422, "请输入知识库名称。")
    with store.database() as q:
        q("INSERT INTO libraries VALUES(?,?) ON CONFLICT(name) DO NOTHING", (uid(), name))
        return dict(q("SELECT id,name FROM libraries WHERE name=?", (name,)).fetchone())


@app.get("/libraries/{lib}/documents")
def documents(lib: str):
    with store.database() as q:
        require_library(q, lib)
        return [dict(r) for r in q("SELECT id,name,active FROM docs WHERE lib=? ORDER BY name", (lib,)).fetchall()]


@app.post("/libraries/{lib}/documents")
def upload(lib: str, file: UploadFile):
    name = PureWindowsPath(file.filename or "").name
    suffix = name.lower()
    if not suffix.endswith((".md", ".pdf", ".html", ".htm", ".zip")):
        raise HTTPException(415, "请选择 Markdown、PDF、HTML 或 HTML ZIP 文件。")
    pdf = suffix.endswith(".pdf")
    html = suffix.endswith((".html", ".htm"))
    html_zip = suffix.endswith(".zip")
    limit = 512 if html_zip else 20 if pdf else 5 if html else 1
    raw = file.file.read(limit*1024*1024 + 1)
    if len(raw) > limit*1024*1024:
        raise HTTPException(413, f"当前格式支持 {limit} MB 以内的文件。")
    try:
        if pdf:
            parts = engine.pdf_sections(raw)
        elif html:
            parts = engine.html_sections(raw)
        elif html_zip:
            parts = engine.html_zip_sections(raw)
        else:
            parts = engine.sections(raw.decode("utf-8-sig"))
    except UnicodeDecodeError:
        raise HTTPException(422, "笔记需要使用 UTF-8 编码。")
    if not parts:
        raise HTTPException(422, "笔记缺少可检索的正文。")
    key = engine.model_key()
    digest = hashlib.sha256(raw).hexdigest()
    with store.database() as q:
        require_library(q, lib)
        q("INSERT INTO docs(id,lib,name) VALUES(?,?,?) ON CONFLICT(lib,name) DO NOTHING", (uid(), lib, name))
        lock = " FOR UPDATE" if store.postgres() else ""
        doc = q("SELECT id FROM docs WHERE lib=? AND name=?" + lock, (lib, name)).fetchone()["id"]
        old = q("SELECT id FROM versions WHERE doc=? AND digest=? AND model=?", (doc, digest, key)).fetchone()
        version = old["id"] if old else uid()
        if not old:
            vectors = engine.embeddings([h + "\n" + b for h, b in parts])
            q("INSERT INTO versions VALUES(?,?,?,?,?)", (version, doc, digest, raw, key))
            for pos, ((heading, body), vec) in enumerate(zip(parts, vectors), 1):
                q("INSERT INTO chunks VALUES(?,?,?,?,?,?)",
                  (uid(), version, heading, pos, body, json.dumps(vec) if vec else None))
        q("UPDATE docs SET active=? WHERE id=?", (version, doc))
        return {"id": doc, "version": version, "chunks": len(parts), "reused": bool(old)}


@app.delete("/libraries/{lib}/documents/{doc}")
def remove_document(lib: str, doc: str):
    with store.database() as q:
        changed = q("UPDATE docs SET active=NULL WHERE id=? AND lib=?", (doc, lib))
        if not changed.rowcount:
            raise HTTPException(404, "当前知识库中找不到该资料。")
        q("DELETE FROM chunks WHERE version IN (SELECT id FROM versions WHERE doc=?)", (doc,))
        q("DELETE FROM versions WHERE doc=?", (doc,))
        q("DELETE FROM docs WHERE id=? AND lib=?", (doc, lib))
    return {"removed": doc}


SOURCE = """SELECT c.id,c.heading,c.position,c.body,c.version,d.name
            FROM chunks c JOIN versions v ON v.id=c.version JOIN docs d ON d.id=v.doc"""


@app.get("/libraries/{lib}/sources/{chunk}")
def source(lib: str, chunk: str):
    with store.database() as q:
        row = q(SOURCE + " WHERE d.lib=? AND c.id=?", (lib, chunk)).fetchone()
        if not row:
            raise HTTPException(404, "找不到引用。")
        return dict(row)


@app.post("/libraries/{lib}/questions")
def ask(lib: str, payload: Question):
    question = payload.question.strip()
    if not question:
        raise HTTPException(422, "请输入问题。")
    key = engine.model_key()
    with store.database() as q:
        require_library(q, lib)
        where = " WHERE d.lib=? AND d.active=v.id AND v.model=?"
        if key and store.postgres():
            vector = json.dumps(engine.embeddings([question])[0])
            candidates = q(SOURCE + where + " ORDER BY c.embedding <=> CAST(? AS vector) LIMIT 5",
                           (lib, key, vector)).fetchall()
            ranked = [dict(r) for r in candidates]
        else:
            sql = SOURCE.replace("SELECT c.id", "SELECT c.embedding,c.id")
            candidates = q(sql + where, (lib, key)).fetchall()
            vector = engine.embeddings([question])[0] if key and candidates else None
            scored = []
            for result in candidates:
                row = dict(result)
                stored = row.pop("embedding")
                score = (engine.cosine(vector, json.loads(stored)) if vector else
                         engine.lexical(question, row["heading"] + " " + row["body"]))
                if score > (0 if vector else 0.15):
                    scored.append((score, row))
            ranked = [row for _, row in sorted(scored, key=lambda s: -s[0])[:5]]
    return engine.answer(question, ranked)
