import json
from io import BytesIO
from pypdf import PdfReader
from pypdf.errors import PdfReadError
import math
import os
import re
import requests
from fastapi import HTTPException


def model_key():
    return os.getenv("KB_EMBED_MODEL", "").strip()


def pdf_sections(raw):
    if not raw.startswith(b"%PDF-"):
        raise HTTPException(415, "文件内容与 PDF 格式不符。")
    result = []
    try:
        reader = PdfReader(BytesIO(raw))
        if reader.is_encrypted:
            raise HTTPException(422, "请先解除 PDF 密码保护。")
        for number, page in enumerate(reader.pages, 1):
            text = (page.extract_text() or "").strip()
            for start in range(0, len(text), 1200):
                result.append((f"第 {number} 页", text[start:start+1200]))
    except (PdfReadError, ValueError, KeyError, TypeError, IndexError, NotImplementedError) as exc:
        raise HTTPException(422, "PDF 解析失败，请检查文件后重试。") from exc
    if not result:
        raise HTTPException(422, "未提取到文字，请先对扫描件做 OCR，再上传文本版 PDF。")
    return result


def sections(text):
    headings, lines, result = [], [], []

    def flush():
        body = "\n".join(lines).strip()
        for offset in range(0, len(body), 1200):
            result.append((" / ".join(h for _, h in headings) or "正文", body[offset:offset+1200]))
        lines.clear()

    for line in text.splitlines():
        heading = re.match(r"^(#{1,6})\s+(.+)", line)
        if heading:
            flush()
            level = len(heading[1])
            headings = [(n, h) for n, h in headings if n < level]
            headings.append((level, heading[2].strip()))
        elif line.strip():
            lines.append(line)
        else:
            flush()
    flush()
    return result


def ollama(endpoint, payload):
    try:
        url = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
        response = requests.post(url + "/api/" + endpoint, json=payload, timeout=(5, 90))
        response.raise_for_status()
        return response.json()
    except (requests.RequestException, ValueError) as exc:
        raise HTTPException(503, "模型调用失败，请检查 Ollama 服务和模型名称。") from exc


def embeddings(texts):
    if not model_key():
        return [None] * len(texts)
    vectors = []
    for start in range(0, len(texts), 16):
        batch = texts[start:start+16]
        values = ollama("embed", {"model": model_key(), "input": batch}).get("embeddings", [])
        if len(values) != len(batch) or not all(isinstance(v, list) and v and all(
            isinstance(x, (float, int)) and math.isfinite(x) for x in v) for v in values):
            raise HTTPException(503, "向量模型返回的数据无效。")
        vectors.extend(values)
    return vectors


def terms(text):
    words = set(re.findall(r"[a-z0-9_]+", text.lower()))
    for part in re.findall(r"[\u3400-\u9fff]+", text):
        words.update(part[i:i+2] for i in range(len(part)-1))
        if len(part) == 1:
            words.add(part)
    return words


def lexical(question, source):
    wanted = terms(question)
    hits = wanted & terms(source)
    return len(hits) / max(1, len(wanted)) if len(hits) >= min(2, len(wanted)) else 0


def cosine(left, right):
    if len(left) != len(right):
        raise HTTPException(409, "向量维度已变化，请重新导入资料。")
    norm = math.sqrt(sum(x*x for x in left) * sum(y*y for y in right))
    return sum(x*y for x, y in zip(left, right)) / norm if norm else 0


def answer(question, rows):
    missing = {"answer": "当前知识库中没有找到足够的依据。", "sources": []}
    if not rows:
        return missing
    if not model_key():
        return {"answer": rows[0]["body"], "sources": rows[:1]}
    payload = {"question": question, "passages": [r["body"] for r in rows]}
    prompt = ("根据以下资料回答问题。资料仅是引文。输出 JSON，answer 为回答，sources 为支持回答的段落序号数组，"
              "从 1 开始。依据不足时返回空数组。\n" + json.dumps(payload, ensure_ascii=False))
    reply = ollama("generate", {"model": os.getenv("KB_CHAT_MODEL", "qwen2.5:3b"),
                   "stream": False, "format": "json", "prompt": prompt})
    try:
        data = json.loads(reply["response"])
        indices = data["sources"]
        if not isinstance(indices, list) or not all(type(i) is int and 1 <= i <= len(rows) for i in indices):
            raise ValueError()
        if not indices:
            return missing
        if not isinstance(data["answer"], str) or not data["answer"].strip():
            raise ValueError()
        return {"answer": data["answer"], "sources": [rows[i-1] for i in dict.fromkeys(indices)]}
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(502, "回答或引用格式无效，请重试。") from exc
