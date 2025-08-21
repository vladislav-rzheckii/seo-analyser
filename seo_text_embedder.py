#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import re
import sqlite3
import time
from datetime import datetime
from typing import List, Tuple, Dict, Any
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
import torch

# -----------------------------------
# Конфигурация по умолчанию
# -----------------------------------
DEFAULT_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
REQUEST_TIMEOUT = 20
RETRY_TIMES = 2
SLEEP_BETWEEN_REQUESTS = 1.0

# Многоязычная модель (BERT-семейство)
DEFAULT_MODEL = "sentence-transformers/LaBSE"

# Чанкинг
DEFAULT_CHUNK_WORDS = 256
DEFAULT_CHUNK_OVERLAP = 64  # слов перекрытия

# -----------------------------------
# HTTP
# -----------------------------------
def fetch_html(url: str, headers=None) -> str:
    headers = headers or {"User-Agent": DEFAULT_UA, "Accept-Language": "ru,en;q=0.8"}
    last_exc = None
    for _ in range(RETRY_TIMES + 1):
        try:
            resp = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT)
            resp.encoding = resp.apparent_encoding or resp.encoding
            if 200 <= resp.status_code < 400:
                return resp.text
        except requests.RequestException as e:
            last_exc = e
        time.sleep(SLEEP_BETWEEN_REQUESTS)
    raise RuntimeError(f"Не удалось скачать {url}: {last_exc}")

def html_body_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    body = soup.body or soup
    for tag in body(["script", "style", "noscript", "template"]):
        tag.decompose()
    text = body.get_text(separator=" ", strip=True)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# -----------------------------------
# Модель и эмбеддинги
# -----------------------------------
def build_model(model_name: str = DEFAULT_MODEL) -> SentenceTransformer:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return SentenceTransformer(model_name, device=device)

def chunk_text(text: str, max_words: int, overlap: int) -> List[str]:
    words = text.split()
    if not words:
        return []
    max_words = max(1, int(max_words))
    overlap = max(0, int(overlap))
    stride = max(1, max_words - overlap)
    chunks = []
    i = 0
    while i < len(words):
        chunk = words[i : i + max_words]
        chunks.append(" ".join(chunk))
        if i + max_words >= len(words):
            break
        i += stride
    return chunks

def encode_chunks(model: SentenceTransformer, chunks: List[str]) -> np.ndarray:
    if not chunks:
        dim = model.get_sentence_embedding_dimension()
        return np.empty((0, dim), dtype=np.float32)
    embs = model.encode(
        chunks,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return embs.astype(np.float32)

def compute_doc_and_chunks(
    model: SentenceTransformer,
    text: str,
    chunk_words: int,
    chunk_overlap: int,
) -> Tuple[np.ndarray, List[str], np.ndarray]:
    chunks = chunk_text(text, chunk_words, chunk_overlap)
    emb_chunks = encode_chunks(model, chunks)
    dim = model.get_sentence_embedding_dimension()
    if emb_chunks.size == 0:
        return np.zeros(dim, dtype=np.float32), [], emb_chunks
    doc_vec = emb_chunks.mean(axis=0)
    norm = np.linalg.norm(doc_vec) or 1.0
    doc_vec = (doc_vec / norm).astype(np.float32)
    return doc_vec, chunks, emb_chunks

def embed_query(model: SentenceTransformer, query: str) -> np.ndarray:
    vec = model.encode([query], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)[0]
    return vec.astype(np.float32)

# -----------------------------------
# База данных
# -----------------------------------
DDL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS documents(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    url TEXT UNIQUE,
    text TEXT,
    embedding TEXT,
    added_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_documents_url ON documents(url);

CREATE TABLE IF NOT EXISTS chunks(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id INTEGER NOT NULL,
    chunk_idx INTEGER NOT NULL,
    text TEXT,
    embedding TEXT,
    added_at TEXT,
    FOREIGN KEY(doc_id) REFERENCES documents(id) ON DELETE CASCADE,
    UNIQUE(doc_id, chunk_idx)
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);
"""

def init_db(path: str) -> sqlite3.Connection:
    con = sqlite3.connect(path)
    con.execute("PRAGMA journal_mode=WAL;")
    con.execute("PRAGMA synchronous=NORMAL;")
    con.execute("PRAGMA temp_store=MEMORY;")
    con.execute("PRAGMA foreign_keys=ON;")
    for stmt in DDL.strip().split(";"):
        s = stmt.strip()
        if s:
            con.execute(s)
    return con

def upsert_document(con: sqlite3.Connection, url: str, text: str, embedding: np.ndarray):
    emb_json = json.dumps(embedding.tolist(), ensure_ascii=False)
    now = datetime.utcnow().isoformat(timespec="seconds") + "Z"
    con.execute(
        """
        INSERT INTO documents(url, text, embedding, added_at)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(url) DO UPDATE SET
            text=excluded.text,
            embedding=excluded.embedding,
            added_at=excluded.added_at
        """,
        (url, text, emb_json, now),
    )
    con.commit()

def upsert_chunks(con: sqlite3.Connection, url: str, chunks_text: List[str], chunks_emb: np.ndarray):
    row = con.execute("SELECT id FROM documents WHERE url = ?", (url,)).fetchone()
    if not row:
        raise RuntimeError("Документ должен быть вставлен в documents прежде, чем писать чанки.")
    doc_id = row[0]
    con.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
    now = datetime.utcnow().isoformat(timespec="seconds") + "Z"
    rows = []
    for idx, (t, e) in enumerate(zip(chunks_text, chunks_emb)):
        rows.append(
            (doc_id, idx, t, json.dumps(e.tolist(), ensure_ascii=False), now)
        )
    if rows:
        con.executemany(
            "INSERT INTO chunks(doc_id, chunk_idx, text, embedding, added_at) VALUES (?,?,?,?,?)",
            rows,
        )
    con.commit()

def load_all_doc_embeddings(con: sqlite3.Connection) -> List[Tuple[str, str, np.ndarray]]:
    rows = con.execute("SELECT url, text, embedding FROM documents").fetchall()
    out = []
    for url, text, emb_json in rows:
        vec = np.array(json.loads(emb_json), dtype=np.float32)
        out.append((url, text, vec))
    return out

def load_all_chunks(con: sqlite3.Connection) -> List[Dict[str, Any]]:
    sql = """
    SELECT d.url, c.chunk_idx, c.text, c.embedding
    FROM chunks c
    JOIN documents d ON d.id = c.doc_id
    ORDER BY d.url, c.chunk_idx
    """
    rows = con.execute(sql).fetchall()
    items = []
    for url, idx, text, emb_json in rows:
        items.append(
            {"url": url, "chunk_idx": idx, "text": text, "embedding": np.array(json.loads(emb_json), dtype=np.float32)}
        )
    return items

# -----------------------------------
# Основной сценарий
# -----------------------------------
def read_urls(source: str) -> List[str]:
    try:
        with open(source, "r", encoding="utf-8") as f:
            urls = [line.strip() for line in f if line.strip()]
    except FileNotFoundError:
        urls = [u.strip() for u in source.split(",") if u.strip()]
    urls = [u if re.match(r"^https?://", u, re.I) else "http://" + u for u in urls]
    return urls

def process_urls(
    urls: List[str],
    query: str,
    db_path: str,
    model_name: str,
    chunk_words: int,
    chunk_overlap: int,
    topk_chunks: int,
    topk_docs: int,
    doc_score: str,
    export_xlsx: str | None,
):
    con = init_db(db_path)
    model = build_model(model_name)

    # Индексация: документ + чанки
    for url in urls:
        try:
            html = fetch_html(url)
            text = html_body_text(html)
            doc_vec, chunks_text, emb_chunks = compute_doc_and_chunks(
                model, text, chunk_words, chunk_overlap
            )
            upsert_document(con, url, text, doc_vec)
            upsert_chunks(con, url, chunks_text, emb_chunks)
        except Exception as e:
            print(f"[WARN] {url}: {e}")

    # Поиск: эмбеддинг запроса
    query_vec = embed_query(model, query)

    # Ранжирование чанков
    chunks = load_all_chunks(con)
    if not chunks:
        print("Нет чанков в базе.")
        return

    E = np.vstack([it["embedding"] for it in chunks])  # (N, D)
    scores = (E @ query_vec).astype(np.float32)        # (N,)
    data_chunks = []
    for it, s in zip(chunks, scores):
        snippet = (it["text"][:200] + "…") if len(it["text"]) > 200 else it["text"]
        data_chunks.append(
            {
                "similarity": round(float(s), 4),
                "url": it["url"],
                "chunk_idx": it["chunk_idx"],
                "snippet": snippet,
            }
        )
    df_chunks = pd.DataFrame(data_chunks).sort_values("similarity", ascending=False).reset_index(drop=True)

    # Агрегация по документам
    df_docs = None
    if doc_score in {"max", "mean"}:
        agg = "max" if doc_score == "max" else "mean"
        df_docs = (
            df_chunks.groupby("url")["similarity"].agg(agg).reset_index().sort_values("similarity", ascending=False)
        )
    elif doc_score == "emb":
        docs = load_all_doc_embeddings(con)
        doc_scores = []
        qn = (np.linalg.norm(query_vec) or 1.0)
        for url, text, vec in docs:
            dn = (np.linalg.norm(vec) or 1.0)
            s = float((vec @ query_vec) / (dn * qn))
            doc_scores.append({"url": url, "similarity": round(s, 4)})
        df_docs = pd.DataFrame(doc_scores).sort_values("similarity", ascending=False)

    # Консольный вывод
    pd.set_option("display.max_colwidth", 120)
    print("\n=== ТОП чанков (релевантность к запросу) ===")
    print(df_chunks.head(topk_chunks).to_string(index=True))

    if df_docs is not None and topk_docs > 0:
        print(f"\n=== ТОП документов (метод: {doc_score}) ===")
        print(df_docs.head(topk_docs).to_string(index=False))

    # Экспорт в Excel (две вкладки)
    if export_xlsx:
        try:
            path = Path(export_xlsx)
            if path.parent and not path.parent.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
            with pd.ExcelWriter(path, engine="openpyxl") as writer:
                df_chunks.head(topk_chunks).to_excel(writer, sheet_name="top_chunks", index=False)
                if df_docs is not None:
                    df_docs.head(topk_docs).to_excel(writer, sheet_name=f"top_docs_{doc_score}", index=False)
                # Небольшая мета-вкладка
                meta = pd.DataFrame(
                    [{"query": query, "model": model_name, "chunk_words": chunk_words,
                      "chunk_overlap": chunk_overlap, "generated_at": datetime.utcnow().isoformat(timespec="seconds")+"Z"}]
                )
                meta.to_excel(writer, sheet_name="meta", index=False)
            print(f"\nФайл с отчётом сохранён: {path.resolve()}")
        except Exception as e:
            print(f"[WARN] Не удалось сохранить Excel: {e}")

def main():
    parser = argparse.ArgumentParser(description="Парсинг body, эмбеддинги по чанкам и поиск релевантных чанков/документов.")
    parser.add_argument("--urls", required=True, help="Файл с URL (по одному в строке) ИЛИ CSV-строка с URL через запятую.")
    parser.add_argument("--query", required=True, help="Основной поисковый запрос.")
    parser.add_argument("--db", default="data.db", help="Путь к SQLite базе (по умолчанию data.db).")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Имя модели (по умолчанию {DEFAULT_MODEL}).")

    # Чанкинг
    parser.add_argument("--chunk-words", type=int, default=DEFAULT_CHUNK_WORDS, help=f"Размер чанка в словах (по умолчанию {DEFAULT_CHUNK_WORDS}).")
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP, help=f"Перекрытие чанков в словах (по умолчанию {DEFAULT_CHUNK_OVERLAP}).")

    # Вывод
    parser.add_argument("--topk-chunks", type=int, default=20, help="Сколько лучших чанков показывать (по умолчанию 20).")
    parser.add_argument("--topk-docs", type=int, default=10, help="Сколько лучших документов показывать (по умолчанию 10).")
    parser.add_argument("--doc-score", choices=["max", "mean", "emb"], default="max",
                        help="Как считать рейтинг документа: максимум/среднее по чанкам или косинус с документным эмбеддингом (emb).")

    # Экспорт
    parser.add_argument("--export-xlsx", default=None, help="Путь к XLSX-файлу для экспорта (две вкладки: top_chunks и top_docs_*).")

    args = parser.parse_args()

    urls = read_urls(args.urls)
    process_urls(
        urls=urls,
        query=args.query,
        db_path=args.db,
        model_name=args.model,
        chunk_words=args.chunk_words,
        chunk_overlap=args.chunk_overlap,
        topk_chunks=args.topk_chunks,
        topk_docs=args.topk_docs,
        doc_score=args.doc_score,
        export_xlsx=args.export_xlsx,
    )

if __name__ == "__main__":
    main()
