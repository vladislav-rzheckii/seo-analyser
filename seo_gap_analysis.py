#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sqlite3
import json
import argparse
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd

# ---------------- stopwords (ru) ----------------
try:
    from stop_words import get_stop_words
    RU_STOP = set(get_stop_words("russian"))
except Exception:
    RU_STOP = set("""
и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только ее мне было вот от меня ещё нет о из ему теперь когда даже ну вдруг ли если уже или ни быть был него до вас нибудь опять уж вам ведь там потом себя ничто ей может они тут где есть надо ней для мы тебя их чем была сам чтоб без будто чего раз тоже себе под ним такая через эти нас про всего них какая много разве три эту моя впрочем хорошо свою этой перед иногда лучше чуть том нельзя такой им более всегда конечно всю между
""".split())

# ---------------- utils ----------------
def domain_of(url: str) -> str:
    try:
        netloc = urlparse(url).netloc.lower()
        return netloc.lstrip("www.")
    except Exception:
        return url

def is_my_url(url: str, my_domain: str) -> bool:
    d = domain_of(url)
    md = my_domain.lower().strip().lstrip("www.")
    return d.endswith(md)

def load_documents(con: sqlite3.Connection):
    rows = con.execute("SELECT url, text, embedding FROM documents").fetchall()
    docs = []
    for url, text, emb_json in rows:
        try:
            vec = np.array(json.loads(emb_json), dtype=np.float32)
        except Exception:
            vec = None
        docs.append({"url": url, "text": text or "", "embedding": vec})
    return docs

def load_chunks(con: sqlite3.Connection):
    sql = """
    SELECT d.url, c.chunk_idx, c.text, c.embedding
    FROM chunks c JOIN documents d ON d.id = c.doc_id
    ORDER BY d.url, c.chunk_idx
    """
    rows = con.execute(sql).fetchall()
    items = []
    for url, idx, text, emb_json in rows:
        vec = np.array(json.loads(emb_json), dtype=np.float32)
        items.append({"url": url, "chunk_idx": idx, "text": text or "", "emb": vec})
    return items

def load_headings(con: sqlite3.Connection):
    sql = """
    SELECT d.url, h.level, h.ord, h.text
    FROM headings h JOIN documents d ON d.id = h.doc_id
    ORDER BY d.url, h.ord
    """
    try:
        return pd.read_sql_query(sql, con)
    except Exception:
        return pd.DataFrame(columns=["url", "level", "ord", "text"])

def ensure_engine():
    try:
        import openpyxl  # noqa
        return "openpyxl"
    except Exception:
        try:
            import xlsxwriter  # noqa
            return "xlsxwriter"
        except Exception:
            return None

# ---------------- semantic gaps ----------------
def semantic_gaps(my_chunks, comp_chunks, query_vec, min_query_sim=0.35, max_overlap_sim=0.60, topk=300):
    import math
    cols = ["url", "chunk_idx", "query_similarity", "best_overlap_with_my_chunks", "snippet"]
    if len(comp_chunks) == 0:
        return pd.DataFrame(columns=cols)

    C = np.vstack([c["emb"] for c in comp_chunks])  # (Nc, D)
    q_scores = (C @ query_vec).astype(np.float32)

    if len(my_chunks) == 0:
        best_my = np.zeros(len(comp_chunks), dtype=np.float32)
    else:
        M = np.vstack([m["emb"] for m in my_chunks])  # (Nm, D)
        # батч по столбцам, чтобы не раздувать память
        step = max(1, 2000000 // max(1, M.shape[0]))
        best_my = np.empty(len(comp_chunks), dtype=np.float32)
        for i in range(0, C.shape[0], step):
            sub = C[i:i+step] @ M.T  # (b, Nm)
            best_my[i:i+step] = sub.max(axis=1)

    rows = []
    for comp, qs, ms in zip(comp_chunks, q_scores, best_my):
        if qs >= min_query_sim and ms <= max_overlap_sim:
            snippet = (comp["text"][:220] + "…") if len(comp["text"]) > 220 else comp["text"]
            rows.append({
                "url": comp["url"],
                "chunk_idx": comp["chunk_idx"],
                "query_similarity": round(float(qs), 4),
                "best_overlap_with_my_chunks": round(float(ms), 4),
                "snippet": snippet,
            })
    if not rows:
        return pd.DataFrame(columns=cols)

    df = pd.DataFrame(rows, columns=cols).sort_values(
        ["query_similarity", "best_overlap_with_my_chunks"],
        ascending=[False, True]
    ).head(topk).reset_index(drop=True)
    return df

# ---------------- lexical gaps ----------------
def lexical_gaps_tfidf(
    my_texts, comp_texts,
    mode="word", max_features=8000, min_df=2, topn=300,
    char_ngram_min=3, char_ngram_max=5
):
    from sklearn.feature_extraction.text import TfidfVectorizer

    cols = ["ngram", "tfidf_my", "tfidf_comp", "gap"]
    if len(my_texts) == 0 or len(comp_texts) == 0:
        return pd.DataFrame(columns=cols)

    def build_vectorizer(_mode):
        if _mode == "word":
            return TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 3),
                token_pattern=r"(?u)\b[\w-]{2,}\b",
                min_df=min_df,
                max_features=max_features,
                stop_words=list(RU_STOP),
                lowercase=True,
            )
        else:  # char mode
            return TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(char_ngram_min, char_ngram_max),
                min_df=min_df,
                max_features=max_features,
                lowercase=True,
            )

    corpus = my_texts + comp_texts
    labels = np.array([0]*len(my_texts) + [1]*len(comp_texts))

    vec = build_vectorizer(mode)
    X = vec.fit_transform(corpus)  # (N, V)

    # Фоллбек: если словарь пуст/почти пуст — пробуем символьные n-граммы
    if X.shape[1] == 0 and mode == "word":
        vec = build_vectorizer("char")
        X = vec.fit_transform(corpus)

    if X.shape[1] == 0:
        return pd.DataFrame(columns=cols)

    feats = vec.get_feature_names_out()

    my_mask = labels == 0
    comp_mask = labels == 1
    my_mean = X[my_mask].mean(axis=0).A1 if my_mask.any() else np.zeros(X.shape[1])
    comp_mean = X[comp_mask].mean(axis=0).A1 if comp_mask.any() else np.zeros(X.shape[1])

    gap = comp_mean - my_mean
    order = np.argsort(-gap)
    rows = []
    for idx in order[:topn]:
        rows.append({
            "ngram": feats[idx],
            "tfidf_my": round(float(my_mean[idx]), 6),
            "tfidf_comp": round(float(comp_mean[idx]), 6),
            "gap": round(float(gap[idx]), 6),
        })
    return pd.DataFrame(rows, columns=cols)

# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser(description="Анализ конкурентов и контентные гэпы (на основе data.db).")
    ap.add_argument("--db", default="data.db", help="Путь к SQLite базе, созданной основным парсером.")
    ap.add_argument("--my-domain", required=True, help="Твой домен, напр. mysite.ru (без https://).")
    ap.add_argument("--query", required=True, help="Поисковый запрос для приоритезации.")
    ap.add_argument("--model", default=None, help="Имя модели для эмбеддингов запроса (та же, что при индексации), иначе семантические метрики пропущены.")
    ap.add_argument("--min-query-sim", type=float, default=0.35, help="Порог релевантности чанка конкурентов к запросу.")
    ap.add_argument("--max-overlap-sim", type=float, default=0.60, help="Максимальная близость к моим чанкам, чтобы считать это гэпом.")
    ap.add_argument("--export-xlsx", default="reports/gaps_report.xlsx", help="Куда сохранить Excel.")
    # Lexical
    ap.add_argument("--lex-mode", choices=["word", "char"], default="word", help="Режим TF-IDF для lexical_gaps.")
    ap.add_argument("--lex-min-df", type=int, default=2, help="min_df для TF-IDF.")
    ap.add_argument("--lex-max-features", type=int, default=8000, help="max_features для TF-IDF.")
    ap.add_argument("--lex-topn", type=int, default=300, help="Сколько n-грамм выводить.")
    ap.add_argument("--debug", action="store_true", help="Печать диагностической информации.")
    args = ap.parse_args()

    con = sqlite3.connect(args.db)

    # Данные
    docs = load_documents(con)
    chunks = load_chunks(con)
    heads_df = load_headings(con)

    # Разделение на мои/конкуренты
    my_docs = [d for d in docs if is_my_url(d["url"], args.my_domain)]
    comp_docs = [d for d in docs if not is_my_url(d["url"], args.my_domain)]
    my_chunks = [c for c in chunks if is_my_url(c["url"], args.my_domain)]
    comp_chunks = [c for c in chunks if not is_my_url(c["url"], args.my_domain)]

    if args.debug:
        print(f"[dbg] docs: my={len(my_docs)} comp={len(comp_docs)} | chunks: my={len(my_chunks)} comp={len(comp_chunks)}")
        print(f"[dbg] sample my url: {my_docs[0]['url'] if my_docs else '—'}")
        print(f"[dbg] sample comp url: {comp_docs[0]['url'] if comp_docs else '—'}")

    # Семантические штуки
    if args.model:
        from sentence_transformers import SentenceTransformer
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = SentenceTransformer(args.model, device=device)
        q_vec = model.encode([args.query], convert_to_numpy=True, normalize_embeddings=True)[0].astype(np.float32)
        df_sem = semantic_gaps(my_chunks, comp_chunks, q_vec, args.min_query_sim, args.max_overlap_sim, topk=300)

        # Топ чанков — раздельно
        def rank_chunks(ch_list):
            if not ch_list:
                return pd.DataFrame(columns=["url", "chunk_idx", "query_similarity", "snippet"])
            C = np.vstack([c["emb"] for c in ch_list])
            qs = (C @ q_vec).astype(np.float32)
            rows = []
            for ch, s in zip(ch_list, qs):
                rows.append({
                    "url": ch["url"],
                    "chunk_idx": ch["chunk_idx"],
                    "query_similarity": round(float(s), 4),
                    "snippet": (ch["text"][:200] + "…") if len(ch["text"]) > 200 else ch["text"]
                })
            return pd.DataFrame(rows).sort_values("query_similarity", ascending=False).head(100).reset_index(drop=True)

        top_chunks_my = rank_chunks(my_chunks)
        top_chunks_comp = rank_chunks(comp_chunks)

        # Топ документов — раздельно
        def rank_docs(dlist):
            rows = []
            for d in dlist:
                vec = d["embedding"]
                if vec is None or vec.size == 0:
                    continue
                s = float((vec @ q_vec) / ((np.linalg.norm(vec) or 1.0)*(np.linalg.norm(q_vec) or 1.0)))
                rows.append({"url": d["url"], "similarity": round(s, 4)})
            if not rows:
                return pd.DataFrame(columns=["url", "similarity"])
            return pd.DataFrame(rows).sort_values("similarity", ascending=False).head(100).reset_index(drop=True)

        top_docs_my = rank_docs(my_docs)
        top_docs_comp = rank_docs(comp_docs)

    else:
        df_sem = pd.DataFrame(columns=["url","chunk_idx","query_similarity","best_overlap_with_my_chunks","snippet"])
        top_chunks_my = pd.DataFrame(columns=["url","chunk_idx","query_similarity","snippet"])
        top_chunks_comp = pd.DataFrame(columns=["url","chunk_idx","query_similarity","snippet"])
        top_docs_my = pd.DataFrame(columns=["url","similarity"])
        top_docs_comp = pd.DataFrame(columns=["url","similarity"])

    # Лексические гэпы
    my_texts = [d["text"] for d in my_docs]
    comp_texts = [d["text"] for d in comp_docs]
    df_lex = lexical_gaps_tfidf(
        my_texts, comp_texts,
        mode=args.lex_mode,
        max_features=args.lex_max_features,
        min_df=args.lex_min_df,
        topn=args.lex_topn
    )

    # Экспорт
    engine = ensure_engine()
    if not engine:
        print("[WARN] Установи openpyxl или xlsxwriter для экспорта XLSX.")
        return
    out = Path(args.export_xlsx)
    out.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out, engine=engine) as writer:
        df_sem.to_excel(writer, sheet_name="semantic_gaps", index=False)
        df_lex.to_excel(writer, sheet_name="lexical_gaps", index=False)
        heads_df.to_excel(writer, sheet_name="headings", index=False)
        top_chunks_my.to_excel(writer, sheet_name="top_chunks_my", index=False)
        top_chunks_comp.to_excel(writer, sheet_name="top_chunks_comp", index=False)
        top_docs_my.to_excel(writer, sheet_name="top_docs_my", index=False)
        top_docs_comp.to_excel(writer, sheet_name="top_docs_comp", index=False)
        meta = pd.DataFrame([{
            "my_domain": args.my_domain,
            "query": args.query,
            "min_query_sim": args.min_query_sim,
            "max_overlap_sim": args.max_overlap_sim,
            "model": args.model or "N/A",
            "lex_mode": args.lex_mode,
            "lex_min_df": args.lex_min_df,
            "lex_max_features": args.lex_max_features
        }])
        meta.to_excel(writer, sheet_name="meta", index=False)
    print(f"Отчёт сохранён: {out.resolve()}")
    print("Страницы: semantic_gaps, lexical_gaps, headings, top_chunks_my, top_chunks_comp, top_docs_my, top_docs_comp, meta")

if __name__ == "__main__":
    main()
