#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
STABLE BASELINE — Streamlit-приложение: текстовый нейроанализатор релевантности
- Общая релевантность (SBERT + TF‑IDF)
- Рекомендованные фразы (NER + NP) c гибридным скорингом
- ТОП чанков по SBERT
- Экспорт XLSX (скачивание и сохранение на диск)

Зависимости:
  pip install streamlit requests beautifulsoup4 pandas numpy scikit-learn sentence-transformers spacy stop-words openpyxl
  python -m spacy download ru_core_news_md
  python -m spacy download en_core_web_md
Запуск:
  streamlit run app.py
"""

import re
import time
from typing import List, Dict, Tuple
from io import BytesIO

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import torch

# -----------------------------
# Настройки по умолчанию
# -----------------------------
DEFAULT_MODEL = "sentence-transformers/LaBSE"
UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
REQUEST_TIMEOUT = 20
RETRY = 2
SLEEP = 0.8
CHUNK_WORDS = 240
CHUNK_OVERLAP = 60
TOPK_CHUNKS = 50

NER_LABELS_KEEP = {
    "PERSON", "ORG", "GPE", "LOC", "PRODUCT", "EVENT", "WORK_OF_ART", "LAW", "LANGUAGE", "NORP",
    "FAC", "TIME", "DATE", "MONEY", "PERCENT"
}

# -----------------------------
# Загрузчики моделей
# -----------------------------
@st.cache_resource(show_spinner=False)
def load_model(model_name: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return SentenceTransformer(model_name, device=device)

@st.cache_resource(show_spinner=False)
def load_spacy_models():
    try:
        import spacy
        nlp_ru = spacy.load("ru_core_news_md", disable=["lemmatizer"])  # быстрее
    except Exception:
        nlp_ru = None
    try:
        import spacy
        nlp_en = spacy.load("en_core_web_md", disable=["lemmatizer"])  # быстрее
    except Exception:
        nlp_en = None
    return nlp_ru, nlp_en

# --- SAFE NP extractor (работает для ru, где noun_chunks недоступен) ---
from typing import Generator

def iter_noun_phrases_safe(doc, lang: str) -> "Generator":
    """Пытается вернуть doc.noun_chunks, иначе rule-based NP по POS (ru/en)."""
    try:
        for np_ in doc.noun_chunks:
            yield np_
        return
    except Exception:
        pass
    try:
        from spacy.matcher import Matcher
        from spacy.util import filter_spans
        matcher = Matcher(doc.vocab)
        matcher.add(
            "NP_ADJ_NOUN",
            [[{"POS": {"IN": ["ADJ", "NUM"]}, "OP": "*"}, {"POS": {"IN": ["NOUN", "PROPN"]}, "OP": "+"}]],
        )
        matcher.add(
            "NP_NOUN_SEQ",
            [[{"POS": {"IN": ["NOUN", "PROPN"]}, "OP": "+"}]],
        )
        spans = [doc[s:e] for _, s, e in matcher(doc)]
        for sp in filter_spans(spans):
            yield sp
    except Exception:
        return

# -----------------------------
# Скачивание и препроцесс
# -----------------------------

def fetch_html(url: str, headers=None) -> str:
    headers = headers or {"User-Agent": UA, "Accept-Language": "ru,en;q=0.8"}
    last_exc = None
    for _ in range(RETRY + 1):
        try:
            r = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT)
            r.encoding = r.apparent_encoding or r.encoding
            if 200 <= r.status_code < 400:
                return r.text
        except requests.RequestException as e:
            last_exc = e
        time.sleep(SLEEP)
    raise RuntimeError(f"Не удалось скачать {url}: {last_exc}")


def html_body_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    body = soup.body or soup
    for t in body(["script", "style", "noscript", "template"]):
        t.decompose()
    text = body.get_text(" ", strip=True)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@st.cache_data(show_spinner=False)
def detect_lang_simple(text: str) -> str:
    cyr = sum(1 for ch in text if "а" <= ch.lower() <= "я" or ch == "ё")
    lat = sum(1 for ch in text if "a" <= ch.lower() <= "z")
    return "ru" if cyr > lat else "en"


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
        chunk = words[i:i + max_words]
        chunks.append(" ".join(chunk))
        if i + max_words >= len(words):
            break
        i += stride
    return chunks


def embed_doc_and_chunks(model: SentenceTransformer, text: str, max_words: int, overlap: int) -> Tuple[np.ndarray, List[str], np.ndarray]:
    chunks = chunk_text(text, max_words, overlap)
    if not chunks:
        dim = model.get_sentence_embedding_dimension()
        return np.zeros(dim, dtype=np.float32), [], np.empty((0, dim), dtype=np.float32)
    embs = model.encode(chunks, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    doc_vec = embs.mean(axis=0)
    n = np.linalg.norm(doc_vec) or 1.0
    doc_vec = (doc_vec / n).astype(np.float32)
    return doc_vec, chunks, embs

# -----------------------------
# Фразы: NER + noun chunks
# -----------------------------
@st.cache_data(show_spinner=False)
def extract_phrases_all(texts_by_doc: Dict[str, str]) -> Dict[str, List[Tuple[str, str, str]]]:
    """Для каждого doc_id -> список (phrase, kind, label)."""
    nlp_ru, nlp_en = load_spacy_models()
    out: Dict[str, List[Tuple[str, str, str]]] = {}
    for doc_id, text in texts_by_doc.items():
        if not text:
            out[doc_id] = []
            continue
        lang = detect_lang_simple(text)
        nlp = nlp_ru if lang == "ru" else nlp_en
        if nlp is None:
            out[doc_id] = []
            continue
        doc = nlp(text)
        items: List[Tuple[str, str, str]] = []
        # NER
        for ent in doc.ents:
            if ent.label_ in NER_LABELS_KEEP:
                phr = re.sub(r"\s+", " ", ent.text.strip("«»\"'`.,:;()[] ")).strip()
                if len(phr) >= 2:
                    items.append((phr, "ent", ent.label_))
        # NP
        for np_ in iter_noun_phrases_safe(doc, lang):
            phr = re.sub(r"\s+", " ", np_.text.strip("«»\"'`.,:;()[] ")).strip()
            if phr and not re.fullmatch(r"[\W_]+", phr):
                items.append((phr, "np", None))
        # Дедуп
        seen = set()
        uniq = []
        for phr, kind, label in items:
            key = (phr.casefold(), kind, label or "")
            if key in seen:
                continue
            seen.add(key)
            uniq.append((phr, kind, label))
        out[doc_id] = uniq
    return out


_def_word_re = re.compile(r"\w+", re.U)

def word_count(text: str) -> int:
    return len(_def_word_re.findall(text))


def phrase_occurrences(text: str, phrase: str) -> int:
    p = re.escape(phrase)
    return len(re.findall(rf"(?i)(?<!\w){p}(?!\w)", text))


@st.cache_data(show_spinner=False)
def tfidf_query_similarity(query: str, docs: List[str]) -> np.ndarray:
    corpus = [query] + docs
    vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), token_pattern=r"(?u)\b[\w-]{2,}\b", min_df=1)
    X = vec.fit_transform(corpus)
    q = X[0]
    D = X[1:]
    sims = cosine_similarity(q, D).ravel()
    return sims.astype(np.float32)

# -----------------------------
# UI
# -----------------------------
st.set_page_config(page_title="Нейроанализатор релевантности", layout="wide")
st.title("🔎 Нейроанализатор релевантности — SBERT + TF‑IDF + Фразы/Чанки")

with st.sidebar:
    st.subheader("Параметры анализа")
    query = st.text_input("Ключевой запрос", value="best logo makers")
    my_url = st.text_input("Моя страница (URL)", value="https://example.com/")
    comp_urls_text = st.text_area(
        "Сайты конкурентов (каждый с новой строки)",
        value=(
            "https://turbologo.com/articles/the-best-logo-makers-2025/\n"
            "https://designlab.com/blog/top-best-ai-logo-generators-a-review/\n"
        ),
    )
    model_name = st.selectbox(
        "Модель эмбеддингов (SBERT)",
        [DEFAULT_MODEL, "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"],
        index=0,
    )
    sbert_weight = st.slider("Баланс Hybrid Score: SBERT вес", 0.0, 1.0, 0.8, 0.05)
    st.caption(f"Hybrid = SBERT*{sbert_weight:.2f} + TF‑IDF*{1 - sbert_weight:.2f}")

    with st.expander("Расширенные настройки"):
        chunk_words = st.number_input("Размер чанка (слов)", 64, 1000, CHUNK_WORDS, 16)
        chunk_overlap = st.number_input("Перекрытие (слов)", 0, 400, CHUNK_OVERLAP, 8)
        topk_chunks = st.number_input("ТОП чанков для вывода", 10, 300, TOPK_CHUNKS, 10)

    run_btn = st.button("🚀 Запустить анализ", type="primary")

# -----------------------------
# Вспомогательная отрисовка секции фраз
# -----------------------------

def render_phrases_section(docs, my_docs, comp_docs, model, q_vec, sbert_weight):
    st.subheader("Рекомендованные тематические фразы")

    texts_by_doc = {str(i): d["text"] for i, d in enumerate(docs)}
    phrases_by_doc = extract_phrases_all(texts_by_doc)

    total_comp_docs = len(comp_docs) if comp_docs else 1

    # 1) конкуренты — соберём кандидатов
    phrase_stats: Dict[str, Dict] = {}
    for d in comp_docs:
        doc_idx = docs.index(d)
        doc_id = str(doc_idx)
        text = d["text"]
        wc = word_count(text) or 1
        for phr, kind, label in phrases_by_doc.get(doc_id, []):
            ps = phrase_stats.setdefault(
                phr,
                {"kind": kind, "label": label, "comp_df": 0, "my_count": 0, "densities_comp": []},
            )
            cnt = phrase_occurrences(text, phr)
            if cnt > 0:
                ps["comp_df"] += 1
                ps["densities_comp"].append(cnt / wc)

    # 2) мой документ — употребления по всем фразам
    my_text = my_docs[0]["text"] if my_docs else ""
    my_words = word_count(my_text) or 1
    if my_text and phrase_stats:
        for ph, ps in phrase_stats.items():
            ps["my_count"] = phrase_occurrences(my_text, ph)

    if not phrase_stats:
        st.info("Не удалось извлечь фразы. Проверьте spaCy ru/en.")
        return pd.DataFrame()

    phrases = list(phrase_stats.keys())

    # SBERT-близость фразы к запросу
    phrase_embs = model.encode(
        phrases, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
    )
    sbert_phrase = (phrase_embs @ q_vec).astype(np.float32)

    # TF‑IDF-подобная важность
    N = total_comp_docs
    tfidf_vals = []
    for ph in phrases:
        ps = phrase_stats[ph]
        df = ps["comp_df"]
        idf = np.log((N + 1) / (df + 1)) + 1.0
        med_tf = float(np.median(ps["densities_comp"]) if ps["densities_comp"] else 0.0)
        tfidf_vals.append(med_tf * idf)

    tfidf_vals = np.array(tfidf_vals, dtype=np.float32)
    tmax = float(tfidf_vals.max()) if tfidf_vals.size else 0.0
    tfidf_norm = (tfidf_vals / (tmax or 1.0)).astype(np.float32) if tfidf_vals.size else tfidf_vals

    rows = []
    for i, ph in enumerate(phrases):
        ps = phrase_stats[ph]
        used_by_us = 1 if ps["my_count"] > 0 else 0
        row = {
            "Тематическая фраза": ph,
            "Тип": ps["kind"],
            "Метка": ps["label"],
            "Вес (DF)": f"{ps['comp_df']} (из {N})",
            "Плотность (медиана)": round(
                float(np.median(ps["densities_comp"]) if ps["densities_comp"] else 0.0), 4
            ),
            "Разница": 0.0,
            "Употреблено у нас": used_by_us,
            "TF-IDF": round(float(tfidf_norm[i]), 3) if tfidf_vals.size else 0.0,
            "SBERT": round(float(sbert_phrase[i]), 3),
        }
        row["Hybrid Score"] = round(
            float(sbert_weight * row["SBERT"] + (1 - sbert_weight) * row["TF-IDF"]), 3
        )
        rows.append(row)

    df_ph = pd.DataFrame(rows)

    if my_text:
        my_cnts = [phrase_occurrences(my_text, ph) for ph in df_ph["Тематическая фраза"]]
        my_norm = np.array(my_cnts, dtype=float) / (my_words or 1)
        med_comp = df_ph["Плотность (медиана)"].to_numpy(dtype=float)
        df_ph["Разница"] = np.maximum(0.0, med_comp - my_norm).round(4)

    df_ph = df_ph.sort_values(["Hybrid Score", "SBERT", "TF-IDF"], ascending=False).reset_index(drop=True)
    st.dataframe(df_ph, use_container_width=True)
    return df_ph

# -----------------------------
# Основной обработчик
# -----------------------------
if run_btn:
    if not query.strip():
        st.error("Укажите ключевой запрос")
        st.stop()

    urls: List[str] = []
    if my_url.strip():
        urls.append(my_url.strip())
    comp_urls = [u.strip() for u in comp_urls_text.splitlines() if u.strip()]
    urls.extend(comp_urls)

    if not urls:
        st.error("Добавьте хотя бы один URL")
        st.stop()

    model = load_model(model_name)

    # Скачиваем и обрабатываем страницы
    docs: List[Dict] = []
    progress = st.progress(0.0, text="Скачивание и обработка страниц…")
    for i, url in enumerate(urls):
        try:
            html = fetch_html(url)
            text = html_body_text(html)
            doc_vec, chunks, emb_chunks = embed_doc_and_chunks(
                model, text, int(chunk_words), int(chunk_overlap)
            )
            docs.append({
                "url": url,
                "text": text,
                "doc_vec": doc_vec,
                "chunks": chunks,
                "emb_chunks": emb_chunks,
            })
        except Exception as e:
            st.warning(f"[WARN] {url}: {e}")
        progress.progress((i + 1) / len(urls))

    if not docs:
        st.error("Не удалось обработать ни одной страницы")
        st.stop()

    my_docs = [d for d in docs if d["url"].strip() == my_url.strip()]
    comp_docs = [d for d in docs if d["url"].strip() != my_url.strip()]

    # Векторы запроса
    q_vec = load_model(model_name).encode(
        [query], convert_to_numpy=True, normalize_embeddings=True
    )[0].astype(np.float32)

    # SBERT/TF‑IDF для документов
    for d in docs:
        v = d["doc_vec"]
        d["sbert_sim"] = float(
            np.dot(v, q_vec) / ((np.linalg.norm(v) or 1.0) * (np.linalg.norm(q_vec) or 1.0))
        )
    tfidf_sims = tfidf_query_similarity(query, [d["text"] for d in docs])
    for d, s in zip(docs, tfidf_sims):
        d["tfidf_sim"] = float(s)

    df_rel = pd.DataFrame(
        [
            {
                "Источник": d["url"],
                "Близость SBERT": round(d["sbert_sim"], 3),
                "Близость TF‑IDF": round(d["tfidf_sim"], 3),
            }
            for d in docs
        ]
    )

    st.subheader("Общая релевантность страниц ключевому запросу")
    st.dataframe(df_rel, use_container_width=True, hide_index=True)

    # Фразы/сущности
    df_ph = render_phrases_section(docs, my_docs, comp_docs, model, q_vec, sbert_weight)

    # ТОП чанков по SBERT
    st.subheader("ТОП чанков по близости к запросу (SBERT)")
    rows_ch = []
    for d in docs:
        E = d["emb_chunks"]
        if E.size == 0:
            continue
        sims = (E @ q_vec).astype(np.float32)
        for idx, s in enumerate(sims):
            ch_text = d["chunks"][idx]
            snippet = (ch_text[:220] + "…") if len(ch_text) > 220 else ch_text
            rows_ch.append({
                "similarity": float(s),
                "url": d["url"],
                "chunk_idx": idx,
                "snippet": snippet,
            })
    if rows_ch:
        df_chunks = pd.DataFrame(rows_ch).sort_values("similarity", ascending=False).head(int(topk_chunks)).reset_index(drop=True)
        st.dataframe(df_chunks, use_container_width=True)
    else:
        df_chunks = pd.DataFrame(columns=["similarity", "url", "chunk_idx", "snippet"])
        st.info("Нет чанков для отображения.")

    # ---------------- Экспорт отчёта ----------------
    st.subheader("Экспорт отчёта")

    def _pick_engine():
        try:
            import openpyxl  # noqa
            return "openpyxl"
        except Exception:
            try:
                import xlsxwriter  # noqa
                return "xlsxwriter"
            except Exception:
                return None

    fn = st.text_input("Имя XLSX-файла", value="analysis_report.xlsx")

    engine = _pick_engine()
    if engine is None:
        st.warning(
            "Нужен openpyxl или xlsxwriter для экспорта XLSX: `pip install openpyxl` или `pip install xlsxwriter`."
        )
    else:
        try:
            buf = BytesIO()
            with pd.ExcelWriter(buf, engine=engine) as writer:
                df_rel.to_excel(writer, sheet_name="overall_relevance", index=False)
                if isinstance(df_ph, pd.DataFrame) and not df_ph.empty:
                    df_ph.to_excel(writer, sheet_name="recommended_phrases", index=False)
                if isinstance(df_chunks, pd.DataFrame) and not df_chunks.empty:
                    df_chunks.to_excel(writer, sheet_name="top_chunks", index=False)
                meta = pd.DataFrame(
                    [
                        {
                            "query": query,
                            "model": model_name,
                            "sbert_weight": sbert_weight,
                            "chunk_words": int(chunk_words),
                            "chunk_overlap": int(chunk_overlap),
                        }
                    ]
                )
                meta.to_excel(writer, sheet_name="meta", index=False)
            buf.seek(0)
            st.download_button(
                "⬇️ Скачать XLSX",
                data=buf,
                file_name=fn,
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
        except Exception as e:
            st.error(f"Не удалось собрать Excel: {e}")

    save_path = st.text_input("Или сохранить на диск (полный путь)", value="")
    if save_path and engine:
        if st.button("💾 Сохранить на диск"):
            try:
                import os
                folder = os.path.dirname(save_path)
                if folder:
                    os.makedirs(folder, exist_ok=True)
                with pd.ExcelWriter(save_path, engine=engine) as writer:
                    df_rel.to_excel(writer, sheet_name="overall_relevance", index=False)
                    if isinstance(df_ph, pd.DataFrame) and not df_ph.empty:
                        df_ph.to_excel(writer, sheet_name="recommended_phrases", index=False)
                    if isinstance(df_chunks, pd.DataFrame) and not df_chunks.empty:
                        df_chunks.to_excel(writer, sheet_name="top_chunks", index=False)
                    meta = pd.DataFrame(
                        [
                            {
                                "query": query,
                                "model": model_name,
                                "sbert_weight": sbert_weight,
                                "chunk_words": int(chunk_words),
                                "chunk_overlap": int(chunk_overlap),
                            }
                        ]
                    )
                    meta.to_excel(writer, sheet_name="meta", index=False)
                st.success(f"Файл сохранён: {save_path}")
            except Exception as e:
                st.error(f"Не удалось сохранить файл: {e}")

# -----------------------------
# Подвал
# -----------------------------
st.caption(
    "SBERT + TF‑IDF гибрид, NER/NP фразы (spaCy), анализ чанков. Для больших массивов URL лучше работать от индекса в БД."
)
