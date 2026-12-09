# ============================================================
# Dashboard Pengujian mDeBERTa-v3 NER untuk Email Promosi Panjang
# Jalankan: streamlit run app.py
# Struktur folder yang disarankan:
# .
# ├── app.py
# ├── requirements.txt
# └── mdeberta-v3-email-promo-ner/
#     ├── config.json
#     ├── model.safetensors
#     ├── tokenizer.json, tokenizer_config.json
#     └── labels.json  (opsional, dari notebook training)
# ============================================================

import json
import os
import re
import time
from collections import Counter
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

try:
    from streamlit_js_eval import streamlit_js_eval
except Exception:  # package opsional untuk tombol paste
    streamlit_js_eval = None

# -----------------------------
# Konfigurasi halaman
# -----------------------------
st.set_page_config(
    page_title="NER Email Promo",
    page_icon="📩",
    layout="wide",
    initial_sidebar_state="expanded",
)

ENTITY_COLORS = {
    "PROMO_ITEM": "#6C63FF",
    "COMPANY": "#00B894",
    "BRAND": "#0984E3",
    "PRICE": "#E17055",
    "PRICE/SALARY": "#E17055",
    "DISCOUNT": "#D63031",
    "BENEFIT": "#FDCB6E",
    "LOCATION": "#00CEC9",
    "DATE": "#A29BFE",
    "DEADLINE": "#E84393",
    "CALL_TO_ACTION": "#2D3436",
    "PERSON": "#FAB1A0",
}

DEFAULT_SAMPLE = """Promo spesial dari GrabFood! Dapatkan diskon 60% sampai Rp 25.000 khusus pengguna GrabUnlimited.
Berlaku sampai 31 Desember 2026 di Jakarta. Klik sekarang untuk menikmati voucher dan gratis ongkir khusus pelanggan setia."""

st.markdown(
    """
<style>
    .main {background: linear-gradient(135deg, #f7f8ff 0%, #ffffff 45%, #f8fbff 100%);}
    .hero-card {
        padding: 1.4rem 1.6rem; border-radius: 24px;
        background: linear-gradient(135deg, #111827 0%, #334155 100%);
        color: white; box-shadow: 0 18px 50px rgba(15,23,42,.18);
        margin-bottom: 1.2rem;
    }
    .hero-card h1 {font-size: 2rem; margin: 0; line-height: 1.15;}
    .hero-card p {opacity: .9; margin-top: .5rem; font-size: 1rem;}
    .metric-card {
        padding: 1rem; border-radius: 18px; background: white;
        box-shadow: 0 10px 30px rgba(15,23,42,.08); border: 1px solid #eef2ff;
    }
    .result-frame {
        border: 1px solid #e5e7eb; border-radius: 20px; padding: 1rem;
        background: rgba(255,255,255,.92); box-shadow: 0 12px 36px rgba(15,23,42,.07);
        min-height: 120px;
    }
    .entity-chip {
        display: inline-block; padding: .22rem .55rem; border-radius: 999px;
        color: white; font-size: .78rem; font-weight: 700; margin: .1rem;
    }
    mark.ner {
        padding: .12rem .26rem; border-radius: .35rem; margin: 0 .05rem;
        line-height: 2.05; color: #111827; font-weight: 600;
    }
    .small-muted {color:#64748b; font-size:.86rem;}
    .stButton>button {border-radius: 14px; font-weight: 700; padding: .55rem 1rem;}
</style>
""",
    unsafe_allow_html=True,
)

# -----------------------------
# Utilitas model dan inferensi
# -----------------------------
def find_model_dir() -> str:
    candidates = [
        os.getenv("MODEL_DIR", ""),
        "./mdeberta-v3-email-promo-ner",
        "./model",
        "./output/mdeberta-v3-email-promo-ner",
    ]
    for path in candidates:
        if path and os.path.isdir(path):
            return path
    return "./mdeberta-v3-email-promo-ner"

@st.cache_resource(show_spinner="Memuat tokenizer dan model mDeBERTa-v3...")
def load_model(model_dir: str):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(model_dir)

    labels_path = os.path.join(model_dir, "labels.json")
    max_length, stride = 512, 128
    id2label = getattr(model.config, "id2label", {})

    if os.path.exists(labels_path):
        with open(labels_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        max_length = int(meta.get("max_length", max_length))
        stride = int(meta.get("stride", stride))
        raw_id2label = meta.get("id2label", {})
        if raw_id2label:
            id2label = {int(k): v for k, v in raw_id2label.items()}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return tokenizer, model, id2label, max_length, stride, device


def clean_text(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+", " URL ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def merge_bio_entities(
    offsets: List[Tuple[int, int]],
    predicted_label_ids: List[int],
    scores: List[float],
    id2label: Dict[int, str],
) -> List[Dict[str, Any]]:
    entities: List[Dict[str, Any]] = []
    current = None

    for (start, end), label_id, score in zip(offsets, predicted_label_ids, scores):
        if start == end:
            continue
        tag = id2label.get(int(label_id), "O")
        if tag == "O":
            if current is not None:
                entities.append(current)
                current = None
            continue
        if "-" not in tag:
            continue
        prefix, ent_type = tag.split("-", 1)
        if prefix == "B" or current is None or current["label"] != ent_type:
            if current is not None:
                entities.append(current)
            current = {"start": int(start), "end": int(end), "label": ent_type, "scores": [float(score)]}
        else:
            current["end"] = int(end)
            current["scores"].append(float(score))

    if current is not None:
        entities.append(current)
    return entities


def deduplicate_entities(entities: List[Dict[str, Any]], text: str) -> List[Dict[str, Any]]:
    best: Dict[Tuple[int, int, str], Dict[str, Any]] = {}
    for ent in entities:
        ent = ent.copy()
        key = (ent["start"], ent["end"], ent["label"])
        ent["text"] = text[ent["start"] : ent["end"]]
        ent["score"] = float(np.mean(ent.pop("scores", [0.0])))
        if key not in best or ent["score"] > best[key]["score"]:
            best[key] = ent
    return sorted(best.values(), key=lambda x: (x["start"], x["end"], x["label"]))


@torch.no_grad()
def predict_long_email(
    text: str,
    tokenizer,
    model,
    id2label: Dict[int, str],
    max_length: int = 512,
    stride: int = 128,
    threshold: float = 0.50,
) -> List[Dict[str, Any]]:
    enc = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        stride=stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding=True,
        return_tensors="pt",
    )
    offsets = enc.pop("offset_mapping").cpu().numpy().tolist()
    device = next(model.parameters()).device
    enc = {k: v.to(device) for k, v in enc.items()}

    outputs = model(**enc)
    probs = torch.softmax(outputs.logits, dim=-1).detach().cpu().numpy()
    pred_ids = probs.argmax(axis=-1)
    pred_scores = probs.max(axis=-1)

    all_entities: List[Dict[str, Any]] = []
    for i in range(pred_ids.shape[0]):
        all_entities.extend(merge_bio_entities(offsets[i], pred_ids[i], pred_scores[i], id2label))

    entities = deduplicate_entities(all_entities, text)
    return [e for e in entities if e["score"] >= threshold]


def html_highlight(text: str, entities: List[Dict[str, Any]]) -> str:
    chunks = []
    cursor = 0
    for ent in sorted(entities, key=lambda x: (x["start"], x["end"])):
        if ent["start"] < cursor:
            continue
        chunks.append(text[cursor : ent["start"]])
        color = ENTITY_COLORS.get(ent["label"], "#CBD5E1")
        label = ent["label"]
        score = ent["score"]
        span = text[ent["start"] : ent["end"]]
        chunks.append(
            f'<mark class="ner" style="background:{color}33; border-bottom:3px solid {color};" title="{label} | {score:.3f}">{span} <span style="color:{color}; font-size:.72rem;">{label}</span></mark>'
        )
        cursor = ent["end"]
    chunks.append(text[cursor:])
    return "".join(chunks).replace("\n", "<br>")


def to_dataframe(entities: List[Dict[str, Any]]) -> pd.DataFrame:
    if not entities:
        return pd.DataFrame(columns=["No", "Start", "End", "Label", "Teks", "Score"])
    df = pd.DataFrame(entities)
    df = df.rename(columns={"start": "Start", "end": "End", "label": "Label", "text": "Teks", "score": "Score"})
    df.insert(0, "No", range(1, len(df) + 1))
    return df[["No", "Start", "End", "Label", "Teks", "Score"]]


def parse_gold_json(raw: str) -> List[Dict[str, Any]]:
    if not raw.strip():
        return []
    data = json.loads(raw)
    normalized = []
    for item in data:
        normalized.append({"start": int(item["start"]), "end": int(item["end"]), "label": str(item["label"])})
    return normalized


def exact_span_evaluation(pred: List[Dict[str, Any]], gold: List[Dict[str, Any]]) -> Dict[str, float]:
    pred_set = {(p["start"], p["end"], p["label"]) for p in pred}
    gold_set = {(g["start"], g["end"], g["label"]) for g in gold}
    tp = len(pred_set & gold_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"TP": tp, "FP": fp, "FN": fn, "Precision": precision, "Recall": recall, "F1": f1}

# -----------------------------
# Header dan sidebar
# -----------------------------
st.markdown(
    """
<div class="hero-card">
  <h1>📩 Dashboard Pengujian NER Email Promosi Panjang</h1>
  <p>Uji model, sorot entitas, lihat tabel ekstraksi, grafik distribusi, confidence, dan evaluasi exact-span bila tersedia anotasi pembanding.</p>
</div>
""",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("⚙️ Pengaturan")
    model_dir = st.text_input("Folder model", value=find_model_dir(), help="Arahkan ke folder hasil save_model dari notebook training.")
    threshold = st.slider("Threshold confidence", 0.0, 1.0, 0.50, 0.01)
    use_cleaning = st.toggle("Bersihkan HTML/URL/spasi", value=False)
    st.divider()
    st.caption("Label yang didukung penelitian:")
    for label, color in ENTITY_COLORS.items():
        st.markdown(f'<span class="entity-chip" style="background:{color};">{label}</span>', unsafe_allow_html=True)

try:
    tokenizer, model, id2label, max_length, stride, device = load_model(model_dir)
    st.sidebar.success(f"Model siap: {device} | max_length={max_length}, stride={stride}")
except Exception as e:
    st.error("Model belum berhasil dimuat. Pastikan folder model hasil training sudah berada di lokasi yang benar.")
    st.exception(e)
    st.stop()

# -----------------------------
# Input area + tombol paste
# -----------------------------
if "email_text" not in st.session_state:
    st.session_state.email_text = DEFAULT_SAMPLE

col_in, col_info = st.columns([1.5, 1])
with col_in:
    st.subheader("📝 Input Email Panjang")
    b1, b2, b3 = st.columns([1, 1, 1])
    with b1:
        if st.button("📋 Paste", use_container_width=True, help="Memerlukan izin clipboard browser."):
            if streamlit_js_eval is None:
                st.warning("Install dulu paket `streamlit-js-eval` agar tombol paste bisa membaca clipboard browser.")
            else:
                pasted = streamlit_js_eval(js_expressions="await navigator.clipboard.readText()", key=f"paste_{time.time()}")
                if pasted:
                    st.session_state.email_text = pasted
                    st.rerun()
    with b2:
        if st.button("🧪 Contoh", use_container_width=True):
            st.session_state.email_text = DEFAULT_SAMPLE
            st.rerun()
    with b3:
        if st.button("🧹 Bersihkan", use_container_width=True):
            st.session_state.email_text = ""
            st.rerun()

    email_text = st.text_area(
        "Tempel isi email di sini",
        key="email_text",
        height=310,
        placeholder="Paste email promosi panjang Anda di sini...",
    )
    run = st.button("🚀 Jalankan Pengujian NER", type="primary", use_container_width=True)

with col_info:
    st.subheader("📌 Statistik Teks")
    raw_text = st.session_state.email_text or ""
    stat_text = clean_text(raw_text) if use_cleaning else raw_text
    words = len(stat_text.split())
    chars = len(stat_text)
    windows_est = max(1, int(np.ceil(max(words, 1) / 350)))
    m1, m2, m3 = st.columns(3)
    m1.metric("Karakter", f"{chars:,}".replace(",", "."))
    m2.metric("Kata", f"{words:,}".replace(",", "."))
    m3.metric("Estimasi Window", windows_est)
    st.markdown(
        """
<div class="result-frame">
<b>Tips uji email panjang</b><br>
<span class="small-muted">Gunakan email asli yang panjang dan berisi promo, diskon, periode berlaku, brand, CTA, lokasi, atau harga. Untuk evaluasi metrik precision/recall/F1 pada teks baru, masukkan gold annotation pada tab evaluasi.</span>
</div>
""",
        unsafe_allow_html=True,
    )

if run and not raw_text.strip():
    st.warning("Masukkan teks email terlebih dahulu.")
    st.stop()

# Jalankan prediksi otomatis setelah tombol diklik, atau tampilkan dari contoh awal
if run:
    input_text = clean_text(raw_text) if use_cleaning else raw_text
    with st.spinner("Model sedang mengekstraksi entitas..."):
        entities = predict_long_email(input_text, tokenizer, model, id2label, max_length, stride, threshold)
    st.session_state["last_text"] = input_text
    st.session_state["last_entities"] = entities

if "last_entities" not in st.session_state:
    st.info("Tekan tombol **Jalankan Pengujian NER** untuk melihat hasil ekstraksi dan evaluasi.")
    st.stop()

text = st.session_state["last_text"]
entities = st.session_state["last_entities"]
df = to_dataframe(entities)

# -----------------------------
# Hasil dan visualisasi
# -----------------------------
st.divider()
st.subheader("🧾 Frame Hasil Pengujian")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Entitas", len(entities))
c2.metric("Jenis Entitas", df["Label"].nunique() if not df.empty else 0)
c3.metric("Rata-rata Confidence", f"{df['Score'].mean():.3f}" if not df.empty else "0.000")
c4.metric("Confidence Terendah", f"{df['Score'].min():.3f}" if not df.empty else "0.000")

tabs = st.tabs(["🔍 Highlight", "📊 Visualisasi", "📋 Tabel Entitas", "✅ Evaluasi", "⬇️ Ekspor"])

with tabs[0]:
    st.markdown('<div class="result-frame">' + html_highlight(text, entities) + '</div>', unsafe_allow_html=True)

with tabs[1]:
    if df.empty:
        st.info("Tidak ada entitas melewati threshold. Turunkan threshold atau cek folder model.")
    else:
        left, right = st.columns(2)
        count_df = df.groupby("Label", as_index=False).size().rename(columns={"size": "Jumlah"}).sort_values("Jumlah", ascending=False)
        fig_bar = px.bar(count_df, x="Jumlah", y="Label", orientation="h", title="Distribusi Entitas Hasil Prediksi", text="Jumlah")
        fig_bar.update_layout(yaxis={"categoryorder": "total ascending"}, height=430, margin=dict(l=10, r=10, t=50, b=10))
        left.plotly_chart(fig_bar, use_container_width=True)

        fig_hist = px.histogram(df, x="Score", nbins=15, title="Distribusi Confidence Score", range_x=[0, 1])
        fig_hist.update_layout(height=430, margin=dict(l=10, r=10, t=50, b=10))
        right.plotly_chart(fig_hist, use_container_width=True)

        timeline = df.copy()
        timeline["Durasi"] = timeline["End"] - timeline["Start"]
        fig_timeline = px.scatter(
            timeline,
            x="Start",
            y="Label",
            size="Durasi",
            color="Label",
            hover_data=["Teks", "Score", "Start", "End"],
            title="Sebaran Posisi Entitas Sepanjang Email",
        )
        fig_timeline.update_layout(height=430, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig_timeline, use_container_width=True)

with tabs[2]:
    st.dataframe(
        df.style.format({"Score": "{:.4f}"}) if not df.empty else df,
        use_container_width=True,
        hide_index=True,
    )
    if not df.empty:
        low_conf = df[df["Score"] < max(threshold, 0.70)]
        if not low_conf.empty:
            st.warning(f"Ada {len(low_conf)} entitas dengan confidence relatif rendah. Periksa manual terutama label: {', '.join(sorted(low_conf['Label'].unique()))}.")

with tabs[3]:
    st.markdown("""
**Evaluasi untuk satu email uji** dapat dilakukan dengan dua cara:
1. Tanpa anotasi pembanding: dashboard menampilkan evaluasi inferensi berupa jumlah entitas, sebaran label, posisi entitas, dan confidence score.
2. Dengan anotasi pembanding: isi gold annotation JSON di bawah untuk menghitung exact-span precision, recall, dan F1.
""")
    gold_raw = st.text_area(
        "Gold annotation JSON opsional",
        height=160,
        placeholder='Contoh: [{"start":0,"end":8,"label":"BRAND"},{"start":28,"end":31,"label":"DISCOUNT"}]',
    )
    if st.button("Hitung Evaluasi Exact-Span"):
        try:
            gold = parse_gold_json(gold_raw)
            metrics = exact_span_evaluation(entities, gold)
            e1, e2, e3, e4, e5, e6 = st.columns(6)
            e1.metric("TP", metrics["TP"])
            e2.metric("FP", metrics["FP"])
            e3.metric("FN", metrics["FN"])
            e4.metric("Precision", f"{metrics['Precision']:.3f}")
            e5.metric("Recall", f"{metrics['Recall']:.3f}")
            e6.metric("F1", f"{metrics['F1']:.3f}")
        except Exception as exc:
            st.error(f"Format gold annotation belum valid: {exc}")

    if not df.empty:
        st.markdown("#### Interpretasi Otomatis")
        dominant = df["Label"].value_counts().head(3)
        st.write(f"Entitas dominan pada email ini: {', '.join([f'{idx} ({val})' for idx, val in dominant.items()])}.")
        if df["Score"].mean() >= 0.90:
            st.success("Rata-rata confidence tinggi; hasil ekstraksi relatif kuat untuk ditinjau sebagai informasi utama.")
        elif df["Score"].mean() >= 0.70:
            st.info("Rata-rata confidence sedang; hasil dapat digunakan, tetapi beberapa entitas perlu validasi manual.")
        else:
            st.warning("Rata-rata confidence rendah; pertimbangkan threshold lebih rendah/tinggi sesuai kebutuhan atau tambah data training serupa.")

with tabs[4]:
    csv = df.to_csv(index=False).encode("utf-8")
    json_bytes = json.dumps(entities, ensure_ascii=False, indent=2).encode("utf-8")
    col_a, col_b = st.columns(2)
    col_a.download_button("Download CSV", data=csv, file_name="hasil_ner_email.csv", mime="text/csv", use_container_width=True)
    col_b.download_button("Download JSON", data=json_bytes, file_name="hasil_ner_email.json", mime="application/json", use_container_width=True)
