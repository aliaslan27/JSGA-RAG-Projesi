"""
JSGA Mevzuat Asistanı - Streamlit Arayüzü
MBU-2 Projesi
"""

import sys, logging, time, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from pyvis.network import Network
import tempfile

from config import GEMINI_API_KEY, RDF_NAMESPACE, WIKIDATA_CACHE_PATH
from demo_data import get_demo_data
from etl_pipeline import run_etl_pipeline
from knowledge_graph import (
    run_knowledge_graph_pipeline, get_kg_statistics, query_knowledge_graph
)
from vector_store import run_vector_pipeline, search_similar, chunk_dataframe
from query_engine import query_engine
from reasoning import (
    sparql_get_all_requirements, sparql_get_exams_by_recruitment,
    sparql_get_institutions, run_logical_reasoning
)

# ═══════════════════════════════════════════════════════════════════
# SAYFA AYARLARI
# ═══════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="JSGA Mevzuat Asistanı",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS — Premium Design ──
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
* { font-family: 'Inter', sans-serif; }

/* ── Animated Header ── */
.main-header {
    background: linear-gradient(135deg, #0a0a1a 0%, #1a1a2e 30%, #16213e 60%, #0f3460 100%);
    padding: 2.5rem; border-radius: 20px; margin-bottom: 2rem; text-align: center;
    border: 1px solid rgba(233,69,96,0.3); position: relative; overflow: hidden;
    animation: headerGlow 3s ease-in-out infinite;
}
.main-header::before {
    content: ''; position: absolute; top: -50%; left: -50%; width: 200%; height: 200%;
    background: radial-gradient(circle, rgba(233,69,96,0.05) 0%, transparent 70%);
    animation: headerRotate 10s linear infinite;
}
@keyframes headerGlow {
    0%,100% { box-shadow: 0 0 20px rgba(233,69,96,0.1); }
    50% { box-shadow: 0 0 40px rgba(233,69,96,0.2), 0 0 80px rgba(0,210,255,0.05); }
}
@keyframes headerRotate { from{transform:rotate(0deg)} to{transform:rotate(360deg)} }
.main-header h1 { color:#e94560; font-size:2.2rem; font-weight:800; margin-bottom:0.5rem; position:relative; z-index:1; }
.main-header p { color:#a8a8b3; font-size:1.05rem; position:relative; z-index:1; }
.main-header .badge { display:inline-block; background:rgba(233,69,96,0.15); color:#e94560; padding:0.3rem 0.8rem; border-radius:20px; font-size:0.75rem; margin-top:0.5rem; border:1px solid rgba(233,69,96,0.2); position:relative; z-index:1; }

@keyframes fadeInUp { from{opacity:0;transform:translateY(20px)} to{opacity:1;transform:translateY(0)} }

/* ── Metric Cards ── */
.metric-card {
    background: linear-gradient(135deg, rgba(26,26,46,0.9), rgba(22,33,62,0.9));
    padding:1.5rem; border-radius:16px; border-left:4px solid #e94560;
    margin-bottom:1rem; transition:all 0.3s ease; animation:fadeInUp 0.6s ease-out;
}
.metric-card:hover { transform:translateY(-3px); box-shadow:0 8px 30px rgba(233,69,96,0.15); }
.metric-card h3 { color:#e94560; margin:0 0 0.5rem 0; font-size:0.85rem; text-transform:uppercase; letter-spacing:0.5px; }
.metric-card .value { color:#fff; font-size:2rem; font-weight:800; }
.metric-card .subtitle { color:#a8a8b3; font-size:0.8rem; margin-top:0.3rem; }

/* ── Pipeline Steps ── */
.pipeline-flow { display:flex; justify-content:space-between; align-items:center; gap:0.3rem; padding:1rem 0; flex-wrap:wrap; }
.pipeline-step {
    flex:1; min-width:120px; background:rgba(233,69,96,0.06); border:1px solid rgba(233,69,96,0.15);
    border-radius:16px; padding:1.2rem 0.8rem; text-align:center;
    transition:all 0.3s ease; animation:fadeInUp 0.6s ease-out;
}
.pipeline-step:hover { transform:translateY(-4px); background:rgba(233,69,96,0.12); border-color:rgba(233,69,96,0.4); box-shadow:0 8px 25px rgba(233,69,96,0.15); }
.pipeline-step .step-icon { font-size:1.6rem; margin-bottom:0.4rem; }
.pipeline-step .step-title { color:#e94560; font-weight:700; font-size:0.75rem; margin-bottom:0.2rem; }
.pipeline-step .step-desc { color:#a8a8b3; font-size:0.65rem; line-height:1.3; }
.pipeline-step.active { border-color:#00d2ff; background:rgba(0,210,255,0.08); animation:stepPulse 2s ease-in-out infinite; }
.pipeline-step.done { border-color:#00ff88; background:rgba(0,255,136,0.06); }
.pipeline-arrow { color:rgba(233,69,96,0.4); font-size:1rem; flex-shrink:0; animation:arrowPulse 1.5s ease-in-out infinite; }
@keyframes stepPulse { 0%,100%{box-shadow:0 0 5px rgba(0,210,255,0.2)} 50%{box-shadow:0 0 20px rgba(0,210,255,0.4)} }
@keyframes arrowPulse { 0%,100%{opacity:0.4} 50%{opacity:1} }

/* ── Quality Gauges ── */
.quality-gauge {
    background:linear-gradient(135deg, rgba(26,26,46,0.95), rgba(15,52,96,0.6));
    border-radius:16px; padding:1.5rem; margin-bottom:1rem;
    border:1px solid rgba(255,255,255,0.05); transition:all 0.3s ease; animation:fadeInUp 0.6s ease-out;
}
.quality-gauge:hover { transform:translateY(-2px); box-shadow:0 8px 25px rgba(0,0,0,0.3); }
.quality-gauge .gauge-header { display:flex; justify-content:space-between; align-items:center; margin-bottom:0.8rem; }
.quality-gauge .gauge-label { color:#fff; font-weight:600; font-size:0.9rem; }
.quality-gauge .gauge-value { font-weight:800; font-size:1.2rem; }
.quality-gauge .gauge-bar { height:8px; background:rgba(255,255,255,0.08); border-radius:10px; overflow:hidden; }
.quality-gauge .gauge-fill { height:100%; border-radius:10px; transition:width 1s ease-out; }
.gauge-green { background:linear-gradient(90deg,#00ff88,#00d2ff); }
.gauge-yellow { background:linear-gradient(90deg,#ffd700,#ff8c00); }
.gauge-red { background:linear-gradient(90deg,#ff4444,#e94560); }

/* ── Chat Interface ── */
.chat-container { max-height:500px; overflow-y:auto; padding:1rem; margin-bottom:1rem; border-radius:16px; background:rgba(10,10,26,0.5); border:1px solid rgba(255,255,255,0.05); }
.chat-user { display:flex; justify-content:flex-end; margin-bottom:1rem; animation:fadeInUp 0.4s ease-out; }
.chat-bubble-user { background:linear-gradient(135deg,#e94560,#c73650); color:white; padding:1rem 1.2rem; border-radius:18px 18px 4px 18px; max-width:75%; font-size:0.9rem; line-height:1.6; }
.chat-assistant { display:flex; justify-content:flex-start; margin-bottom:1rem; animation:fadeInUp 0.4s ease-out; }
.chat-bubble-assistant { background:linear-gradient(135deg,#0f3460,#16213e); color:#e8e8e8; padding:1.2rem 1.5rem; border-radius:18px 18px 18px 4px; max-width:85%; font-size:0.9rem; line-height:1.7; border:1px solid rgba(0,210,255,0.15); }

/* ── Response Meta ── */
.response-meta { display:flex; gap:1rem; margin-top:0.8rem; flex-wrap:wrap; }
.meta-badge { display:inline-flex; align-items:center; gap:0.3rem; background:rgba(255,255,255,0.05); padding:0.3rem 0.8rem; border-radius:20px; font-size:0.75rem; color:#a8a8b3; border:1px solid rgba(255,255,255,0.08); }
.meta-badge.confidence { border-color:rgba(0,255,136,0.3); color:#00ff88; }
.meta-badge.time { border-color:rgba(0,210,255,0.3); color:#00d2ff; }
.meta-badge.sources { border-color:rgba(233,69,96,0.3); color:#e94560; }

/* ── Source Cards ── */
.source-card { background:rgba(233,69,96,0.08); border:1px solid rgba(233,69,96,0.2); border-radius:12px; padding:0.8rem 1rem; margin:0.3rem 0; transition:all 0.2s ease; }
.source-card:hover { background:rgba(233,69,96,0.15); transform:translateX(4px); }
.source-card .src-title { color:#e94560; font-weight:600; font-size:0.85rem; }
.source-card .src-type { color:#a8a8b3; font-size:0.7rem; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] { gap:8px; }
.stTabs [data-baseweb="tab"] { background:rgba(255,255,255,0.05); border-radius:8px; padding:0.5rem 1rem; }

/* ── KG Legend ── */
.kg-legend { display:flex; flex-wrap:wrap; gap:0.5rem; margin:1rem 0; }
.kg-legend-item { display:inline-flex; align-items:center; gap:0.3rem; padding:0.3rem 0.7rem; border-radius:20px; font-size:0.75rem; background:rgba(255,255,255,0.05); }
.kg-legend-dot { width:10px; height:10px; border-radius:50%; display:inline-block; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════
# SESSION STATE BAŞLATMA
# ═══════════════════════════════════════════════════════════════════
# HELPER FONKSİYONLARI
# ═══════════════════════════════════════════════════════════════════

def calc_confidence(result):
    """Yanıt güven skorunu hesapla."""
    ctx = result.get("context", "")
    src = result.get("sources", [])
    score = 0.5
    if "Knowledge Graph" in ctx: score += 0.2
    if src: score += min(len(src) * 0.05, 0.2)
    if len(ctx) > 500: score += 0.1
    return min(score, 0.98)

def render_quality_gauge(label, value, icon="📊"):
    """Animasyonlu kalite göstergesi HTML."""
    pct = value * 100
    color_class = "gauge-green" if value >= 0.9 else "gauge-yellow" if value >= 0.7 else "gauge-red"
    val_color = "#00ff88" if value >= 0.9 else "#ffd700" if value >= 0.7 else "#e94560"
    return f"""
    <div class="quality-gauge">
        <div class="gauge-header">
            <span class="gauge-label">{icon} {label}</span>
            <span class="gauge-value" style="color:{val_color}">{pct:.1f}%</span>
        </div>
        <div class="gauge-bar"><div class="gauge-fill {color_class}" style="width:{pct}%"></div></div>
    </div>"""


# ═══════════════════════════════════════════════════════════════════
# SESSION STATE BAŞLATMA
# ═══════════════════════════════════════════════════════════════════

def init_session():
    """Session state başlatma."""
    if "pipeline_ready" not in st.session_state:
        st.session_state.pipeline_ready = False
        st.session_state.df = None
        st.session_state.quality_scores = {}
        st.session_state.kg = None
        st.session_state.kg_stats = {}
        st.session_state.vec_stats = {}
        st.session_state.chat_history = []
        st.session_state.chat_messages = []
        st.session_state.reasoning_stats = {}
    if "selected_question" not in st.session_state:
        st.session_state.selected_question = ""

init_session()


# ═══════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 🛡️ JSGA Asistanı")
    st.markdown("---")

    # API Key
    api_key = st.text_input(
        "🔑 Gemini API Key",
        type="password",
        value=GEMINI_API_KEY,
        help="Google AI Studio'dan alınabilir"
    )
    if api_key:
        import os
        os.environ["GEMINI_API_KEY"] = api_key

    st.markdown("---")

    # Pipeline Çalıştır
    if st.button("🚀 Pipeline Çalıştır", use_container_width=True, type="primary"):
        progress_bar = st.progress(0, text="Pipeline Başlatılıyor...")
        
        with st.spinner("Pipeline çalışıyor..."):
            # 1) Demo veri
            progress_bar.progress(10, text="1/4: Veri Toplanıyor (Extract)...")
            web_data, pdf_data = get_demo_data()

            # 2) ETL
            progress_bar.progress(30, text="2/4: Veri Temizleniyor & Kalite Ölçümü (Transform)...")
            with st.status("📊 ETL Pipeline...", expanded=True) as status:
                st.write("Veri temizleniyor...")
                df, quality = run_etl_pipeline(web_data, pdf_data)
                st.session_state.df = df
                st.session_state.quality_scores = quality
                status.update(label=f"✅ ETL: {len(df)} kayıt", state="complete")

            # 3) Knowledge Graph
            progress_bar.progress(60, text="3/4: Bilgi Grafiği Oluşturuluyor (Knowledge Graph)...")
            with st.status("🕸 Knowledge Graph...", expanded=True) as status:
                st.write("Varlıklar çıkarılıyor...")
                kg, kg_stats = run_knowledge_graph_pipeline(df)
                st.session_state.kg = kg
                st.session_state.kg_stats = kg_stats
                status.update(
                    label=f"✅ KG: {kg_stats.get('total_triples', 0)} triple",
                    state="complete"
                )

            # 4) Vector DB
            progress_bar.progress(85, text="4/4: Vektör Veritabanına Yazılıyor (Load)...")
            with st.status("🔢 Vector DB...", expanded=True) as status:
                st.write("Embedding oluşturuluyor...")
                vec_stats = run_vector_pipeline(df)
                st.session_state.vec_stats = vec_stats
                status.update(
                    label=f"✅ Vector: {vec_stats.get('stored_chunks', 0)} chunk",
                    state="complete"
                )

            progress_bar.progress(100, text="✅ Pipeline Tamamlandı!")
            import time; time.sleep(0.5)
            progress_bar.empty()
            
            st.session_state.pipeline_ready = True
            st.success("✅ Pipeline başarıyla tamamlandı!")
            st.rerun()

    if st.session_state.pipeline_ready:
        if st.button("🧹 Sohbeti Temizle", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.chat_messages = []
            st.rerun()
            
        st.markdown("### ✅ Pipeline Aktif")
        st.markdown(f"📄 **Doküman:** `{len(st.session_state.df)}`")
        q = st.session_state.quality_scores
        st.markdown(f"⭐ **Kalite:** `{q.get('overall', 0):.0%}`")
        st.markdown(f"🔺 **Triple:** `{st.session_state.kg_stats.get('total_triples', 0)}`")
        st.markdown(f"📦 **Chunk:** `{st.session_state.vec_stats.get('stored_chunks', 0)}`")
        st.markdown(f"🔗 **Wikidata:** `{st.session_state.kg_stats.get('wikidata_links', 0)}`")
        st.markdown(f"💡 **Çıkarım:** `{st.session_state.kg_stats.get('inferences', 0)}`")
        st.progress(1.0, text="6/6 katman tamamlandı")

    st.markdown("---")
    st.caption("İSTE MBU-2 Projesi • Dr. Halil İbrahim Okur\nVeriden Bilgiye, Bilgiden Zekaya")


# ═══════════════════════════════════════════════════════════════════
# ANA İÇERİK — TABS
# ═══════════════════════════════════════════════════════════════════

# Header
st.markdown("""
<div class="main-header">
    <h1>🛡️ Jandarma & Sahil Güvenlik Mevzuat Asistanı</h1>
    <p>Hibrit RAG & Knowledge Graph | Veriden Bilgiye, Bilgiden Zekaya</p>
    <span class="badge">v2.0 — 6 Katmanlı Pipeline • SPARQL • Wikidata • Gemini</span>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🏠 Ana Sayfa", "📊 Veri Kalitesi", "🕸 Knowledge Graph",
    "🔍 Soru-Cevap", "📈 İstatistikler", "💡 Reasoning & Wikidata"
])

# ── TAB 1: ANA SAYFA — Animated Pipeline Flow ──
with tab1:
    st.markdown("### 🔄 Pipeline Mimarisi — Verinin Yolculuğu")
    _steps = [
        ("📥","EXTRACT","Web Scraping, PDF, OCR"),
        ("🔄","TRANSFORM","ETL, 6 Kalite Boyutu"),
        ("🕸","KNOWLEDGE GRAPH","spaCy NER, RDFLib"),
        ("🔢","VECTOR DB","Chunking, Embedding"),
        ("🔗","ENTITY LINKING","Wikidata, owl:sameAs"),
        ("🧠","REASONING & RAG","SPARQL, Gemini API"),
    ]
    _html = '<div class="pipeline-flow">'
    for _i, (_ic, _t, _d) in enumerate(_steps):
        _cls = "done" if st.session_state.pipeline_ready else ""
        _html += f'<div class="pipeline-step {_cls}"><div class="step-icon">{_ic}</div><div class="step-title">{_t}</div><div class="step-desc">{_d}</div></div>'
        if _i < len(_steps) - 1:
            _html += '<span class="pipeline-arrow">→</span>'
    _html += '</div>'
    st.markdown(_html, unsafe_allow_html=True)

    if not st.session_state.pipeline_ready:
        st.info("👈 Sidebar'dan **Pipeline Çalıştır** butonuna basarak başlayın.")

    if st.session_state.pipeline_ready:
        st.markdown("### 📊 Pipeline Özeti")
        _c = st.columns(6)
        _m = [
            (_c[0],"📄 DOKÜMAN",len(st.session_state.df),"kayıt işlendi"),
            (_c[1],"⭐ KALİTE",f"{st.session_state.quality_scores.get('overall',0):.0%}","genel skor"),
            (_c[2],"🔺 TRIPLE",st.session_state.kg_stats.get("total_triples",0),"RDF statement"),
            (_c[3],"📦 CHUNK",st.session_state.vec_stats.get("stored_chunks",0),"vektör deposunda"),
            (_c[4],"🔗 WIKIDATA",st.session_state.kg_stats.get("wikidata_links",0),"entity linked"),
            (_c[5],"💡 ÇIKARIM",st.session_state.kg_stats.get("inferences",0),"mantıksal çıkarım"),
        ]
        for _col, _title, _val, _sub in _m:
            with _col:
                st.markdown(f'<div class="metric-card"><h3>{_title}</h3><div class="value">{_val}</div><div class="subtitle">{_sub}</div></div>', unsafe_allow_html=True)


# ── TAB 2: VERİ KALİTESİ ──
with tab2:
    st.markdown("### 📊 Veri Kalitesi — 6 Boyut Analizi")

    if not st.session_state.pipeline_ready:
        st.warning("Önce pipeline'ı çalıştırın.")
    else:
        q = st.session_state.quality_scores

        # Radar Chart
        categories = ["Accuracy", "Completeness", "Consistency",
                       "Uniqueness", "Timeliness", "Validity"]
        values = [q.get(c.lower(), 0) for c in categories]
        values_pct = [v * 100 for v in values]

        col_r, col_g = st.columns([1, 1])
        with col_r:
            fig = go.Figure()
            fig.add_trace(go.Scatterpolar(
                r=values_pct + [values_pct[0]],
                theta=categories + [categories[0]],
                fill='toself',
                fillcolor='rgba(233, 69, 96, 0.2)',
                line=dict(color='#e94560', width=2),
                name='Kalite Skoru'
            ))
            fig.update_layout(
                polar=dict(
                    bgcolor='rgba(0,0,0,0)',
                    radialaxis=dict(visible=True, range=[0, 100],
                                    gridcolor='rgba(255,255,255,0.1)'),
                    angularaxis=dict(gridcolor='rgba(255,255,255,0.1)')
                ),
                showlegend=False, height=400,
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white'),
                title=dict(text=f"Genel Kalite: {q.get('overall', 0):.1%}",
                           font=dict(color='#e94560', size=16)),
                margin=dict(t=60, b=40, l=60, r=60)
            )
            st.plotly_chart(fig, use_container_width=True)

        # Animated Gauge Bars
        with col_g:
            st.markdown("#### 📏 Boyut Detayları")
            icons = {"Accuracy": "🎯", "Completeness": "📋", "Consistency": "🔄",
                     "Uniqueness": "🔑", "Timeliness": "⏰", "Validity": "✅"}
            labels_tr = {"Accuracy": "Doğruluk", "Completeness": "Tamlık",
                         "Consistency": "Tutarlılık", "Uniqueness": "Tekil Olma",
                         "Timeliness": "Güncellik", "Validity": "Geçerlilik"}
            for cat, val in zip(categories, values):
                gauge_html = render_quality_gauge(
                    f"{labels_tr[cat]} ({cat})", val, icons.get(cat, "📊"))
                st.markdown(gauge_html, unsafe_allow_html=True)

        # Data Comparison & Download
        st.markdown("---")
        st.markdown("### 💾 Veri Dışa Aktarımı & Önizleme")
        
        c1, c2 = st.columns(2)
        with c1:
            csv_data = st.session_state.df.to_csv(index=False).encode('utf-8-sig')
            st.download_button(
                label="📥 Temizlenmiş Veriyi İndir (CSV)",
                data=csv_data,
                file_name="jsga_temiz_veri.csv",
                mime="text/csv",
                type="primary",
                use_container_width=True
            )
        with c2:
            import json
            report_json = json.dumps(st.session_state.quality_scores, indent=4)
            st.download_button(
                label="📊 Kalite Raporunu İndir (JSON)",
                data=report_json,
                file_name="jsga_kalite_raporu.json",
                mime="application/json",
                use_container_width=True
            )

        # Ham veri tablosu
        with st.expander("📋 Veri Tablosu Önizlemesi (Before/After)"):
            st.markdown("Veri temizleme adımları sonucunda (gereksiz boşlukların silinmesi, bozuk karakterlerin ayıklanması, tekrarların silinmesi) elde edilen **temizlenmiş ve standardize edilmiş** veri setidir.")
            st.dataframe(st.session_state.df[["baslik", "metin", "kaynak", "kaynak_tip"]], use_container_width=True)


# ── TAB 3: KNOWLEDGE GRAPH ──
with tab3:
    st.markdown("### 🕸 Knowledge Graph Görselleştirmesi")

    if not st.session_state.pipeline_ready:
        st.warning("Önce pipeline'ı çalıştırın.")
    else:
        kg = st.session_state.kg
        stats = st.session_state.kg_stats

        # İstatistik kartları
        kc = st.columns(4)
        for col, lbl, key in [(kc[0],"🔺 Toplam Triple","total_triples"),
                               (kc[1],"👤 Unique Subject","unique_subjects"),
                               (kc[2],"🔗 Unique Predicate","unique_predicates"),
                               (kc[3],"📎 Unique Object","unique_objects")]:
            with col:
                st.markdown(f'<div class="metric-card"><h3>{lbl}</h3><div class="value">{stats.get(key,0)}</div></div>', unsafe_allow_html=True)

        # Color Legend
        color_map = {
            "Dokuman": "#e94560", "ALIM_TURU": "#00d2ff", "GEREKSINIM": "#ffd700",
            "KURUM": "#00ff88", "SINAV": "#ff6b6b", "BRANS": "#c084fc", "TARIH": "#fb923c",
        }
        legend_html = '<div class="kg-legend">'
        legend_labels = {"Dokuman":"Doküman","ALIM_TURU":"Alım Türü","GEREKSINIM":"Gereksinim",
                         "KURUM":"Kurum","SINAV":"Sınav","BRANS":"Branş","TARIH":"Tarih"}
        for k, c in color_map.items():
            legend_html += f'<span class="kg-legend-item"><span class="kg-legend-dot" style="background:{c}"></span> {legend_labels.get(k,k)}</span>'
        legend_html += '</div>'
        st.markdown(legend_html, unsafe_allow_html=True)

        # Wikidata cache yükle (tooltip için)
        wiki_cache = {}
        try:
            if WIKIDATA_CACHE_PATH.exists():
                with open(WIKIDATA_CACHE_PATH, "r", encoding="utf-8") as f:
                    wiki_cache = json.load(f)
        except Exception:
            pass

        # PyVis interaktif graf
        try:
            net = Network(height="520px", width="100%", bgcolor="#0a0a1a",
                          font_color="white", directed=True)
            net.barnes_hut(gravity=-3000, central_gravity=0.3, spring_length=200)

            added_nodes = set()
            node_connections = {}
            triples_list = list(kg)[:200]

            # Bağlantı sayılarını hesapla
            for s, p, o in triples_list:
                s_str = str(s).split("/")[-1].replace("_", " ")[:30]
                o_str = str(o).split("/")[-1].replace("_", " ")[:30]
                node_connections[s_str] = node_connections.get(s_str, 0) + 1
                node_connections[o_str] = node_connections.get(o_str, 0) + 1

            for s, p, o in triples_list:
                s_str = str(s).split("/")[-1].replace("_", " ")[:30]
                o_str = str(o).split("/")[-1].replace("_", " ")[:30]
                p_str = str(p).split("/")[-1].replace("_", " ")

                if s_str not in added_nodes:
                    s_type = "Dokuman" if "dokuman" in str(s) else "default"
                    s_size = min(10 + node_connections.get(s_str, 1) * 3, 40)
                    net.add_node(s_str, label=s_str, color=color_map.get(s_type, "#888"),
                                 size=s_size, title=f"<b>{s_str}</b><br>Tip: {s_type}<br>Bağlantı: {node_connections.get(s_str,0)}")
                    added_nodes.add(s_str)

                if o_str not in added_nodes:
                    o_type = "default"
                    for t in color_map:
                        if t.lower() in str(o).lower():
                            o_type = t
                            break
                    o_size = min(10 + node_connections.get(o_str, 1) * 3, 35)
                    # Wikidata tooltip
                    tooltip = f"<b>{o_str}</b><br>Tip: {o_type}"
                    o_lower = o_str.lower().strip()
                    if o_lower in wiki_cache and wiki_cache[o_lower].get("qid"):
                        wk = wiki_cache[o_lower]
                        tooltip += f"<br><br>🔗 Wikidata: <b>{wk['qid']}</b><br>{wk.get('description','')}"
                    tooltip += f"<br>Bağlantı: {node_connections.get(o_str,0)}"
                    net.add_node(o_str, label=o_str, color=color_map.get(o_type, "#888"),
                                 size=o_size, title=tooltip)
                    added_nodes.add(o_str)

                net.add_edge(s_str, o_str, title=p_str, color="rgba(255,255,255,0.3)")

            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".html")
            net.save_graph(tmp.name)
            with open(tmp.name, 'r', encoding='utf-8') as f:
                html = f.read()
            st.components.v1.html(html, height=540, scrolling=True)

        except Exception as e:
            st.error(f"Graf oluşturma hatası: {e}")

        # Entity type dağılımı
        if stats.get("entity_types"):
            ent_df = pd.DataFrame(stats["entity_types"])
            ent_df["type"] = ent_df["type"].apply(
                lambda x: x.split("/")[-1] if "/" in str(x) else str(x)
            )
            fig = px.bar(ent_df, x="type", y="count",
                         color="count", color_continuous_scale="RdBu_r",
                         title="Varlık Tipi Dağılımı")
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white'),
                xaxis=dict(gridcolor='rgba(255,255,255,0.1)'),
                yaxis=dict(gridcolor='rgba(255,255,255,0.1)'),
            )
            st.plotly_chart(fig, use_container_width=True)

        # SPARQL sorgu
        with st.expander("🔍 SPARQL Sorgusu"):
            sparql_q = st.text_area(
                "SPARQL Sorgusu",
                value="SELECT ?s ?p ?o WHERE { ?s ?p ?o } LIMIT 20",
                height=100
            )
            if st.button("Sorguyu Çalıştır"):
                results = query_knowledge_graph(kg, sparql_q)
                if results:
                    st.dataframe(pd.DataFrame([
                        {k: str(v).split("/")[-1] for k, v in r.items()}
                        for r in results
                    ]))
                else:
                    st.info("Sonuç bulunamadı.")


# ── TAB 4: SORU-CEVAP — ChatGPT Tarzı ──
with tab4:
    st.markdown("### 💬 Hibrit RAG Soru-Cevap")

    if not st.session_state.pipeline_ready:
        st.warning("Önce pipeline'ı çalıştırın.")
    else:
        # Örnek sorular
        st.markdown("**Örnek Sorular:**")
        sample_qs = [
            "Subay alımı için eğitim şartları nelerdir?",
            "Astsubay başvurusu için yaş sınırı kaçtır?",
            "Fiziki yeterlilik testinde neler var?",
            "KPSS puan şartı nedir?",
            "Boy ve kilo şartları neler?",
        ]
        sq_cols = st.columns(len(sample_qs))
        for i, sq in enumerate(sample_qs):
            with sq_cols[i]:
                if st.button(sq[:25] + "...", key=f"sq_{i}", use_container_width=True):
                    st.session_state.selected_question = sq
                    st.rerun()

        # Chat geçmişi göster (baloncuklar)
        if st.session_state.chat_messages:
            chat_html = '<div class="chat-container">'
            for msg in st.session_state.chat_messages:
                if msg["role"] == "user":
                    chat_html += f'<div class="chat-user"><div class="chat-bubble-user">🧑 {msg["content"]}</div></div>'
                else:
                    chat_html += f'<div class="chat-assistant"><div class="chat-bubble-assistant">🤖 {msg["content"][:500]}{"..." if len(msg["content"])>500 else ""}'
                    if msg.get("meta"):
                        m = msg["meta"]
                        chat_html += f'<div class="response-meta">'
                        chat_html += f'<span class="meta-badge confidence">🎯 Güven: {m.get("confidence","—")}</span>'
                        chat_html += f'<span class="meta-badge time">⚡ {m.get("time","—")}</span>'
                        chat_html += f'<span class="meta-badge sources">📚 {m.get("src_count",0)} kaynak</span>'
                        chat_html += '</div>'
                    chat_html += '</div></div>'
            chat_html += '</div>'
            st.markdown(chat_html, unsafe_allow_html=True)

        # Soru girişi
        question = st.text_input(
            "Sorunuzu yazın:",
            value=st.session_state.selected_question,
            placeholder="Örn: Subay olmak için hangi şartlar gereklidir?",
            key="question_input"
        )
        st.session_state.selected_question = question

        if st.button("🔎 Cevapla", type="primary", use_container_width=True):
            if question and question.strip():
                # Kullanıcı mesajını ekle
                st.session_state.chat_messages.append({"role": "user", "content": question})

                t0 = time.time()
                with st.spinner("🧠 Hibrit RAG yanıt oluşturuluyor..."):
                    result = query_engine(question, kg=st.session_state.kg, n_results=5)
                elapsed = time.time() - t0
                confidence = calc_confidence(result)

                # Asistan mesajını ekle
                st.session_state.chat_messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "meta": {
                        "confidence": f"{confidence:.0%}",
                        "time": f"{elapsed:.1f}s",
                        "src_count": len(result.get("sources", [])),
                    }
                })
                st.session_state.chat_history.append(result)
                st.session_state.selected_question = ""
                st.rerun()
            else:
                st.warning("Lütfen bir soru girin.")

        # Son yanıtın detayları
        if st.session_state.chat_history:
            last = st.session_state.chat_history[-1]
            if last.get("sources"):
                st.markdown("**📚 Kaynaklar:**")
                for src in last["sources"]:
                    st.markdown(f'<div class="source-card"><span class="src-title">📄 {src}</span></div>', unsafe_allow_html=True)
            with st.expander("📄 Kullanılan Bağlam (Context)"):
                st.text(last.get("context", ""))


# ── TAB 5: İSTATİSTİKLER ──
with tab5:
    st.markdown("### 📈 Detaylı İstatistikler Dashboard")

    if not st.session_state.pipeline_ready:
        st.warning("Önce pipeline'ı çalıştırın.")
    else:
        df = st.session_state.df

        col1, col2 = st.columns(2)

        with col1:
            source_counts = df["kaynak_tip"].value_counts()
            fig = px.pie(
                values=source_counts.values,
                names=source_counts.index,
                title="Kaynak Tipi Dağılımı",
                color_discrete_sequence=["#e94560", "#00d2ff"],
                hole=0.4
            )
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white')
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            df["metin_uzunluk"] = df["metin"].astype(str).str.len()
            fig = px.histogram(
                df, x="metin_uzunluk", nbins=20,
                title="Metin Uzunluğu Dağılımı",
                color_discrete_sequence=["#e94560"]
            )
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white'),
                xaxis=dict(gridcolor='rgba(255,255,255,0.1)'),
                yaxis=dict(gridcolor='rgba(255,255,255,0.1)'),
            )
            st.plotly_chart(fig, use_container_width=True)

        # Pipeline parametreleri
        st.markdown("### ⚙️ Pipeline Parametreleri")
        param_data = {
            "Parametre": [
                "Chunk Size", "Chunk Overlap", "Embedding Model",
                "Similarity Metric", "Gemini Model", "spaCy Model"
            ],
            "Değer": [
                "256 token", "30 token",
                st.session_state.vec_stats.get("model", "N/A"),
                "Cosine", "gemini-2.0-flash", "xx_ent_wiki_sm"
            ]
        }
        st.table(pd.DataFrame(param_data))

        # Vector DB istatistikleri
        st.markdown("### 🔢 Vector DB Detayları")
        vec = st.session_state.vec_stats
        vc = st.columns(3)
        vec_items = [
            (vc[0], "📦 TOPLAM CHUNK", vec.get("total_chunks", 0), "parça oluşturuldu"),
            (vc[1], "📊 ORT. TOKEN", f"{vec.get('avg_tokens', 0):.0f}", "token/chunk"),
            (vc[2], "💾 KAYDEDİLEN", vec.get("stored_chunks", 0), "ChromaDB'de"),
        ]
        for col, title, val, sub in vec_items:
            with col:
                st.markdown(f'<div class="metric-card"><h3>{title}</h3><div class="value">{val}</div><div class="subtitle">{sub}</div></div>', unsafe_allow_html=True)

        # Semantic search test
        with st.expander("🔍 Semantik Arama Testi"):
            test_q = st.text_input("Test sorgusu:", "subay alımı yaş şartı")
            if st.button("Ara", key="search_test"):
                results = search_similar(test_q, n_results=5)
                for i, r in enumerate(results, 1):
                    sim = r.get("similarity", 0)
                    st.markdown(f"**#{i}** (Benzerlik: {sim:.2%})")
                    st.text(r["text"][:200])
                    st.markdown("---")


# ── TAB 6: REASONING & WIKIDATA ──
with tab6:
    st.markdown("### 💡 Reasoning & Entity Linking")
    st.markdown("""
    > **Veriden Bilgiye, Bilgiden Zekaya** — Bu sekme, ham veriden çıkarılan
    > bilginin **mantıksal çıkarım** ve **evrensel bilgi bağlama** (Wikidata)
    > ile nasıl zekaya dönüştüğünü gösterir.
    """)

    if not st.session_state.pipeline_ready:
        st.warning("Önce pipeline'ı çalıştırın.")
    else:
        kg = st.session_state.kg
        kg_stats = st.session_state.kg_stats

        # ── Üst metrikler ──
        rcols = st.columns(4)
        m_items = [
            (rcols[0], "🔗 WIKIDATA", kg_stats.get("wikidata_links", 0), "bağlantı kuruldu"),
            (rcols[1], "💡 ÇIKARIM", kg_stats.get("inferences", 0), "mantıksal çıkarım"),
            (rcols[2], "📊 TRIPLE", kg_stats.get("total_triples", 0), "toplam ilişki"),
            (rcols[3], "🧠 SUBJECT", kg_stats.get("unique_subjects", 0), "benzersiz varlık")
        ]
        for col, title, val, sub in m_items:
            with col:
                st.markdown(f'<div class="metric-card"><h3>{title}</h3><div class="value">{val}</div><div class="subtitle">{sub}</div></div>', unsafe_allow_html=True)

        st.markdown("---")

        # ── Mantıksal Çıkarım Sonuçları ──
        st.markdown("#### 🧠 Mantıksal Çıkarım Motoru")
        st.markdown("""
        RDF grafındaki ilişkiler üzerinden otomatik çıkarım yapılır.
        *Örn: "Lisans Mezunu" → otomatik olarak "Eğitim Şartını Sağlıyor"*
        """)

        reasoning_details = kg_stats.get("reasoning_details", [])
        if reasoning_details:
            inf_df = pd.DataFrame(reasoning_details)
            inf_df.columns = ["Kaynak Varlık", "Tetiklenen Kural", "Çıkarım"]
            st.dataframe(inf_df, use_container_width=True, hide_index=True)
        else:
            st.info("Henüz çıkarım verisi yok.")

        st.markdown("---")

        # ── SPARQL Sorguları ──
        st.markdown("#### 🔍 Hazır SPARQL Sorguları")
        sparql_tab1, sparql_tab2, sparql_tab3 = st.tabs([
            "📋 Tüm Gereksinimler", "📝 Sınav Aşamaları", "🏛 Kurumlar & Wikidata"
        ])

        with sparql_tab1:
            st.markdown("**SPARQL-1:** Tüm alım türlerinin gereksinimlerini getir")
            reqs = sparql_get_all_requirements(kg)
            if reqs:
                st.dataframe(pd.DataFrame(reqs), use_container_width=True, hide_index=True)
            else:
                st.info("Gereksinim verisi bulunamadı.")

        with sparql_tab2:
            st.markdown("**SPARQL-2:** Her doküman için sınav aşamalarını getir")
            exams = sparql_get_exams_by_recruitment(kg)
            if exams:
                st.dataframe(pd.DataFrame(exams), use_container_width=True, hide_index=True)
            else:
                st.info("Sınav verisi bulunamadı.")

        with sparql_tab3:
            st.markdown("**SPARQL-3:** Kurumlar ve Wikidata QID eşleşmeleri")
            insts = sparql_get_institutions(kg)
            if insts:
                st.dataframe(pd.DataFrame(insts), use_container_width=True, hide_index=True)
            else:
                st.info("Kurum verisi bulunamadı.")

        st.markdown("---")

        # ── Özel SPARQL Sorgusu ──
        with st.expander("🛠 Özel SPARQL Sorgusu Çalıştır"):
            custom_sparql = st.text_area(
                "SPARQL Sorgusu Yazın:",
                value=(
                    f"PREFIX jsga: <{RDF_NAMESPACE}>\n"
                    "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
                    "PREFIX owl: <http://www.w3.org/2002/07/owl#>\n\n"
                    "SELECT ?s ?p ?o\n"
                    "WHERE { ?s ?p ?o }\n"
                    "LIMIT 25"
                ),
                height=150
            )
            if st.button("▶ Sorguyu Çalıştır", key="custom_sparql_run"):
                try:
                    results = query_knowledge_graph(kg, custom_sparql)
                    if results:
                        display_df = pd.DataFrame([
                            {k: str(v).split("/")[-1].replace("_", " ")
                             for k, v in r.items()}
                            for r in results
                        ])
                        st.dataframe(display_df, use_container_width=True)
                    else:
                        st.info("Sonuç bulunamadı.")
                except Exception as e:
                    st.error(f"SPARQL hatası: {e}")

        # ── Wikidata Cache ──
        with st.expander("🌐 Wikidata Cache İçeriği"):
            try:
                import json
                from config import WIKIDATA_CACHE_PATH
                if WIKIDATA_CACHE_PATH.exists():
                    with open(WIKIDATA_CACHE_PATH, "r", encoding="utf-8") as f:
                        cache = json.load(f)
                    if cache:
                        cache_df = pd.DataFrame([
                            {"Varlık": k, "QID": v.get("qid", "—"),
                             "Label": v.get("label", "—"),
                             "Açıklama": v.get("description", "—")}
                            for k, v in cache.items() if v.get("qid")
                        ])
                        if not cache_df.empty:
                            st.dataframe(cache_df, use_container_width=True, hide_index=True)
                        else:
                            st.info("Cache'de eşleştirilmiş varlık yok.")
                    else:
                        st.info("Cache boş.")
                else:
                    st.info("Wikidata cache dosyası henüz oluşturulmadı.")
            except Exception as e:
                st.warning(f"Cache okuma hatası: {e}")

