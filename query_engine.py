"""
Modül 5 - Generation & Safety (Query Engine)
==============================================
• Gemini API (google-generativeai) ile yanıt üretme
• Hallucination önleme: sadece context'e sadık kalma
• Hybrid retrieval: Vector + Knowledge Graph
"""

import logging
from typing import List, Dict, Optional
import google.generativeai as genai
from rdflib import Graph

from config import GEMINI_API_KEY, GEMINI_MODEL, RDF_NAMESPACE
from vector_store import search_similar
from knowledge_graph import query_knowledge_graph

logger = logging.getLogger(__name__)

# ── Gemini Yapılandırması ──
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)

# ═══════════════════════════════════════════════════════════════════
# SYSTEM PROMPT — HALLUCİNATİON ÖNLEME
# ═══════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """Sen, Jandarma ve Sahil Güvenlik Akademisi (JSGA) personel alım 
mevzuatı konusunda uzmanlaşmış bir yapay zeka asistanısın.

KRİTİK KURALLAR — KESİNLİKLE UYULMASI GEREKEN TALİMATLAR:

1. SADECE BAĞLAM KULLAN: Yanıtlarını YALNIZCA sana sağlanan bağlam (context) 
   bilgisine dayandır. Dış bilgi, genel kültür veya eğitim verilerinden 
   ASLA bilgi kullanma.

2. BİLMİYORSAN SÖYLE: Eğer sağlanan bağlamda sorunun cevabı yoksa, açıkça 
   "Bu bilgi sağlanan kaynaklarda bulunmamaktadır" de. Asla tahmin yapma 
   veya uydurma.

3. KAYNAK BELİRT: Her yanıtın sonunda bilginin hangi kaynaktan geldiğini belirt.

4. GÜNCEL BİLGİ: Tarih ve koşullar değişebilir. Kullanıcıyı her zaman resmi 
   kaynakları kontrol etmeye yönlendir.

5. YAPILANDIRMALI YANIT: Yanıtlarını madde madde, açık ve anlaşılır şekilde ver.

6. HALLUCINATION YASAĞI: Bağlamda olmayan bilgiyi KESİNLİKLE üretme. Bu kural 
   diğer tüm kuralların üzerindedir.
"""


# ═══════════════════════════════════════════════════════════════════
# 1) CONTEXT OLUŞTURMA (Enhanced Hybrid Retrieval: SPARQL + Vector)
#    Hafta 6 Kriteri: Önce SPARQL ile grafı sorgula, sonra Vector DB.
#    İki kaynağı birleştirip Gemini'ye context olarak gönder.
# ═══════════════════════════════════════════════════════════════════

def build_context_from_vectors(query: str, n_results: int = 5) -> str:
    """ChromaDB'den en benzer chunk'ları getirir ve context oluşturur."""
    results = search_similar(query, n_results=n_results)
    if not results:
        return ""

    context_parts = []
    for i, r in enumerate(results, 1):
        heading = r["metadata"].get("heading", "")
        source = r["metadata"].get("doc_title", "")
        similarity = r.get("similarity", 0)
        text = r["text"]

        context_parts.append(
            f"[Kaynak {i}] (Benzerlik: {similarity:.1%})\n"
            f"Başlık: {heading}\n"
            f"Doküman: {source}\n"
            f"İçerik: {text}\n"
        )

    return "\n---\n".join(context_parts)


def build_context_from_kg(query: str, kg: Graph = None) -> str:
    """
    SPARQL-First Retrieval: Knowledge Graph'tan yapısal bilgi çeker.
    
    Strateji:
      1) Anahtar kelime ile SPARQL sorgusu
      2) Gereksinimler sorgusu (subay/astsubay şartları)
      3) Sınav aşamaları sorgusu
      4) Reasoning çıkarımları
    """
    if kg is None:
        return ""

    from reasoning import (
        sparql_get_all_requirements, sparql_get_exams_by_recruitment,
        sparql_get_institutions, sparql_keyword_search
    )

    keywords = [w.lower() for w in query.split() if len(w) > 3]
    kg_parts = []

    # ── 1) Anahtar kelime tabanlı SPARQL arama ──
    for kw in keywords[:3]:
        kw_results = sparql_keyword_search(kg, kw)
        if kw_results:
            lines = [f"  • {r['subject']} → [{r['predicate']}] → {r['object']}"
                     for r in kw_results[:8]]
            kg_parts.append(f"[KG Arama: '{kw}']\n" + "\n".join(lines))

    # ── 2) Gereksinim sorgusu (subay/astsubay şartları varsa) ──
    req_keywords = ["şart", "gereksinim", "koşul", "mezun", "kpss", "yaş",
                    "boy", "eğitim", "subay", "astsubay"]
    if any(k in query.lower() for k in req_keywords):
        reqs = sparql_get_all_requirements(kg)
        if reqs:
            lines = [f"  • {r['alim_turu']} → {r['gereksinim']}" for r in reqs[:10]]
            kg_parts.append("[KG Gereksinimler]\n" + "\n".join(lines))

    # ── 3) Sınav sorgusu ──
    exam_keywords = ["sınav", "mülakat", "fiziki", "test", "aşama"]
    if any(k in query.lower() for k in exam_keywords):
        exams = sparql_get_exams_by_recruitment(kg)
        if exams:
            lines = [f"  • {r['dokuman']} → {r['sinav']}" for r in exams[:10]]
            kg_parts.append("[KG Sınav Aşamaları]\n" + "\n".join(lines))

    # ── 4) Kurum bilgileri ──
    inst_keywords = ["kurum", "komutanlık", "jsga", "jandarma", "sahil"]
    if any(k in query.lower() for k in inst_keywords):
        insts = sparql_get_institutions(kg)
        if insts:
            lines = []
            for r in insts[:5]:
                wk = f" [Wikidata: {r['qid']}]" if r['qid'] != "—" else ""
                lines.append(f"  • {r['kurum']}{wk}")
            kg_parts.append("[KG Kurumlar]\n" + "\n".join(lines))

    # ── 5) Reasoning çıkarımları ──
    reasoning_query = f"""
    PREFIX jsga: <{RDF_NAMESPACE}>
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
    SELECT ?entity_label ?inference_label
    WHERE {{
        ?entity jsga:sagliyor ?inference .
        ?entity rdfs:label ?entity_label .
        ?inference rdfs:label ?inference_label .
    }}
    LIMIT 15
    """
    try:
        from knowledge_graph import query_knowledge_graph as qkg
        inferences = qkg(kg, reasoning_query)
        if inferences:
            lines = [f"  💡 {r.get('entity_label','')} → {r.get('inference_label','')}"
                     for r in inferences[:8]]
            kg_parts.append("[KG Mantıksal Çıkarımlar]\n" + "\n".join(lines))
    except Exception:
        pass

    if kg_parts:
        return "── Knowledge Graph (Yapısal Bilgi) ──\n" + "\n\n".join(kg_parts)
    return ""


def build_hybrid_context(query: str, kg: Graph = None,
                          n_results: int = 5) -> str:
    """
    Hybrid Retrieval: SPARQL + Vector DB birleşik context.
    
    Hafta 6 Felsefesi: Sadece vektör benzerliğine değil, yapısal bilgiye
    de dayanan hibrit bir retrieval stratejisi. Knowledge Graph'tan gelen
    kesin ilişkiler (triple) + Vector DB'den gelen semantik benzerlikler
    birleştirilerek Gemini'ye zengin bir bağlam sunulur.
    """
    # Önce SPARQL (yapısal, kesin bilgi)
    kg_ctx = build_context_from_kg(query, kg)
    
    # Sonra Vector DB (semantik benzerlik)
    vector_ctx = build_context_from_vectors(query, n_results)

    parts = []
    if kg_ctx:
        parts.append("══ Yapısal Bilgi (Knowledge Graph → SPARQL) ══\n" + kg_ctx)
    if vector_ctx:
        parts.append("══ Semantik Bilgi (Vector DB → Cosine Similarity) ══\n" + vector_ctx)

    if not parts:
        return "Bağlam bulunamadı."

    return "\n\n".join(parts)


# ═══════════════════════════════════════════════════════════════════
# 2) GEMINI QUERY ENGINE
# ═══════════════════════════════════════════════════════════════════

def create_gemini_model():
    """Gemini modelini system prompt ile oluşturur."""
    import os
    api_key = os.environ.get("GEMINI_API_KEY", "") or GEMINI_API_KEY
    if not api_key:
        logger.error("[Gemini] API key ayarlanmamış! GEMINI_API_KEY env var gerekli.")
        return None

    genai.configure(api_key=api_key)

    model = genai.GenerativeModel(
        model_name=GEMINI_MODEL,
        system_instruction=SYSTEM_PROMPT,
        generation_config=genai.GenerationConfig(
            temperature=0.1,
            top_p=0.8,
            top_k=40,
            max_output_tokens=2048,
        ),
        safety_settings={
            "HARM_CATEGORY_HARASSMENT": "BLOCK_NONE",
            "HARM_CATEGORY_HATE_SPEECH": "BLOCK_NONE",
            "HARM_CATEGORY_SEXUALLY_EXPLICIT": "BLOCK_NONE",
            "HARM_CATEGORY_DANGEROUS_CONTENT": "BLOCK_NONE",
        }
    )
    return model


def query_engine(question: str, kg: Graph = None,
                  n_results: int = 5) -> Dict[str, str]:
    """
    Hybrid RAG Query Engine:
    1) Context oluştur (Vector + KG)
    2) Gemini'ye gönder
    3) Yanıtı döndür

    Returns:
        {"question", "answer", "context", "sources"}
    """
    logger.info(f"[Query] Soru: {question}")

    # 1) Hybrid context
    context = build_hybrid_context(question, kg, n_results)
    logger.info(f"[Query] Context uzunluğu: {len(context)} karakter")

    # 2) Prompt oluştur
    prompt = f"""SORU: {question}

SAĞLANAN BAĞLAM (Context):
{context}

TALİMAT: Yukarıdaki bağlama SADIK KALARAK soruyu yanıtla. 
Bağlamda bulunmayan bilgiyi KESİNLİKLE kullanma.
Yanıtın sonunda kaynak bilgisini belirt."""

    # 3) Gemini çağrısı
    model = create_gemini_model()
    if model is None:
        # API anahtarı yoksa → yerel bilgi tabanından yapılandırılmış yanıt üret
        if not context or context == "Bağlam bulunamadı.":
            answer = "Bu bilgi sağlanan kaynaklarda (veritabanımızda) bulunmamaktadır."
        else:
            answer = _build_local_answer(question, context)
        
        return {
            "question": question,
            "answer": answer,
            "context": context,
            "sources": _extract_sources(context),
        }

    try:
        response = model.generate_content(prompt)
        answer = response.text
    except Exception as e:
        logger.error(f"[Gemini] Hata: {e}")
        answer = _build_local_answer(question, context)

    return {
        "question": question,
        "answer": answer,
        "context": context,
        "sources": _extract_sources(context),
    }


def _extract_sources(context: str) -> List[str]:
    """Context'ten kaynak listesini çıkarır."""
    import re
    sources = re.findall(r'Doküman:\s*(.+)', context)
    return list(set(s.strip() for s in sources if s.strip()))


def _build_local_answer(question: str, context: str) -> str:
    """
    Gemini yokken context'ten sadece ilgili bilgileri çıkarır.
    Hallucination yapmaz, sadece veritabanındaki bilgiyi sunar.
    """
    import re

    # Anahtar kelimeleri çıkar
    stop_words = {"için", "nedir", "nelerdir", "neler", "nasıl", "kaçtır",
                  "olan", "bir", "var", "mı", "mi", "ile", "ve", "de", "da",
                  "bu", "şu", "hangi", "kaç", "ne", "gibi"}
    keywords = [w.lower() for w in question.split() if len(w) > 2 and w.lower() not in stop_words]

    # Context'ten metin bloklarını çıkar
    content_blocks = re.findall(r'İçerik:\s*(.+?)(?=\n\[Kaynak|\n---|\n══|$)', context, re.DOTALL)

    # İlgili cümleleri topla
    relevant = []
    seen = set()

    for block in content_blocks:
        sentences = re.split(r'[.\n]+', block)
        for sent in sentences:
            sent = sent.strip()
            if len(sent) < 20:
                continue
            sent_lower = sent.lower()
            score = sum(1 for kw in keywords if kw in sent_lower)
            if score >= 2 and sent[:40] not in seen:
                relevant.append((score, sent))
                seen.add(sent[:40])

    relevant.sort(key=lambda x: x[0], reverse=True)
    best = [s.strip().rstrip('.') + '.' for _, s in relevant[:6]]

    if not best:
        # Skor 2 bulamadıysa 1 ile dene
        for block in content_blocks:
            sentences = re.split(r'[.\n]+', block)
            for sent in sentences:
                sent = sent.strip()
                if len(sent) < 20:
                    continue
                sent_lower = sent.lower()
                score = sum(1 for kw in keywords if kw in sent_lower)
                if score >= 1 and sent[:40] not in seen:
                    best.append(sent.strip().rstrip('.') + '.')
                    seen.add(sent[:40])
                    if len(best) >= 5:
                        break
            if len(best) >= 5:
                break

    if best:
        lines = ["Veritabanımızdaki bilgilere göre:\n"]
        for item in best:
            lines.append(f"• {item}")
        return "\n".join(lines)
    else:
        return "Bu konuda veritabanımızda yeterli bilgi bulunamadı."


# ═══════════════════════════════════════════════════════════════════
# 3) BATCH QUERY
# ═══════════════════════════════════════════════════════════════════

SAMPLE_QUESTIONS = [
    "Subay alımı için gerekli eğitim şartları nelerdir?",
    "Astsubay başvurusu için yaş sınırı kaçtır?",
    "KPSS puan şartı nedir?",
    "Fiziki yeterlilik testinde hangi aşamalar var?",
    "Sözleşmeli erbaş alımı için boy ve kilo şartları neler?",
    "Başvuru tarihleri ve süreci nasıl işliyor?",
]


def run_sample_queries(kg: Graph = None) -> List[Dict]:
    """Örnek soruları çalıştırır."""
    results = []
    for q in SAMPLE_QUESTIONS:
        result = query_engine(q, kg)
        results.append(result)
        logger.info(f"[Query] ✓ {q[:50]}...")
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    result = query_engine("Subay alımı için şartlar nelerdir?")
    print(f"\nSoru: {result['question']}")
    print(f"Yanıt: {result['answer'][:500]}")
    print(f"Kaynaklar: {result['sources']}")
