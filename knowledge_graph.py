"""
Modül 3 - Semantic Enrichment (Knowledge Graph)
=================================================
• spaCy + Regex → NER (Varlık Çıkarma)
• RDFLib → Subject-Predicate-Object (Triple) Bilgi Grafiği
Örnek: Subay Alımı -> Gereksinim -> Lisans Mezunu
"""

import re, logging
from typing import List, Dict, Tuple
from pathlib import Path

import spacy
from rdflib import Graph, Namespace, Literal, URIRef, RDF, RDFS
import pandas as pd

from config import GRAPH_DIR, RDF_NAMESPACE, SPACY_MODEL

logger = logging.getLogger(__name__)

# ── RDF Namespace ──
JSGA = Namespace(RDF_NAMESPACE)


# ═══════════════════════════════════════════════════════════════════
# 1) NLP & VARLIK ÇIKARMA (NER)
# ═══════════════════════════════════════════════════════════════════

# Domain-specific Regex kalıpları (Türkçe mevzuat)
ENTITY_PATTERNS = {
    "ALIM_TURU": [
        r"(?:subay|astsubay|uzman\s*(?:erbaş|çavuş)|sözleşmeli\s*(?:er|erbaş|subay))\s*(?:alım[ıi]?|temini?)",
        r"(?:dış\s*kaynaktan|iç\s*kaynaktan)\s*(?:subay|astsubay)\s*(?:alım[ıi]?|temini?)",
        r"(?:muvazzaf|sözleşmeli)\s*(?:subay|astsubay)\s*(?:alım[ıi]?|adayı?)",
    ],
    "GEREKSINIM": [
        r"(?:lisans|ön\s*lisans|yüksek\s*lisans|doktora)\s*(?:mezunu?|diploması)",
        r"(?:yaş\s*(?:sınırı|şartı|koşulu))[:\s]*(\d{2}[\s\-–]\d{2})",
        r"boy\s*(?:sınırı|şartı|alt\s*sınırı?)[:\s]*(\d{2,3})\s*cm",
        r"kilo\s*(?:sınırı|şartı|alt\s*sınırı?)[:\s]*(\d{2,3})\s*kg",
        r"KPSS\s*(?:puanı|taban\s*puanı?)[:\s]*(\d{2,3})",
        r"(?:ehliyet|sürücü\s*belgesi)\s*(?:sınıfı)?[:\s]*([A-E]\d?)",
        r"(?:askerlik|bedelli|tecil)\s*(?:durumu|şartı|hizmeti)",
        r"(?:adli\s*sicil|sabıka)\s*(?:kaydı|şartı)",
        r"(?:sağlık\s*raporu|tam\s*teşekküllü)\s*(?:şartı|belgesi)?",
    ],
    "KURUM": [
        r"jandarma\s*(?:genel\s*komutanlığı|ve\s*sahil\s*güvenlik)",
        r"sahil\s*güvenlik\s*komutanlığı",
        r"JSGA|J\.?S\.?G\.?A\.?",
        r"(?:milli\s*savunma|içişleri)\s*bakanlığı",
        r"ÖSYM|YÖK|MSB",
    ],
    "SINAV": [
        r"(?:yazılı\s*sınav|sözlü\s*sınav|mülakat|fiziki\s*yeterlilik)",
        r"(?:ön\s*sağlık|sağlık\s*muayenesi|psikoteknik)",
        r"KPSS\s*(?:\d{4})?",
    ],
    "TARIH": [
        r"\d{1,2}\s*(?:Ocak|Şubat|Mart|Nisan|Mayıs|Haziran|Temmuz|Ağustos|Eylül|Ekim|Kasım|Aralık)\s*\d{4}",
        r"\d{2}[./]\d{2}[./]\d{4}",
        r"(?:başvuru|müracaat|son\s*başvuru)\s*(?:tarihi|süresi)",
    ],
    "BRANS": [
        r"(?:piyade|topçu|istihkam|muhabere|lojistik|hukuk|sağlık|bilişim|istihbarat)",
        r"(?:deniz|kara|hava)\s*(?:kuvvetleri)?",
        r"(?:siber\s*güvenlik|elektronik\s*harp|harita)",
    ],
}


def load_spacy_model():
    """spaCy modelini yükler. Yoksa indirmeyi dener."""
    try:
        return spacy.load(SPACY_MODEL)
    except OSError:
        logger.info(f"[NER] spaCy model indiriliyor: {SPACY_MODEL}")
        spacy.cli.download(SPACY_MODEL)
        return spacy.load(SPACY_MODEL)


def extract_entities_regex(text: str) -> List[Dict[str, str]]:
    """Regex tabanlı domain-specific varlık çıkarma."""
    entities = []
    text_lower = text.lower()
    for entity_type, patterns in ENTITY_PATTERNS.items():
        for pattern in patterns:
            matches = re.finditer(pattern, text_lower)
            for match in matches:
                entity_text = match.group(0).strip()
                if entity_text and len(entity_text) > 2:
                    entities.append({
                        "text": entity_text,
                        "type": entity_type,
                        "start": match.start(),
                        "end": match.end(),
                        "method": "regex"
                    })
    return entities


def extract_entities_spacy(text: str, nlp) -> List[Dict[str, str]]:
    """spaCy NER ile varlık çıkarma."""
    doc = nlp(text[:100000])  # spaCy karakter limiti
    entities = []
    for ent in doc.ents:
        entities.append({
            "text": ent.text.strip(),
            "type": ent.label_,
            "start": ent.start_char,
            "end": ent.end_char,
            "method": "spacy"
        })
    return entities


def extract_all_entities(text: str, nlp=None) -> List[Dict[str, str]]:
    """Hem Regex hem spaCy ile birleşik NER."""
    entities = extract_entities_regex(text)
    if nlp:
        spacy_ents = extract_entities_spacy(text, nlp)
        entities.extend(spacy_ents)
    # Deduplicate
    seen = set()
    unique = []
    for e in entities:
        key = (e["text"].lower(), e["type"])
        if key not in seen:
            seen.add(key)
            unique.append(e)
    return unique


# ═══════════════════════════════════════════════════════════════════
# 2) KNOWLEDGE GRAPH (RDFLib)
# ═══════════════════════════════════════════════════════════════════

def _sanitize_uri(text: str) -> str:
    """URI-safe string oluşturur."""
    clean = re.sub(r'[^\w]', '_', text.strip())
    clean = re.sub(r'_+', '_', clean).strip('_')
    return clean[:80] if clean else "unknown"


def build_knowledge_graph(df: pd.DataFrame, nlp=None) -> Graph:
    """
    DataFrame'deki metinlerden varlıkları çıkarıp RDF Knowledge Graph oluşturur.
    Triple yapısı: Subject -[Predicate]-> Object
    """
    g = Graph()
    g.bind("jsga", JSGA)
    g.bind("rdfs", RDFS)

    logger.info("[KG] Knowledge Graph oluşturuluyor...")

    # Predicate URI'ları
    HAS_REQUIREMENT  = JSGA["gereksinim"]
    HAS_EXAM         = JSGA["sinav"]
    BELONGS_TO       = JSGA["kurum"]
    HAS_DATE         = JSGA["tarih"]
    HAS_BRANCH       = JSGA["brans"]
    HAS_TYPE         = JSGA["tur"]
    HAS_SOURCE       = JSGA["kaynak"]

    predicate_map = {
        "ALIM_TURU":   HAS_TYPE,
        "GEREKSINIM":  HAS_REQUIREMENT,
        "KURUM":       BELONGS_TO,
        "SINAV":       HAS_EXAM,
        "TARIH":       HAS_DATE,
        "BRANS":       HAS_BRANCH,
    }

    total_triples = 0

    for idx, row in df.iterrows():
        metin = str(row.get("metin", ""))
        baslik = str(row.get("baslik", ""))
        if not metin:
            continue

        # Subject: Doküman düğümü
        doc_uri = JSGA[f"dokuman_{idx}"]
        g.add((doc_uri, RDF.type, JSGA["Dokuman"]))
        g.add((doc_uri, RDFS.label, Literal(baslik)))
        g.add((doc_uri, HAS_SOURCE, Literal(row.get("kaynak", ""))))

        # Varlıkları çıkar
        entities = extract_all_entities(metin, nlp)

        for ent in entities:
            ent_uri_name = _sanitize_uri(ent["text"])
            ent_uri = JSGA[ent_uri_name]

            # Varlık tipi
            ent_type = ent["type"]
            g.add((ent_uri, RDF.type, JSGA[ent_type]))
            g.add((ent_uri, RDFS.label, Literal(ent["text"])))

            # Triple: Dokuman -[predicate]-> Entity
            predicate = predicate_map.get(ent_type, JSGA["ilgili"])
            g.add((doc_uri, predicate, ent_uri))
            total_triples += 1

        # Varlıklar arası ilişkiler
        alim_ents = [e for e in entities if e["type"] == "ALIM_TURU"]
        gerek_ents = [e for e in entities if e["type"] == "GEREKSINIM"]
        for alim in alim_ents:
            alim_uri = JSGA[_sanitize_uri(alim["text"])]
            for gerek in gerek_ents:
                gerek_uri = JSGA[_sanitize_uri(gerek["text"])]
                g.add((alim_uri, HAS_REQUIREMENT, gerek_uri))
                total_triples += 1

    logger.info(f"[KG] {total_triples} triple oluşturuldu, {len(g)} toplam statement")
    return g


def save_knowledge_graph(g: Graph, filename: str = "mevzuat_kg") -> Path:
    """Knowledge Graph'ı Turtle ve N-Triples formatlarında kaydeder."""
    ttl_path = GRAPH_DIR / f"{filename}.ttl"
    nt_path = GRAPH_DIR / f"{filename}.nt"

    g.serialize(destination=str(ttl_path), format="turtle")
    g.serialize(destination=str(nt_path), format="nt")

    logger.info(f"[KG] Kaydedildi → {ttl_path}")
    logger.info(f"[KG] Kaydedildi → {nt_path}")
    return ttl_path


def query_knowledge_graph(g: Graph, sparql_query: str = None) -> list:
    """SPARQL sorgusu ile Knowledge Graph'ı sorgular."""
    if sparql_query is None:
        sparql_query = """
        SELECT ?subject ?predicate ?object
        WHERE { ?subject ?predicate ?object }
        LIMIT 50
        """
    results = g.query(sparql_query)
    return [dict(zip(results.vars, row)) for row in results]


def get_kg_statistics(g: Graph) -> Dict:
    """Knowledge Graph istatistiklerini döndürür."""
    types_query = """
    SELECT ?type (COUNT(?s) AS ?count)
    WHERE { ?s rdf:type ?type }
    GROUP BY ?type ORDER BY DESC(?count)
    """
    stats = {
        "total_triples": len(g),
        "unique_subjects": len(set(g.subjects())),
        "unique_predicates": len(set(g.predicates())),
        "unique_objects": len(set(g.objects())),
        "entity_types": [],
    }
    for row in g.query(types_query):
        stats["entity_types"].append({"type": str(row[0]), "count": int(row[1])})
    return stats


def run_knowledge_graph_pipeline(df: pd.DataFrame) -> Tuple[Graph, Dict]:
    """
    Tam KG pipeline'ını çalıştırır:
      1) spaCy + Regex NER → Triple oluşturma
      2) Wikidata Entity Linking → owl:sameAs ekleme
      3) Logical Reasoning → Çıkarım triple'ları
    
    Felsefe: Veri → Bilgi → Zeka dönüşüm zincirinin tam gerçekleşmesi.
    """
    logger.info("=" * 60)
    logger.info("KNOWLEDGE GRAPH PIPELINE BAŞLATILDI")
    logger.info("  Veriden Bilgiye, Bilgiden Zekaya")
    logger.info("=" * 60)

    # ── Adım 1: NER + Triple Oluşturma (Veri → Bilgi) ──
    nlp = load_spacy_model()
    g = build_knowledge_graph(df, nlp)
    base_triples = len(g)
    logger.info(f"[KG] Adım 1 tamamlandı: {base_triples} temel triple")

    # ── Adım 2: Wikidata Entity Linking (Bilgi → Evrensel Bağlam) ──
    try:
        from entity_linking import link_entities_to_wikidata, enrich_graph_with_wikidata
        logger.info("[KG] Adım 2: Wikidata Entity Linking başlatılıyor...")
        # Graftaki tüm KURUM varlıklarını topla
        all_entities = []
        for idx, row in df.iterrows():
            metin = str(row.get("metin", ""))
            if metin:
                ents = extract_all_entities(metin, nlp)
                all_entities.extend(ents)
        linked = link_entities_to_wikidata(all_entities)
        wikidata_count = enrich_graph_with_wikidata(g, linked)
        logger.info(f"[KG] Adım 2 tamamlandı: {wikidata_count} Wikidata bağlantısı")
    except Exception as e:
        logger.warning(f"[KG] Wikidata linking atlandı: {e}")
        wikidata_count = 0

    # ── Adım 3: Logical Reasoning (Bilgi → Zeka) ──
    try:
        from reasoning import run_logical_reasoning
        logger.info("[KG] Adım 3: Mantıksal çıkarım motoru başlatılıyor...")
        reasoning_result = run_logical_reasoning(g)
        logger.info(f"[KG] Adım 3 tamamlandı: {reasoning_result['inferred_count']} çıkarım")
    except Exception as e:
        logger.warning(f"[KG] Reasoning atlandı: {e}")
        reasoning_result = {"inferred_count": 0, "rules_fired": [], "details": []}

    # ── Kaydet ──
    save_knowledge_graph(g)
    stats = get_kg_statistics(g)
    stats["wikidata_links"] = wikidata_count
    stats["inferences"] = reasoning_result["inferred_count"]
    stats["reasoning_details"] = reasoning_result.get("details", [])

    logger.info(f"\n[KG] ═══ Pipeline Özeti ═══")
    logger.info(f"  Temel triple  : {base_triples}")
    logger.info(f"  Wikidata bağ  : {wikidata_count}")
    logger.info(f"  Çıkarımlar    : {reasoning_result['inferred_count']}")
    logger.info(f"  Toplam triple : {len(g)}")

    return g, stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    demo_df = pd.DataFrame([{
        "baslik": "2024 Subay Alımı",
        "metin": "Jandarma Genel Komutanlığı 2024 yılı muvazzaf subay alımı. "
                 "Lisans mezunu adaylar başvurabilir. KPSS puanı en az 70 olmalıdır. "
                 "Yazılı sınav ve mülakat yapılacaktır. Son başvuru tarihi 15 Mart 2024.",
        "kaynak": "JSGA_Web",
    }])
    g, stats = run_knowledge_graph_pipeline(demo_df)
    print(f"\n✓ Triples: {stats['total_triples']}")
    print(f"✓ Wikidata: {stats.get('wikidata_links', 0)}")
    print(f"✓ Çıkarımlar: {stats.get('inferences', 0)}")
    print(f"✓ Entity types: {stats['entity_types']}")
