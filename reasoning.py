"""
Modül 3b – SPARQL Entegrasyonu & Logical Reasoning
=====================================================
Lab1 Kriteri:
  • En az 3 temel SPARQL query fonksiyonu
  • RDF grafı üzerinden mantıksal çıkarım (reasoning)

Felsefe: Bilgi Grafiği sadece depo değil, akıl yürütme motorudur.
Veriden → Bilgiye → Zekaya geçişin somut göstergesi.
"""

import logging
from typing import List, Dict
from rdflib import Graph, Namespace, Literal, RDF, RDFS

from config import RDF_NAMESPACE

logger = logging.getLogger(__name__)
JSGA = Namespace(RDF_NAMESPACE)


# ═══════════════════════════════════════════════════════════════════
# 1) TEMEL SPARQL QUERY FONKSİYONLARI (En az 3 adet)
# ═══════════════════════════════════════════════════════════════════

def sparql_get_all_requirements(g: Graph) -> List[Dict]:
    """
    SPARQL-1: Tüm alım türleri ve bunların gereksinimlerini getir.
    Örnek çıktı: Subay Alımı → Lisans Mezunu, KPSS >= 70
    """
    query = f"""
    PREFIX jsga: <{RDF_NAMESPACE}>
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

    SELECT ?alim_label ?gereksinim_label
    WHERE {{
        ?alim rdf:type jsga:ALIM_TURU .
        ?alim rdfs:label ?alim_label .
        ?alim jsga:gereksinim ?gereksinim .
        ?gereksinim rdfs:label ?gereksinim_label .
    }}
    ORDER BY ?alim_label
    """
    try:
        results = g.query(query)
        rows = []
        for row in results:
            rows.append({
                "alim_turu": str(row[0]),
                "gereksinim": str(row[1]),
            })
        logger.info(f"[SPARQL-1] Gereksinimler: {len(rows)} sonuç")
        return rows
    except Exception as e:
        logger.error(f"[SPARQL-1] Hata: {e}")
        return []


def sparql_get_exams_by_recruitment(g: Graph) -> List[Dict]:
    """
    SPARQL-2: Her doküman için ilişkili sınav aşamalarını getir.
    Yapısal bilgi: Hangi alım hangi sınavları içeriyor?
    """
    query = f"""
    PREFIX jsga: <{RDF_NAMESPACE}>
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

    SELECT ?doc_label ?sinav_label
    WHERE {{
        ?doc rdf:type jsga:Dokuman .
        ?doc rdfs:label ?doc_label .
        ?doc jsga:sinav ?sinav .
        ?sinav rdfs:label ?sinav_label .
    }}
    ORDER BY ?doc_label
    """
    try:
        results = g.query(query)
        rows = []
        for row in results:
            rows.append({
                "dokuman": str(row[0]),
                "sinav": str(row[1]),
            })
        logger.info(f"[SPARQL-2] Sınavlar: {len(rows)} sonuç")
        return rows
    except Exception as e:
        logger.error(f"[SPARQL-2] Hata: {e}")
        return []


def sparql_get_institutions(g: Graph) -> List[Dict]:
    """
    SPARQL-3: Tüm kurumları ve Wikidata bağlantılarını getir.
    Entity Linking sonuçlarını da sorgular (owl:sameAs).
    """
    query = f"""
    PREFIX jsga: <{RDF_NAMESPACE}>
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
    PREFIX owl: <http://www.w3.org/2002/07/owl#>
    PREFIX schema: <http://schema.org/>

    SELECT ?kurum_label ?wikidata_uri ?qid
    WHERE {{
        ?kurum rdf:type jsga:KURUM .
        ?kurum rdfs:label ?kurum_label .
        OPTIONAL {{ ?kurum owl:sameAs ?wikidata_uri . }}
        OPTIONAL {{ ?kurum schema:identifier ?qid . }}
    }}
    ORDER BY ?kurum_label
    """
    try:
        results = g.query(query)
        rows = []
        for row in results:
            rows.append({
                "kurum": str(row[0]),
                "wikidata": str(row[1]) if row[1] else "—",
                "qid": str(row[2]) if row[2] else "—",
            })
        logger.info(f"[SPARQL-3] Kurumlar: {len(rows)} sonuç")
        return rows
    except Exception as e:
        logger.error(f"[SPARQL-3] Hata: {e}")
        return []


def sparql_keyword_search(g: Graph, keyword: str) -> List[Dict]:
    """
    Bonus SPARQL: Anahtar kelimeye göre ilişkili tüm triple'ları getir.
    Hybrid retrieval'da KG tarafını besler.
    """
    keyword_lower = keyword.lower()
    query = f"""
    PREFIX jsga: <{RDF_NAMESPACE}>
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

    SELECT ?subject_label ?predicate ?object_label
    WHERE {{
        ?subject rdfs:label ?subject_label .
        ?subject ?predicate ?object .
        ?object rdfs:label ?object_label .
        FILTER(
            CONTAINS(LCASE(STR(?subject_label)), "{keyword_lower}") ||
            CONTAINS(LCASE(STR(?object_label)), "{keyword_lower}")
        )
    }}
    LIMIT 30
    """
    try:
        results = g.query(query)
        rows = []
        for row in results:
            rows.append({
                "subject": str(row[0]),
                "predicate": str(row[1]).split("/")[-1],
                "object": str(row[2]),
            })
        return rows
    except Exception as e:
        logger.warning(f"[SPARQL-KW] Hata: {e}")
        return []


# ═══════════════════════════════════════════════════════════════════
# 2) LOGICAL REASONING — RDF Tabanlı Çıkarım Motoru
# ═══════════════════════════════════════════════════════════════════

# Çıkarım kuralları: RDF ilişkilerine dayalı mantıksal kurallar
INFERENCE_RULES = [
    {
        "name": "Eğitim Şartı Çıkarımı",
        "description": "Lisans mezunu → Eğitim şartını sağlıyor",
        "condition_type": "GEREKSINIM",
        "condition_pattern": "lisans",
        "inferred_label": "Eğitim Şartını Sağlıyor",
        "inferred_type": "UYGUNLUK",
    },
    {
        "name": "Ön Lisans Eğitim Çıkarımı",
        "description": "Ön lisans mezunu → Astsubay eğitim şartını sağlıyor",
        "condition_type": "GEREKSINIM",
        "condition_pattern": "ön lisans",
        "inferred_label": "Astsubay Eğitim Şartını Sağlıyor",
        "inferred_type": "UYGUNLUK",
    },
    {
        "name": "Sınav Süreci Çıkarımı",
        "description": "Yazılı sınav + mülakat → Tam sınav süreci gerekli",
        "condition_type": "SINAV",
        "condition_pattern": "yazılı sınav",
        "inferred_label": "Çok Aşamalı Sınav Süreci Gerekli",
        "inferred_type": "SONUC",
    },
    {
        "name": "KPSS Çıkarımı",
        "description": "KPSS gereksinimi → ÖSYM başvurusu zorunlu",
        "condition_type": "GEREKSINIM",
        "condition_pattern": "kpss",
        "inferred_label": "ÖSYM Başvurusu Zorunlu",
        "inferred_type": "SONUC",
    },
    {
        "name": "Sağlık Çıkarımı",
        "description": "Sağlık raporu şartı → Hastane randevusu gerekli",
        "condition_type": "GEREKSINIM",
        "condition_pattern": "sağlık",
        "inferred_label": "Tam Teşekküllü Hastane Raporu Gerekli",
        "inferred_type": "SONUC",
    },
]


def run_logical_reasoning(g: Graph) -> Dict:
    """
    RDF grafındaki ilişkiler üzerinden mantıksal çıkarım yapar.
    
    if-else yerine, grafın yapısını sorgulayarak yeni bilgi üretir:
    - GEREKSINIM varlıklarını tarar
    - Kural eşleşmesi varsa yeni triple (çıkarım) ekler
    - Zincirleme çıkarım yapabilir
    
    Returns: {"inferred_count": int, "rules_fired": list, "details": list}
    """
    logger.info("[Reasoning] Mantıksal çıkarım motoru başlatılıyor...")

    HAS_INFERENCE = JSGA["cikarim"]
    SATISFIES = JSGA["sagliyor"]

    inferred_count = 0
    rules_fired = []
    details = []

    # ── Adım 1: Graftaki tüm varlıkları ve etiketlerini çek ──
    entity_query = f"""
    PREFIX jsga: <{RDF_NAMESPACE}>
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
    SELECT ?entity ?label ?type
    WHERE {{
        ?entity rdfs:label ?label .
        ?entity rdf:type ?type .
    }}
    """
    entities = list(g.query(entity_query))

    # ── Adım 2: Her varlık için kuralları kontrol et ──
    for entity_uri, label, etype in entities:
        label_str = str(label).lower()
        type_str = str(etype).split("/")[-1]

        for rule in INFERENCE_RULES:
            if type_str != rule["condition_type"]:
                continue
            if rule["condition_pattern"] not in label_str:
                continue

            # Kural eşleşti → yeni triple üret
            inference_uri = JSGA[f"cikarim_{_safe(rule['inferred_label'])}"]

            # Çıkarım düğümü oluştur
            g.add((inference_uri, RDF.type, JSGA[rule["inferred_type"]]))
            g.add((inference_uri, RDFS.label, Literal(rule["inferred_label"])))

            # Varlık → çıkarımı sağlıyor
            g.add((entity_uri, SATISFIES, inference_uri))

            # Çıkarımın kaynağı
            g.add((inference_uri, HAS_INFERENCE, Literal(rule["name"])))

            inferred_count += 1
            if rule["name"] not in rules_fired:
                rules_fired.append(rule["name"])

            details.append({
                "kaynak_varlik": str(label),
                "kural": rule["name"],
                "cikarim": rule["inferred_label"],
            })
            logger.info(f"  💡 {label} → [{rule['name']}] → {rule['inferred_label']}")

    # ── Adım 3: Zincirleme çıkarım ──
    # Eğer bir alım türü hem eğitim hem KPSS gerektiriyorsa → Tam nitelikli aday
    chain_query = f"""
    PREFIX jsga: <{RDF_NAMESPACE}>
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
    SELECT ?alim ?alim_label
    WHERE {{
        ?alim rdf:type jsga:ALIM_TURU .
        ?alim rdfs:label ?alim_label .
        ?alim jsga:gereksinim ?g1 .
        ?alim jsga:gereksinim ?g2 .
        ?g1 jsga:sagliyor ?c1 .
        ?g2 jsga:sagliyor ?c2 .
        FILTER(?c1 != ?c2)
    }}
    """
    try:
        chain_results = list(g.query(chain_query))
        seen_chains = set()
        for row in chain_results:
            alim_label = str(row[1])
            if alim_label in seen_chains:
                continue
            seen_chains.add(alim_label)

            chain_uri = JSGA[f"cikarim_coklu_sart_{_safe(alim_label)}"]
            g.add((chain_uri, RDF.type, JSGA["SONUC"]))
            g.add((chain_uri, RDFS.label,
                   Literal(f"{alim_label} → Çoklu Şart Gerektirir")))
            g.add((row[0], SATISFIES, chain_uri))
            inferred_count += 1

            details.append({
                "kaynak_varlik": alim_label,
                "kural": "Zincirleme Çıkarım",
                "cikarim": f"Çoklu Şart Gerektirir",
            })
            logger.info(f"  ⛓ {alim_label} → Çoklu Şart Gerektirir (zincirleme)")
    except Exception as e:
        logger.debug(f"[Reasoning] Zincirleme sorgu hatası: {e}")

    logger.info(f"[Reasoning] Tamamlandı: {inferred_count} çıkarım, "
                f"{len(rules_fired)} kural tetiklendi")

    return {
        "inferred_count": inferred_count,
        "rules_fired": rules_fired,
        "details": details,
    }


def _safe(text: str) -> str:
    """URI-safe string."""
    import re
    c = re.sub(r'[^\w]', '_', text.strip())
    return re.sub(r'_+', '_', c).strip('_')[:60]
