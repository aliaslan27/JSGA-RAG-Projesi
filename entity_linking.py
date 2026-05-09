"""
Modül 3a – Entity Linking (Wikidata)
======================================
Lab1 Kriteri: Metinden çıkarılan varlıkları Wikidata API ile eşleştir,
QID'lerini RDF grafına owl:sameAs / schema:identifier olarak ekle.
wikidata_cache.json mantığı ile API çağrılarını önbelleğe al.

Felsefe: Veri → Bilgi dönüşümünde her varlığın evrensel bir kimliği olmalı.
"""

import json, logging, time, re
from pathlib import Path
from typing import Dict, Optional

import requests
from rdflib import Graph, Namespace, URIRef, Literal

from config import (
    WIKIDATA_API_URL, WIKIDATA_CACHE_PATH,
    WIKIDATA_ENTITY_BASE, RDF_NAMESPACE,
    OWL_NAMESPACE, SCHEMA_NAMESPACE
)

logger = logging.getLogger(__name__)

JSGA = Namespace(RDF_NAMESPACE)
OWL  = Namespace(OWL_NAMESPACE)
SCHEMA = Namespace(SCHEMA_NAMESPACE)

# ── Domain-specific arama ipuçları ──
SEARCH_HINTS = {
    "jandarma genel komutanlığı": "Turkish Gendarmerie",
    "sahil güvenlik komutanlığı": "Turkish Coast Guard",
    "jsga": "Jandarma ve Sahil Güvenlik Akademisi",
    "milli savunma bakanlığı": "Ministry of National Defence Turkey",
    "içişleri bakanlığı": "Ministry of Interior Turkey",
    "ösym": "ÖSYM",
    "yök": "Council of Higher Education Turkey",
    "subay": "military officer",
    "astsubay": "non-commissioned officer",
    "teğmen": "second lieutenant",
    "yüzbaşı": "captain military",
    "binbaşı": "major military rank",
    "ankara": "Ankara",
    "istanbul": "Istanbul",
    "izmir": "Izmir",
}


# ═══════════════════════════════════════════════════════════════════
# 1) CACHE YÖNETİMİ
# ═══════════════════════════════════════════════════════════════════

def _load_cache() -> Dict:
    """wikidata_cache.json dosyasını yükler."""
    if WIKIDATA_CACHE_PATH.exists():
        with open(WIKIDATA_CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_cache(cache: Dict):
    """Cache'i diske yazar."""
    with open(WIKIDATA_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


# ═══════════════════════════════════════════════════════════════════
# 2) WIKIDATA API SORGUSU
# ═══════════════════════════════════════════════════════════════════

def search_wikidata(entity_text: str, language: str = "tr") -> Optional[Dict]:
    """
    Wikidata API ile varlık arar.
    Returns: {"qid": "Q...", "label": "...", "description": "..."} veya None
    """
    # Önce ipuçlarına bak
    search_term = SEARCH_HINTS.get(entity_text.lower(), entity_text)

    params = {
        "action": "wbsearchentities",
        "search": search_term,
        "language": language,
        "format": "json",
        "limit": 3,
        "type": "item",
    }

    try:
        resp = requests.get(WIKIDATA_API_URL, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()

        results = data.get("search", [])
        if not results:
            # İngilizce ile tekrar dene
            if language != "en":
                params["language"] = "en"
                params["search"] = search_term
                resp = requests.get(WIKIDATA_API_URL, params=params, timeout=10)
                data = resp.json()
                results = data.get("search", [])

        if results:
            top = results[0]
            return {
                "qid": top.get("id", ""),
                "label": top.get("label", ""),
                "description": top.get("description", ""),
                "url": f"{WIKIDATA_ENTITY_BASE}{top.get('id', '')}",
            }
    except Exception as e:
        logger.warning(f"[Wikidata] API hatası '{entity_text}': {e}")

    return None


# ═══════════════════════════════════════════════════════════════════
# 3) TOPLU ENTITY LINKING
# ═══════════════════════════════════════════════════════════════════

def link_entities_to_wikidata(entities: list) -> Dict[str, Dict]:
    """
    Varlık listesini Wikidata ile eşleştirir.
    Cache mantığıyla gereksiz API çağrılarını önler.
    """
    cache = _load_cache()
    linked = {}
    api_calls = 0

    linkable_types = {"KURUM", "BRANS", "ORG", "LOC", "GPE", "PER"}

    for ent in entities:
        ent_text = ent.get("text", "").strip().lower()
        ent_type = ent.get("type", "")

        if not ent_text or len(ent_text) < 3:
            continue
        if ent_type not in linkable_types:
            continue

        # Cache kontrol
        if ent_text in cache:
            linked[ent_text] = cache[ent_text]
            continue

        # API sorgusu
        result = search_wikidata(ent_text)
        if result:
            cache[ent_text] = result
            linked[ent_text] = result
            api_calls += 1
            logger.info(f"  🔗 {ent_text} → {result['qid']} ({result['label']})")
        else:
            cache[ent_text] = {"qid": None, "label": ent_text, "description": "Eşleşme yok"}
            logger.debug(f"  ✗ {ent_text} → Wikidata eşleşmesi bulunamadı")

        # Rate limiting
        if api_calls > 0 and api_calls % 5 == 0:
            time.sleep(1)

    _save_cache(cache)
    logger.info(f"[Wikidata] {len(linked)} varlık eşleştirildi ({api_calls} API çağrısı)")
    return linked


def _sanitize_uri(text: str) -> str:
    """URI-safe string oluşturur."""
    clean = re.sub(r'[^\w]', '_', text.strip())
    clean = re.sub(r'_+', '_', clean).strip('_')
    return clean[:80] if clean else "unknown"


def enrich_graph_with_wikidata(g: Graph, linked_entities: Dict[str, Dict]) -> int:
    """
    Eşleştirilen varlıkları RDF grafına owl:sameAs ve schema:identifier
    olarak ekler. Lab1 kriteri: evrensel kimlik bağlama.
    """
    g.bind("owl", OWL)
    g.bind("schema", SCHEMA)

    added = 0
    for ent_text, wiki_info in linked_entities.items():
        qid = wiki_info.get("qid")
        if not qid:
            continue

        ent_uri = JSGA[_sanitize_uri(ent_text)]
        wiki_uri = URIRef(f"{WIKIDATA_ENTITY_BASE}{qid}")

        # owl:sameAs → Bu varlık Wikidata'daki şununla aynıdır
        g.add((ent_uri, OWL["sameAs"], wiki_uri))

        # schema:identifier → QID'yi literal olarak da ekle
        g.add((ent_uri, SCHEMA["identifier"], Literal(qid)))

        # schema:url → Wikidata URL'si
        g.add((ent_uri, SCHEMA["url"], Literal(wiki_info.get("url", ""))))

        added += 1

    logger.info(f"[Wikidata→RDF] {added} owl:sameAs + schema:identifier eklendi")
    return added
