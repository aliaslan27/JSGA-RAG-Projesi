"""
Merkezi Konfigürasyon Dosyası
=============================
Tüm pipeline parametreleri tek bir noktadan yönetilir.
"""

import os
from pathlib import Path

# ── Proje Kök Dizini ──
BASE_DIR = Path(__file__).resolve().parent

# ── Veri Dizinleri ──
DATA_DIR        = BASE_DIR / "data"
RAW_DIR         = DATA_DIR / "raw"          # Ham PDF / HTML
PROCESSED_DIR   = DATA_DIR / "processed"    # Temizlenmiş CSV
GRAPH_DIR       = DATA_DIR / "graph"        # RDF / KG çıktıları
CHROMA_DIR      = DATA_DIR / "chromadb"     # Vektör veritabanı

# Dizinleri oluştur
for d in [RAW_DIR, PROCESSED_DIR, GRAPH_DIR, CHROMA_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Web Scraping ──
JSGA_BASE_URL = "https://www.jsga.edu.tr"
JSGA_DUYURU_URL = f"{JSGA_BASE_URL}/duyurular"
REQUEST_TIMEOUT = 15          # saniye
REQUEST_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/125.0 Safari/537.36"
}

# ── OCR ──
TESSERACT_LANG = "tur"        # Türkçe OCR
TESSERACT_CMD  = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# ── Chunking ──
CHUNK_SIZE    = 256            # token
CHUNK_OVERLAP = 30             # token

# ── Embedding & ChromaDB ──
EMBEDDING_MODEL   = "emrecan/bert-base-turkish-cased-mean-nli-stsb-tr"
CHROMA_COLLECTION = "jsga_mevzuat"
SIMILARITY_METRIC = "cosine"   # ChromaDB distance metric

# ── Gemini ──
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL   = "gemini-2.0-flash"

# ── spaCy ──
SPACY_MODEL = "xx_ent_wiki_sm"  # Çok dilli model (Türkçe desteği)

# ── RDF Namespace ──
RDF_NAMESPACE = "http://jsga.mevzuat.tr/ontology/"
OWL_NAMESPACE = "http://www.w3.org/2002/07/owl#"
SCHEMA_NAMESPACE = "http://schema.org/"

# ── Wikidata Entity Linking ──
WIKIDATA_API_URL = "https://www.wikidata.org/w/api.php"
WIKIDATA_CACHE_PATH = DATA_DIR / "wikidata_cache.json"
WIKIDATA_ENTITY_BASE = "http://www.wikidata.org/entity/"

# ── Veri Kalitesi Eşikleri ──
QUALITY_THRESHOLDS = {
    "accuracy":     0.90,
    "completeness": 0.95,
    "consistency":  0.90,
    "uniqueness":   0.98,
    "timeliness":   0.85,
    "validity":     0.90,
}
