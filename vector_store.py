"""
Modül 4 - Retrieval Strategy (Vector DB)
==========================================
• Heading-aware chunking (256 token / 30 overlap)
• SentenceTransformer → Türkçe embedding
• ChromaDB → Cosine similarity ile vektör depolama
"""

import re, logging, hashlib
from typing import List, Dict, Optional
from pathlib import Path

from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import pandas as pd

from config import (
    CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL,
    CHROMA_DIR, CHROMA_COLLECTION, SIMILARITY_METRIC
)

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# 1) HEADING-AWARE CHUNKING
# ═══════════════════════════════════════════════════════════════════

def heading_aware_split(text: str) -> List[Dict[str, str]]:
    """
    Metni başlıklara duyarlı şekilde bölümlere ayırır.
    Başlık kalıpları: BÜYÜK HARF satırları, "Madde X", "BÖLÜM" vb.
    """
    heading_pattern = re.compile(
        r'^(?:'
        r'[A-ZÇĞİÖŞÜ][A-ZÇĞİÖŞÜ\s\d\-–:\.]{5,}$'  # BÜYÜK HARF başlıklar
        r'|MADDE\s*\d+'                                 # Madde numaraları
        r'|(?:BÖLÜM|KISIM|EK)\s*[\dIVXLCDM]+'          # Bölüm/Kısım
        r'|(?:\d+[\.\)]\s*[A-ZÇĞİÖŞÜ])'               # Numaralı başlıklar
        r')', re.MULTILINE
    )

    sections = []
    lines = text.split('\n')
    current_heading = "Genel"
    current_content = []

    for line in lines:
        stripped = line.strip()
        if heading_pattern.match(stripped) and len(stripped) > 3:
            if current_content:
                sections.append({
                    "heading": current_heading,
                    "content": '\n'.join(current_content).strip()
                })
            current_heading = stripped
            current_content = []
        else:
            if stripped:
                current_content.append(stripped)

    if current_content:
        sections.append({
            "heading": current_heading,
            "content": '\n'.join(current_content).strip()
        })

    return sections if sections else [{"heading": "Genel", "content": text}]


def tokenize_simple(text: str) -> List[str]:
    """Basit whitespace tokenizer."""
    return text.split()


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE,
               overlap: int = CHUNK_OVERLAP) -> List[Dict]:
    """
    Metni heading-aware şekilde chunk_size token / overlap kuralıyla parçalar.
    Her chunk başlık bilgisini de taşır.
    """
    sections = heading_aware_split(text)
    all_chunks = []

    for section in sections:
        heading = section["heading"]
        content = section["content"]
        tokens = tokenize_simple(content)

        if not tokens:
            continue

        if len(tokens) <= chunk_size:
            chunk_text_str = ' '.join(tokens)
            chunk_id = hashlib.md5(chunk_text_str[:100].encode()).hexdigest()[:12]
            all_chunks.append({
                "id": chunk_id,
                "text": chunk_text_str,
                "heading": heading,
                "token_count": len(tokens),
            })
        else:
            start = 0
            chunk_idx = 0
            while start < len(tokens):
                end = min(start + chunk_size, len(tokens))
                chunk_tokens = tokens[start:end]
                chunk_text_str = ' '.join(chunk_tokens)
                chunk_id = hashlib.md5(
                    f"{heading}_{chunk_idx}_{chunk_text_str[:50]}".encode()
                ).hexdigest()[:12]

                all_chunks.append({
                    "id": chunk_id,
                    "text": chunk_text_str,
                    "heading": heading,
                    "token_count": len(chunk_tokens),
                })
                start += chunk_size - overlap
                chunk_idx += 1

    return all_chunks


def chunk_dataframe(df: pd.DataFrame) -> List[Dict]:
    """DataFrame'deki tüm metinleri parçalar."""
    all_chunks = []
    for idx, row in df.iterrows():
        metin = str(row.get("metin", ""))
        baslik = str(row.get("baslik", ""))
        kaynak = str(row.get("kaynak", ""))

        chunks = chunk_text(metin)
        for chunk in chunks:
            chunk["doc_index"] = idx
            chunk["doc_title"] = baslik
            chunk["source"] = kaynak
            all_chunks.append(chunk)

    logger.info(f"[Chunking] {len(df)} doküman → {len(all_chunks)} chunk")
    return all_chunks


# ═══════════════════════════════════════════════════════════════════
# 2) EMBEDDING
# ═══════════════════════════════════════════════════════════════════

_embedding_model = None

def get_embedding_model() -> SentenceTransformer:
    """Singleton embedding model yükleyici."""
    global _embedding_model
    if _embedding_model is None:
        logger.info(f"[Embedding] Model yükleniyor: {EMBEDDING_MODEL}")
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL)
        logger.info("[Embedding] Model hazır")
    return _embedding_model


def generate_embeddings(texts: List[str]) -> List[List[float]]:
    """Metin listesi için embedding vektörleri üretir."""
    model = get_embedding_model()
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=32)
    return embeddings.tolist()


# ═══════════════════════════════════════════════════════════════════
# 3) CHROMADB
# ═══════════════════════════════════════════════════════════════════

def get_chroma_client() -> chromadb.ClientAPI:
    """Persistent ChromaDB client."""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client


def create_or_get_collection(client: chromadb.ClientAPI,
                              name: str = CHROMA_COLLECTION):
    """ChromaDB collection oluştur veya mevcut olanı getir."""
    collection = client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": SIMILARITY_METRIC}
    )
    return collection


def store_chunks_in_chromadb(chunks: List[Dict]) -> int:
    """
    Chunk'ları embedding ile birlikte ChromaDB'ye kaydeder.
    Returns: Kaydedilen chunk sayısı
    """
    if not chunks:
        logger.warning("[ChromaDB] Kaydedilecek chunk yok")
        return 0

    client = get_chroma_client()
    collection = create_or_get_collection(client)

    texts = [c["text"] for c in chunks]
    ids = [f"chunk_{c['id']}" for c in chunks]
    metadatas = [{
        "heading": c.get("heading", ""),
        "doc_title": c.get("doc_title", ""),
        "source": c.get("source", ""),
        "token_count": c.get("token_count", 0),
        "doc_index": c.get("doc_index", 0),
    } for c in chunks]

    # Embedding oluştur
    logger.info(f"[ChromaDB] {len(texts)} chunk için embedding oluşturuluyor...")
    embeddings = generate_embeddings(texts)

    # Batch halinde ekle (ChromaDB limiti)
    batch_size = 100
    for i in range(0, len(ids), batch_size):
        end = min(i + batch_size, len(ids))
        collection.add(
            ids=ids[i:end],
            documents=texts[i:end],
            embeddings=embeddings[i:end],
            metadatas=metadatas[i:end],
        )

    logger.info(f"[ChromaDB] {len(ids)} chunk kaydedildi → collection: {CHROMA_COLLECTION}")
    return len(ids)


def search_similar(query: str, n_results: int = 5) -> List[Dict]:
    """
    Sorguya en benzer chunk'ları cosine similarity ile getirir.
    """
    client = get_chroma_client()
    collection = create_or_get_collection(client)

    query_embedding = generate_embeddings([query])

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=n_results,
        include=["documents", "metadatas", "distances"]
    )

    formatted = []
    if results and results["documents"]:
        for i, doc in enumerate(results["documents"][0]):
            formatted.append({
                "text": doc,
                "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                "distance": results["distances"][0][i] if results["distances"] else 0,
                "similarity": 1 - results["distances"][0][i] if results["distances"] else 0,
            })

    return formatted


# ═══════════════════════════════════════════════════════════════════
# 4) ANA PİPELINE
# ═══════════════════════════════════════════════════════════════════

def run_vector_pipeline(df: pd.DataFrame) -> Dict:
    """
    Tam Vector DB pipeline:
    1) Heading-aware chunking
    2) Embedding oluşturma
    3) ChromaDB'ye kaydetme
    """
    logger.info("=" * 60)
    logger.info("VECTOR DB PIPELINE BAŞLATILDI")
    logger.info("=" * 60)

    chunks = chunk_dataframe(df)
    stored = store_chunks_in_chromadb(chunks)

    stats = {
        "total_chunks": len(chunks),
        "stored_chunks": stored,
        "avg_tokens": sum(c["token_count"] for c in chunks) / len(chunks) if chunks else 0,
        "chunk_size": CHUNK_SIZE,
        "overlap": CHUNK_OVERLAP,
        "model": EMBEDDING_MODEL,
    }

    logger.info(f"[Vector] Tamamlandı: {stored} chunk, "
                f"ort. {stats['avg_tokens']:.0f} token/chunk")
    return stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    demo_df = pd.DataFrame([{
        "baslik": "2024 Subay Alımı Kılavuzu",
        "metin": ("GENEL ŞARTLAR\nJandarma Genel Komutanlığı 2024 yılı subay alımı "
                  "için başvuru şartları. Lisans mezunu olma şartı aranmaktadır. "
                  "KPSS puanı en az 70 olmalıdır.\n\n"
                  "ÖĞRENİM ŞARTLARI\nAdayların 4 yıllık lisans programından "
                  "mezun olmaları gerekmektedir. Mühendislik, hukuk ve tıp "
                  "fakültesi mezunları tercih edilmektedir.\n\n"
                  "SINAV AŞAMALARI\nBaşvuru sonrası yazılı sınav, fiziki yeterlilik "
                  "testi, mülakat ve sağlık muayenesi aşamaları uygulanacaktır."),
        "kaynak": "JSGA_Web",
    }])
    stats = run_vector_pipeline(demo_df)
    print(f"\n✓ Stats: {stats}")

    # Test arama
    results = search_similar("subay alımı için yaş şartı nedir?")
    for r in results:
        print(f"\n  [{r['similarity']:.2%}] {r['text'][:100]}...")
