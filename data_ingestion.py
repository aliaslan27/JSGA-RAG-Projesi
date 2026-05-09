"""
Modül 1 – Data Ingestion (Extract)
===================================
• BeautifulSoup  → JSGA duyuru sayfalarından veri çekme
• PyMuPDF (fitz) → PDF dosyalarından metin çıkarma
• pytesseract    → Taranmış (scanned) PDF'ler için OCR desteği

Hocanın İstediği: "BeautifulSoup ile JSGA duyurularından ve PyMuPDF ile
resmi alım kılavuzlarından veri çeken fonksiyonları yaz. Eğer PDF
taranmışsa pytesseract OCR desteği ekle."
"""

import re
import logging
from pathlib import Path
from typing import List, Dict, Optional

import requests
from bs4 import BeautifulSoup
import fitz                          # PyMuPDF
from PIL import Image
import pytesseract
import io

from config import (
    JSGA_DUYURU_URL, JSGA_BASE_URL, REQUEST_TIMEOUT,
    REQUEST_HEADERS, RAW_DIR, TESSERACT_LANG, TESSERACT_CMD
)

# ── Logger ──
logger = logging.getLogger(__name__)

# ── Tesseract yapılandırması ──
pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD


# ═══════════════════════════════════════════════════════════════════
# 1) WEB SCRAPING — JSGA DUYURULARI
# ═══════════════════════════════════════════════════════════════════

def fetch_page(url: str) -> Optional[BeautifulSoup]:
    """
    Verilen URL'den HTML içeriğini çeker ve BeautifulSoup nesnesi döndürür.
    Bağlantı hatası durumunda None döndürür.
    """
    try:
        response = requests.get(
            url,
            headers=REQUEST_HEADERS,
            timeout=REQUEST_TIMEOUT
        )
        response.raise_for_status()
        response.encoding = "utf-8"
        return BeautifulSoup(response.text, "html.parser")
    except requests.RequestException as e:
        logger.error(f"[Scraping] Sayfa çekilemedi → {url} | Hata: {e}")
        return None


def scrape_jsga_duyurular(max_pages: int = 5) -> List[Dict[str, str]]:
    """
    JSGA duyuru sayfalarından başlık, tarih, özet ve bağlantı bilgilerini çeker.

    Returns:
        List[Dict] → Her biri {"baslik", "tarih", "ozet", "url", "kaynak"} içerir.
    """
    results = []
    logger.info(f"[Scraping] JSGA duyuruları çekiliyor … (max {max_pages} sayfa)")

    for page_num in range(1, max_pages + 1):
        url = f"{JSGA_DUYURU_URL}?page={page_num}"
        soup = fetch_page(url)
        if soup is None:
            continue

        # ── Duyuru kartlarını bul ──
        articles = soup.find_all("article") or soup.find_all("div", class_=re.compile(r"duyuru|news|card|item", re.I))
        if not articles:
            # Fallback: tüm bağlantıları tara
            articles = soup.find_all("a", href=re.compile(r"duyuru|ilan|personel|alim", re.I))

        for art in articles:
            record = _parse_duyuru_element(art)
            if record:
                results.append(record)

        logger.info(f"  → Sayfa {page_num}: {len(articles)} öğe bulundu")

    logger.info(f"[Scraping] Toplam {len(results)} duyuru çekildi.")
    return results


def _parse_duyuru_element(element) -> Optional[Dict[str, str]]:
    """Tek bir duyuru HTML öğesini yapılandırılmış sözlüğe dönüştürür."""
    try:
        # Başlık
        title_tag = element.find(["h2", "h3", "h4", "a"])
        baslik = title_tag.get_text(strip=True) if title_tag else element.get_text(strip=True)[:120]

        # URL
        link_tag = element.find("a", href=True) if element.name != "a" else element
        href = link_tag["href"] if link_tag else ""
        if href and not href.startswith("http"):
            href = JSGA_BASE_URL + href

        # Tarih
        date_tag = element.find("time") or element.find("span", class_=re.compile(r"date|tarih", re.I))
        tarih = date_tag.get_text(strip=True) if date_tag else ""

        # Özet
        summary_tag = element.find("p")
        ozet = summary_tag.get_text(strip=True) if summary_tag else ""

        if not baslik:
            return None

        return {
            "baslik": baslik,
            "tarih": tarih,
            "ozet": ozet,
            "url": href,
            "kaynak": "JSGA_Web"
        }
    except Exception as e:
        logger.warning(f"[Scraping] Öğe ayrıştırma hatası: {e}")
        return None


def scrape_duyuru_detay(url: str) -> str:
    """Tek bir duyuru detay sayfasının tam metnini çeker."""
    soup = fetch_page(url)
    if soup is None:
        return ""

    # Ana içerik alanını bul
    content_area = (
        soup.find("div", class_=re.compile(r"content|icerik|detail|detay", re.I))
        or soup.find("article")
        or soup.find("main")
    )
    if content_area:
        return content_area.get_text(separator="\n", strip=True)
    return soup.get_text(separator="\n", strip=True)


# ═══════════════════════════════════════════════════════════════════
# 2) PDF EXTRACTİON — PyMuPDF + OCR
# ═══════════════════════════════════════════════════════════════════

def extract_text_from_pdf(pdf_path: str) -> Dict[str, object]:
    """
    PDF dosyasından metin çıkarır.
    • Dijital PDF → PyMuPDF ile doğrudan metin
    • Taranmış PDF → pytesseract OCR ile metin

    Returns:
        Dict → {"dosya", "sayfa_sayisi", "metod", "metin", "basliklar"}
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        logger.error(f"[PDF] Dosya bulunamadı: {pdf_path}")
        return {}

    logger.info(f"[PDF] İşleniyor: {pdf_path.name}")
    doc = fitz.open(str(pdf_path))

    full_text = ""
    metod = "dijital"
    basliklar = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text")

        # ── Dijital metin yoksa OCR'a geç ──
        if len(text.strip()) < 30:
            metod = "ocr"
            text = _ocr_page(page)
            logger.info(f"  → Sayfa {page_num + 1}: OCR uygulandı")

        # ── Başlıkları tespit et ──
        page_headers = _detect_headings(page)
        basliklar.extend(page_headers)

        full_text += f"\n--- Sayfa {page_num + 1} ---\n{text}"

    doc.close()

    result = {
        "dosya": pdf_path.name,
        "sayfa_sayisi": len(doc),
        "metod": metod,
        "metin": full_text.strip(),
        "basliklar": basliklar,
        "kaynak": "PDF_Kilavuz"
    }
    logger.info(f"[PDF] Tamamlandı: {pdf_path.name} | {len(doc)} sayfa | Metod: {metod}")
    return result


def _ocr_page(page) -> str:
    """Sayfa görüntüsünü oluşturup pytesseract ile OCR uygular."""
    try:
        pix = page.get_pixmap(dpi=300)
        img_data = pix.tobytes("png")
        img = Image.open(io.BytesIO(img_data))
        text = pytesseract.image_to_string(img, lang=TESSERACT_LANG)
        return text
    except Exception as e:
        logger.error(f"[OCR] Hata: {e}")
        return ""


def _detect_headings(page) -> List[str]:
    """
    Sayfa içindeki başlıkları font boyutuna göre tespit eder.
    Büyük fontlu metinler başlık olarak işaretlenir.
    """
    headings = []
    blocks = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)
    for block in blocks.get("blocks", []):
        if block.get("type") == 0:  # text block
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    if span.get("size", 0) >= 14 or "bold" in span.get("font", "").lower():
                        text = span["text"].strip()
                        if text and len(text) > 3:
                            headings.append(text)
    return headings


# ═══════════════════════════════════════════════════════════════════
# 3) TOPLU İŞLEM
# ═══════════════════════════════════════════════════════════════════

def process_all_pdfs(directory: str = None) -> List[Dict]:
    """Belirtilen dizindeki tüm PDF dosyalarını işler."""
    pdf_dir = Path(directory) if directory else RAW_DIR
    pdf_files = list(pdf_dir.glob("*.pdf"))

    if not pdf_files:
        logger.warning(f"[PDF] {pdf_dir} içinde PDF bulunamadı.")
        return []

    results = []
    for pdf_file in pdf_files:
        result = extract_text_from_pdf(str(pdf_file))
        if result:
            results.append(result)

    logger.info(f"[PDF] Toplam {len(results)} PDF işlendi.")
    return results


def run_full_ingestion() -> Dict[str, list]:
    """
    Tam veri çekme pipeline'ını çalıştırır:
    1) JSGA web scraping
    2) PDF extraction
    """
    logger.info("=" * 60)
    logger.info("DATA INGESTION BAŞLATILDI")
    logger.info("=" * 60)

    # 1) Web scraping
    web_data = scrape_jsga_duyurular()

    # 2) PDF extraction
    pdf_data = process_all_pdfs()

    summary = {
        "web_kayitlari": web_data,
        "pdf_kayitlari": pdf_data,
        "toplam_web": len(web_data),
        "toplam_pdf": len(pdf_data),
    }

    logger.info(f"[Ingestion] Tamamlandı → Web: {len(web_data)}, PDF: {len(pdf_data)}")
    return summary


# ── Test ──
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    data = run_full_ingestion()
    print(f"\n✓ Web duyuruları: {data['toplam_web']}")
    print(f"✓ PDF dokümanları: {data['toplam_pdf']}")
