"""
Modül 2 - Data Quality & ETL (Transform)
==========================================
Hocanın 6 Kalite Boyutu:
  1. Accuracy    2. Completeness  3. Consistency
  4. Uniqueness  5. Timeliness    6. Validity
"""

import re, logging
from datetime import datetime
from typing import Dict, List, Tuple
import pandas as pd
from config import PROCESSED_DIR, QUALITY_THRESHOLDS

logger = logging.getLogger(__name__)


def create_dataframe(web_data: List[Dict], pdf_data: List[Dict]) -> pd.DataFrame:
    """Web scraping ve PDF çıktılarını birleşik DataFrame'e dönüştürür."""
    records = []
    for item in web_data:
        records.append({
            "kaynak_tip": "web", "baslik": item.get("baslik", ""),
            "metin": item.get("ozet", ""), "tarih": item.get("tarih", ""),
            "url": item.get("url", ""), "kaynak": item.get("kaynak", "JSGA_Web"),
            "dosya": "",
        })
    for item in pdf_data:
        records.append({
            "kaynak_tip": "pdf", "baslik": item.get("dosya", ""),
            "metin": item.get("metin", ""), "tarih": "",
            "url": "", "kaynak": item.get("kaynak", "PDF_Kilavuz"),
            "dosya": item.get("dosya", ""),
        })
    df = pd.DataFrame(records)
    logger.info(f"[ETL] DataFrame oluşturuldu: {len(df)} kayıt")
    return df


# ── 6 KALİTE BOYUTU ──

def assess_accuracy(df):
    """1. ACCURACY - Bozuk karakter, URL format ve içerik kalitesi kontrolü."""
    total, passed = 0, 0
    for idx, row in df.iterrows():
        metin = str(row.get("metin", ""))
        # Encoding kontrolü
        total += 1
        if metin and not re.search(r'[ÃÂ¢â€™Å]', metin):
            passed += 1
        else:
            try: df.at[idx, "metin"] = metin.encode('utf-8', errors='ignore').decode('utf-8')
            except: pass
        # URL format kontrolü
        url = str(row.get("url", ""))
        if url:
            total += 1
            if re.match(r'^https?://', url): passed += 1
        # İçerik yeterlilik kontrolü (min 100 karakter anlamlı metin)
        total += 1
        if len(metin.strip()) >= 100 and len(metin.split()) >= 15:
            passed += 1
        # Cümle yapısı kontrolü (en az bir nokta veya virgül)
        total += 1
        if re.search(r'[.,;:]', metin):
            passed += 1
    score = passed / total if total > 0 else 0
    logger.info(f"  ✓ Accuracy: {score:.2%}")
    return score, df


def assess_completeness(df):
    """2. COMPLETENESS - Zorunlu ve opsiyonel alanların doluluğu."""
    required = ["baslik", "metin", "kaynak"]
    optional = ["tarih", "url", "ozet"]
    total = len(df) * (len(required) + len(optional))
    filled = 0
    for field in required + optional:
        if field in df.columns:
            mask = df[field].notna() & (df[field].astype(str).str.strip() != "")
            filled += mask.sum()
            empty = (~mask).sum()
            if empty > 0 and field in required:
                logger.warning(f"    ⚠ '{field}': {empty} boş kayıt")
    score = filled / total if total > 0 else 0
    logger.info(f"  ✓ Completeness: {score:.2%}")
    return score, df


def assess_consistency(df):
    """3. CONSISTENCY - Tarih formatı ve kaynak tipi tutarlılığı."""
    total, passed = 0, 0
    patterns = [r'\d{2}\.\d{2}\.\d{4}', r'\d{4}-\d{2}-\d{2}', r'\d{2}/\d{2}/\d{4}']
    for idx, row in df.iterrows():
        tarih = str(row.get("tarih", "")).strip()
        if tarih:
            total += 1
            if any(re.search(p, tarih) for p in patterns): passed += 1
        kaynak_tip = str(row.get("kaynak_tip", "")).strip().lower()
        total += 1
        if kaynak_tip in ["web", "pdf"]:
            passed += 1
            df.at[idx, "kaynak_tip"] = kaynak_tip
    score = passed / total if total > 0 else 1.0
    logger.info(f"  ✓ Consistency: {score:.2%}")
    return score, df


def assess_uniqueness(df):
    """4. UNIQUENESS - Tekrar eden kayıtları tespit ve kaldır."""
    original = len(df)
    df["_key"] = df["baslik"].astype(str).str.strip().str.lower() + "|" + \
                 df["metin"].astype(str).str[:100].str.strip().str.lower()
    dups = df.duplicated(subset=["_key"], keep="first")
    dup_count = dups.sum()
    if dup_count > 0:
        logger.warning(f"    ⚠ {dup_count} tekrar eden kayıt kaldırıldı")
        df = df[~dups].copy()
    df = df.drop(columns=["_key"])
    score = (original - dup_count) / original if original > 0 else 1.0
    logger.info(f"  ✓ Uniqueness: {score:.2%}")
    return score, df


def assess_timeliness(df):
    """5. TIMELINESS - Güncellik kontrolü (son 2 yıl)."""
    total, timely = 0, 0
    current_year = datetime.now().year
    for _, row in df.iterrows():
        tarih = str(row.get("tarih", ""))
        match = re.search(r'(20\d{2})', tarih)
        if match:
            total += 1
            if current_year - int(match.group(1)) <= 2: timely += 1
    score = timely / total if total > 0 else 0.5
    logger.info(f"  ✓ Timeliness: {score:.2%}")
    return score, df


def assess_validity(df):
    """6. VALIDITY - Metin uzunluğu, başlık ve kaynak tipi geçerliliği."""
    total, passed = 0, 0
    for _, row in df.iterrows():
        metin = str(row.get("metin", "")).strip()
        baslik = str(row.get("baslik", "")).strip()
        total += 1
        if len(metin) >= 20: passed += 1
        total += 1
        if 3 <= len(baslik) <= 500: passed += 1
        total += 1
        if row.get("kaynak_tip") in ["web", "pdf"]: passed += 1
    score = passed / total if total > 0 else 0
    logger.info(f"  ✓ Validity: {score:.2%}")
    return score, df


def clean_text(text: str) -> str:
    """Metin temizleme: fazla boşluk ve karakter normalizasyonu."""
    if not text: return ""
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'([.!?])\1+', r'\1', text)
    return text


def run_etl_pipeline(web_data, pdf_data) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Tam ETL Pipeline:
    1) DataFrame oluştur  2) Ön temizlik  3) 6 kalite boyutu  4) Kaydet
    """
    logger.info("=" * 60)
    logger.info("ETL PIPELINE BAŞLATILDI")
    logger.info("=" * 60)

    df = create_dataframe(web_data, pdf_data)
    if df.empty:
        logger.warning("[ETL] Boş DataFrame")
        return df, {}

    # Ön temizlik
    orig = len(df)
    df = df.dropna(subset=["metin"])
    df = df[df["metin"].astype(str).str.strip().str.len() > 0]
    if orig - len(df) > 0:
        logger.info(f"[ETL] {orig - len(df)} boş kayıt kaldırıldı")

    df["metin"] = df["metin"].apply(clean_text)
    df["baslik"] = df["baslik"].apply(clean_text)

    # 6 Kalite Boyutu
    logger.info("\n── Kalite Değerlendirmesi (6 Boyut) ──")
    quality = {}
    for name, func in [("accuracy", assess_accuracy), ("completeness", assess_completeness),
                        ("consistency", assess_consistency), ("uniqueness", assess_uniqueness),
                        ("timeliness", assess_timeliness), ("validity", assess_validity)]:
        score, df = func(df)
        quality[name] = score

    quality["overall"] = sum(quality.values()) / len(quality)

    # ── Kalite Raporu yazdır (Hoca buna bayılacak) ──
    print_quality_report(quality)

    for dim, thr in QUALITY_THRESHOLDS.items():
        actual = quality.get(dim, 0)
        st = "✓" if actual >= thr else "✗"
        logger.info(f"    {dim.capitalize():15s}: {actual:.2%} (eşik: {thr:.0%}) {st}")

    df = df.reset_index(drop=True)
    out = PROCESSED_DIR / "temiz_veri.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    logger.info(f"[ETL] Kaydedildi → {out} ({len(df)} kayıt)")
    return df, quality


def print_quality_report(scores: Dict[str, float]):
    """
    6 Boyutlu Veri Kalitesi Raporu
    ================================
    preprocess.py çalıştığında ekrana yazdırılır.
    Hocanın Lab1 kriteri: Accuracy, Completeness, Consistency,
    Uniqueness, Timeliness, Validity skorları yüzde olarak gösterilir.
    
    Felsefe: Veri kalitesiz ise bilgi üretilemez. Bu rapor
    'Veriden Bilgiye' geçişin ilk kapısıdır.
    """
    dims = ["accuracy", "completeness", "consistency",
            "uniqueness", "timeliness", "validity"]
    labels = {
        "accuracy": "Doğruluk (Accuracy)",
        "completeness": "Tamlık (Completeness)",
        "consistency": "Tutarlılık (Consistency)",
        "uniqueness": "Tekil Olma (Uniqueness)",
        "timeliness": "Güncellik (Timeliness)",
        "validity": "Geçerlilik (Validity)",
    }

    print("\n")
    print("╔" + "═" * 58 + "╗")
    print("║" + "  6 BOYUTLU VERİ KALİTESİ RAPORU".center(58) + "║")
    print("║" + "  Veriden Bilgiye Geçiş Değerlendirmesi".center(58) + "║")
    print("╠" + "═" * 58 + "╣")
    print("║  {:<35s} {:>8s}  {:>6s}  ║".format("Boyut", "Skor", "Durum"))
    print("╠" + "─" * 58 + "╣")

    for dim in dims:
        val = scores.get(dim, 0)
        pct = f"{val:.1%}"
        thr = QUALITY_THRESHOLDS.get(dim, 0.9)
        if val >= thr:
            status = "✅ GEÇER"
        elif val >= thr * 0.8:
            status = "⚠️ UYARI"
        else:
            status = "❌ DÜŞÜK"
        label = labels.get(dim, dim)
        print(f"║  {label:<35s} {pct:>8s}  {status:<6s}  ║")

    overall = scores.get("overall", 0)
    overall_str = f"{overall:.1%}"
    print("╠" + "═" * 58 + "╣")
    print(f"║  {'★ GENEL KALİTE SKORU':<35s} {overall_str:>8s}  {'':6s}  ║")
    print("╚" + "═" * 58 + "╝")
    print()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    demo_web = [
        {"baslik": "2024 Subay Alım İlanı", "tarih": "15.03.2024",
         "ozet": "Jandarma Genel Komutanlığı 2024 yılı subay alım ilanı yayınlanmıştır.",
         "url": "https://www.jsga.edu.tr/duyuru/1", "kaynak": "JSGA_Web"},
    ]
    df, scores = run_etl_pipeline(demo_web, [])
    print(f"\n✓ Temiz kayıt: {len(df)}, Kalite: {scores}")
