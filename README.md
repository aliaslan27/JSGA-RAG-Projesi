# Jandarma ve Sahil Güvenlik Personel Alım Mevzuat Asistanı

Bu proje, İskenderun Teknik Üniversitesi (İSTE) Mühendislik Bilişim Uygulamaları 2 (MBU-2) dersi kapsamında Dr. Halil İbrahim Okur'un danışmanlığında geliştirilmiştir. 

Projenin amacı, JSGA personel alım şartlarını (boy, kilo, KPSS, yaş vb.) PDF ve web sitelerinden otomatik çekerek, doğal dilde soru sorulabilen bir asistan (Chatbot) geliştirmektir.

## 📌 Proje İçeriği

Proje genel olarak şu adımlardan oluşuyor:
1. **Web Scraping & OCR:** Resmi duyuruların ve PDF'lerin metin olarak çekilmesi.
2. **ETL (Veri Temizleme):** Metinlerin temizlenmesi ve MBU-2 dersinde istenilen 6 kalite boyutuna göre (Accuracy, Completeness vb.) filtrelenmesi.
3. **Knowledge Graph (Bilgi Grafiği):** Temizlenen verilerden SpaCy kullanarak özne-yüklem-nesne üçlülerinin çıkarılması (RDF formatında).
4. **Vektör Veritabanı:** Semantik arama yapabilmek için ChromaDB kullanıldı.
5. **Entity Linking:** Bilgilerin Wikidata API kullanılarak zenginleştirilmesi.
6. **RAG (Retrieval-Augmented Generation):** Soru sorulduğunda önce kendi veritabanımızda arama yapıp, sonucu Gemini LLM ile kullanıcıya sunma.

## 🚀 Kurulum

Projeyi kendi bilgisayarınızda çalıştırmak için:

```bash
# 1. Sanal ortamı oluşturun ve aktif edin
python -m venv venv
.\venv\Scripts\activate  # Windows için

# 2. Gerekli kütüphaneleri kurun
pip install -r requirements.txt
python -m spacy download xx_ent_wiki_sm

# 3. Uygulamayı başlatın
streamlit run app.py
```
*(Alternatif olarak doğrudan klasördeki `baslat.bat` dosyasına tıklayarak da çalıştırabilirsiniz.)*

## 📁 Proje Dosyaları

- `app.py`: Streamlit ile yazdığım web arayüzü.
- `data_ingestion.py`: Verileri çektiğim modül.
- `etl_pipeline.py`: Veri temizleme ve 6 boyutlu kalite kontrol kısmı.
- `knowledge_graph.py` & `reasoning.py`: Bilgi grafiği oluşturma ve SPARQL sorguları.
- `vector_store.py`: Vektör veritabanı işlemleri.
- `query_engine.py`: Tüm sistemi birleştirip Gemini API'ye bağlayan dosya.

## 💡 Kullanım

Program çalıştığında sol taraftaki menüye Gemini API anahtarınızı girmeniz gerekmektedir (API key olmadan sadece maddeler halinde ham veri döner). "Pipeline Çalıştır" butonuna bastıktan sonra sistem hazır hale gelecektir. Soru-cevap kısmından mevzuatla ilgili sorular sorabilirsiniz.
