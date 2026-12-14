# yt-viral-sim

> **Projenin Amacı:** Birden fazla YouTube kanalı kurmak ve büyütmek için geliştirilmiş; gerçek YouTube verilerinden, 100 dilimli crowd `heatmap` izleme eğrilerinden, yerel `RapidOCR` görsel metin okumasından, tarih-sızıntısız dış talep sinyallerinden ve kendi YouTube Studio telemetrinizden öğrenen **eğitilebilir viralite simülatörü, Feed-Context Arena ve Multi-Armed Bandit portföy stüdyosu**.

📖 **Vizyon & Felsefe:** [VISION.md](VISION.md) · 🤖 **Diğer AI Ajanlar İçin Rehber:** [AGENTS.md](AGENTS.md)

---

## Sistem Mimarisi

```mermaid
flowchart TD
    A["YouTube Madencisi (yt-dlp + VTT + 100-Bucket Crowd Heatmap)"] --> B["DuckDB Deposu (320 Video · 435 Çift · 315 OCR · 307 Wiki)"]
    B --> C["Özellik Katmanı (200ms Blink + RapidOCR + Ters-U Süre + MiniLM)"]
    C --> D["Sızıntısız Pairwise Ranker (Nested-CV + Monoton OOF Kalibrasyon)"]
    C --> E["Gözetimli Crowd-Heatmap Retention Modeli"]
    D --> F["400ms Feed-Context Arena & VLM/Ollama Pozisyon-Takaslı Hakem"]
    E --> G["1sn Retention Tehlike Eğrisi & Hikâye Açılışı Denetimi"]
    F --> H["Adversarial Self-Play & Çoklu Kanal MAB Portföyü"]
    G --> H
    H --> I["Canlı Studio Table data.csv + Test & Compare Sim-to-Real Çarkı"]
    I --> B
```

## v1 Öne Çıkan Yetenekler (3 Büyük Sıçrama)

1. **Gerçek YouTube `heatmap` Crowd-Retention Modeli:** `yt-dlp` ile videoların 100 dilimli *"En Çok Tekrar İzlenen (Most Replayed)"* eğrilerini çeker (`138` gerçek video); erken tutunma (`early_retention`), gövde sürekliliği (`sustained`) ve tepe noktaları üzerinde gözetimli model eğitir.
2. **Dış Talep & Trend Katmanı (Tarih-Sızıntısız):** Tarihsel videolarda yalnızca `[upload_date - 14g, upload_date - 1g]` penceresinden **Wikipedia Pageviews TAM & Trend Spike** çeker (`307/320` video eşleşti); canlı fikir testlerinde ise **YouTube Autocomplete** önerilerini sorgular.
3. **Gören & Okuyan Paketleme Analizi (`RapidOCR` + Pozisyon-Takaslı VLM Hakem + Resmi Studio CSV):**
   - `rapidocr-onnxruntime` ile thumbnail üzerindeki metni okur, kelime yoğunluğunu ve başlıkla arasındaki **tekrar etmeyen bilgi kazancını** (`ocr_title_info_gain`) hesaplar.
   - `Gemini`, `OpenAI`, `Anthropic`, yerel `Ollama` veya offline multimodal hakemi `(A vs B)` ve `(B vs A)` sıralarıyla yarıştırıp pozisyon yanlılığını eler.
   - Resmi YouTube Studio `Table data.csv` dışa aktarımını (`Content`, `Impressions click-through rate (%)`, `Average view duration` `MM:SS`) doğrudan okur.

## Doğrulanmış Bilimsel Sonuçlar (15 Kanal · 320 Video · 435 Çift)

Tüm geliştirmeler **10 Geliştirme Kanalı (`233` video)** üzerinde sınanıp ardından **5 Kilitli Görülmemiş Kanal** (`@CleoAbram`, `@fern-tv`, `@ColdFusion`, `@GrahamStephan`, `@BebarBilim`) üzerinde tek seferde **Zero-Shot** doğrulanmıştır:

| Katman / Deney | Kapsam | Doğruluk | Ek Metrikler |
| :--- | :--- | :---: | :--- |
| **Dev Ablasyon (Exp 1: Ters-U + Hijyen)** | `10` Dev Kanalı (`344` çift, LCO-CV) | **%62.8** | AUC: **0.684** · Yüksek Güven: **%68.8** · Permütasyon **`p = 0.00332`** |
| **5 Kilitli Kanal Final Sınavı** | `5` Görülmemiş Kanal (`91` çift, Zero-Shot) | **%54.9** | Bebar Bilim **%80.0**, ColdFusion **%62.5**, fern **%58.3** |
| **14 Kanal Genel LCO Benchmark** | `15` Kanal Havuzu (`434` çift, Zero-Shot) | **%62.7** micro (**%64.6** macro) | Fireship **%100**, ColdFusion **%87.5**, Evrim Ağacı **%77.8**, Bebar Bilim **%76.0**, Ali Abdaal **%75.8**, Kurzgesagt **%69.6**, Veritasium **%67.4** |
| **Tier 3: Gerçek Viral vs. Flop Arena** | `12` Birebir Vaka (Zero-Shot + Gerçek Thumbnail) | **%75.0** (`9 / 12`) | `Brier: 0.2285` · `20/20 pytest` yeşil |
| **Crowd-Heatmap Retention LCO-CV** | `138` Gerçek `Most Replayed` Videosu | `MAE: 0.0717` | `361` kanal-içi çift |

> **Dürüst Not (Bilimsel Sınır):** Wikipedia 429 hız sınırından kaynaklanan yapay sıçramayı yakalayıp temizlediğimizde, salt açık veriden sıfır-overfitting genelleme tavanının **~%63–65** olduğunu gözlemledik. Bu yüzden sistem emin olamadığı vakalarda **`Belirsiz / Dış Gündem Bağımlı`** uyarısı verir ve gerçek **Sim-to-Real Studio** kalibrasyonuyla kanalınıza özel hale gelir.

## Kurulum & Çalıştırma

```bash
uv sync --extra dev
uv run yt-sim serve
```

Tarayıcıda `http://127.0.0.1:8765` adresini açın.

## CLI Komutları

```bash
uv run yt-sim mine --channel @veritasium --niche science_explainer --max-videos 20
uv run yt-sim backfill-v1
uv run yt-sim heatmap-train
uv run yt-sim experiments
uv run yt-sim train
uv run yt-sim benchmark --pairs 12
uv run yt-sim demand --topic "NVIDIA Blackwell AI"
uv run yt-sim vlm-judge --title-a "Why 90% of Cloud SaaS Fails" --title-b "Cloud SaaS Review"
uv run yt-sim calibrate --studio-csv data/samples/studio_analytics_sample.csv
uv run yt-sim portfolio
```

## Opsiyonel Sağlayıcılar

Hiçbir API anahtarı olmadan **%100 lokal/offline** çalışır. İsteğe bağlı olarak ekleyebileceğiniz ortam değişkenleri:
- `GEMINI_API_KEY` / `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` veya `OLLAMA_HOST`: VLM / LLM pozisyon-takaslı hakem için.
- `YOUTUBE_API_KEY`: YouTube Data API v3 kotası için.
