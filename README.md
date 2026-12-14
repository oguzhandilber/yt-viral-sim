# yt-viral-sim

Eğitilebilir **YouTube Viralite Simülasyon Motoru**, **Feed-Context Arena (400ms & 200ms Blink-Test)**, **Zaman Serisi Retention Tehlike Analizörü**, **Adversarial Self-Play Turnuvası** ve **Çoklu Kanal Multi-Armed Bandit Portföy Stüdyosu**.

> API anahtarı olmadan **%100 lokal/offline** çalışır (`yt-dlp` + Open-Source CV/NLP/ML). İsteğe bağlı olarak `YOUTUBE_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` veya `OLLAMA_HOST` ile zenginleştirilebilir.

## Mimari Özet

1. **Sıfır Videoyla Cold-Start Eğitim (`miner`):** Gerçek YouTube kanallarından `yt-dlp` ile video, istatistik ve thumbnail verisi çeker; kanal-içi `Outlier_Score = views / median` normalizasyonuyla **Counterfactual Çiftler** kurar.
2. **Multimodal CV + NLP Pairwise Ranker (`features` + `models`):**
   - `Pillow + NumPy + SciPy` tabanlı **Spectral Residual Saliency (200ms Mobile Blink-Test)** ve canlı ısı haritası üretimi.
   - Türkçe + İngilizce NLP sinyalleriyle **Bradley-Terry L2 Logistic + LightGBM Pairwise Ensemble** ve Isotonic kalibrasyon.
   - Goodhart Yasası'nı önlemek için **İzleme Sonrası Pişmanlık Cezası (`R_regret`)** ve trend klonlamayı cezalandıran **`crowding_index`**.
3. **Feed-Context Arena & Retention Hazard (`simulator`):**
   - Aday başlık + thumbnail'i 11 gerçek niş rakibinin yanında 12'li akışta 4 heterojen izleyici personasına (`NicheExpert`, `LateNightScroller`, `SkepticalNonSub`, `BingeWatcher`) karşı test eder.
   - Senaryoları 1 saniyelik sağkalım eğrisi `S(t)` ve *"0:18'de neden kapattım?"* çıkış mülakatlarıyla denetler; Shorts için 3sn Swipe-Away ve Loop Dikişi fiziğini ayırır.
   - **Adversarial Self-Play Turnuvası** ile clickbait tuzaklarını eleyip kazanan paketleri seçer.
4. **Sim-to-Real Kalibrasyon & Çoklu Kanal MAB (`portfolio`):** YouTube Studio CSV ve native *Test & Compare* A/B sonuçlarıyla persona eşiklerini kalibre eder; Thompson Sampling (`%70 Exploit / %20 Mutate / %10 Explore`), CUSUM kayma dedektörü, Kill-Gate kararları, RPM × Viralite Pareto ve AdSense Blast-Radius koruması sunar.

## Gerçek Veri Doğrulama Sonuçları (15 Kanal · 320 Video · 435 Çift · Kilitli 5-Kanal Sınavı)

10 Geliştirme kanalı (`233` video) üzerinde ablasyonlar koşulup ardından hiç dokunulmamış **5 Kilitli Test Kanalı** (`@CleoAbram`, `@fern-tv`, `@ColdFusion`, `@GrahamStephan`, `@BebarBilim`) üzerinde sıfır-ayar (**Zero-Shot**) sınavı uygulanmıştır:

| Doğrulama Katmanı | Kapsam | Doğruluk | Ek Metrikler |
| :--- | :--- | :---: | :--- |
| **Dev Ablasyon (Exp 1: Ters-U + Hijyen)** | `10` Dev Kanalı (`344` çift, LCO-CV) | **%62.8** | AUC: **0.684** · Yüksek Güven: **%68.8** · Permütasyon **`p = 0.00332`** |
| **Dev Ablasyon (Exp 3: Sıfır-Regex ONNX)** | `10` Dev Kanalı (`CLIP + MiniLM` kontrastif) | **%58.1** | AUC: **0.653** · Yüksek Güven: **%67.3** |
| **5 Kilitli Kanal Final Sınavı** | `5` Görülmemiş Kanal (`91` çift, Zero-Shot) | **%54.9** | Bebar Bilim **%80.0**, ColdFusion **%62.5**, fern **%58.3** |
| **14 Kanal Genel LCO Benchmark** | `15` Kanal Havuzu (`434` çift, LCO-CV) | **%58.3** micro (**%60.2** macro) | Fireship **%100**, Evrim Ağacı **%77.8**, Kurzgesagt **%73.9**, Veritasium **%62.8** |
| **Tier 1 Zamansal Out-of-Time** | `188` eğitim / `132` test videosu (`55` çift) | **%56.4** | Brier: **0.2386** · **ECE: 0.0231** |

## Kurulum & Çalıştırma

```bash
uv sync --extra dev
uv run yt-sim serve
```

Tarayıcıda `http://127.0.0.1:8765` adresini açın.

## CLI Komutları

```bash
# 1. Kanal veya seed niş madenciliği
uv run yt-sim mine --channel @veritasium --niche science_explainer --max-videos 16

# 2. Pairwise Ranker eğitimi ve kronolojik doğrulama
uv run yt-sim train

# 3. 400ms Feed-Context Arena & 200ms Blink-Test simülasyonu
uv run yt-sim arena --title "Why 90% of Cloud SaaS Will Be Replaced by Local AI Agents" --niche tech_ai

# 4. 1sn Retention Hazard & Sentetik Çıkış Mülakatı
uv run yt-sim retention --title "Why Local AI Agents Win" --script-file my_script.txt

# 5. Adversarial Self-Play Turnuvası
uv run yt-sim tournament --topic "Local AI Agents" --niche tech_ai

# 6. Sim-to-Real Studio + Test & Compare Kalibrasyonu
uv run yt-sim calibrate --studio-csv data/samples/studio_analytics_sample.csv --ab-json data/samples/test_compare_sample.json

# 7. Çoklu Kanal MAB Portföy & Politika Denetimi
uv run yt-sim portfolio

# 8. 3 Katmanlı Sızıntısız Gerçek Viral Video Benchmark (Out-of-Time + Zero-Shot + Transkript)
uv run yt-sim benchmark --pairs 12

# 9. Bilimsel Ablasyon Deneyleri (Exp 0-5), Permütasyon Testi & 5 Kilitli Kanal Sınavı
uv run yt-sim experiments
```

## Opsiyonel API Anahtarları

Sistem hiçbir anahtar olmadan tam çalışır. Dilerseniz ortam değişkeni ekleyerek canlı API zenginleştirmesi açabilirsiniz:
- `YOUTUBE_API_KEY`: YouTube Data API v3 kotası
- `GEMINI_API_KEY` / `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`: Opsiyonel LLM mutasyonları
