# AGENTS.md — Multi-Agent Engineering Contract

Bu depo birden fazla AI ajanın (ve insan geliştiricinin) birlikte çalışacağı şekilde tasarlanmıştır. Kod yazmadan, özellik eklemeden veya yeni deney iddia etmeden önce aşağıdaki mimari haritayı ve **zorunlu anti-overfitting kurallarını** izleyin.

---

## 1. Dizin ve Modül Haritası

- `configs/seed_niches.json`: Geliştirme (Dev) nişleri ve başlangıç kanalları.
- `src/yt_viral_sim/config.py`: Yollar, cache konumları ve **kilitli test kanalları** (`LOCKED_TEST_HANDLES`).
- `src/yt_viral_sim/db/store.py`: Thread-safe `DuckDBStore` (`channels`, `videos`, `counterfactual_pairs`, `model_runs`, `studio_telemetry`, `ab_test_results`, `false_positive_traps`, `portfolio_channels`, `experiments`).
- `src/yt_viral_sim/miner/`:
  - `youtube_miner.py`: `yt-dlp` ile video, thumbnail ve `heatmap` madencisi.
  - `transcript.py`: `yt-dlp` VTT ilk 65-75sn konuşma metni ayıklayıcısı.
  - `heatmap.py`: 100 dilimli YouTube crowd `Most Replayed` ısı haritası çözümleyicisi.
  - `outlier.py`: Kanal-içi medyan normalizasyonu ve `<7 gün` etiket hijyenli counterfactual çift üreticisi.
  - `backfill.py`: Mevcut videolar için toplu OCR + Tarihsel Wikipedia + Heatmap doldurucusu.
- `src/yt_viral_sim/features/`:
  - `thumbnail_cv.py`: Spectral Residual Saliency + 200ms Mobil Blink-Testi + renk/kontrast metrikleri.
  - `thumbnail_ocr.py`: `RapidOCR` yerel OCR + başlıkla tekrar etmeyen bilgi kazancı (`ocr_title_info_gain`).
  - `text_nlp.py`: İki dilli (EN+TR) başlık psikolojisi, meta-duyuru cezası, clickbait aşırılık skoru.
  - `external_demand.py`: Tarih-sızıntısız `[T-14d, T-1d]` Wikipedia Pageviews TAM/Trend + canlı YouTube Autocomplete.
  - `semantic_onnx.py`: `fastembed` (`CLIP ViT-B/32` + `paraphrase-multilingual-MiniLM-L12-v2`) kontrastif eksenler + disk cache.
  - `vlm_judge.py`: Pozisyon-takaslı A-vs-B VLM/LLM hakemi (`Gemini` / `OpenAI` / `Anthropic` / yerel `Ollama` / `offline_multimodal_fallback`).
  - `pipeline.py`: Tüm özellik gruplarını yöneten birleşik `FeaturePipeline`.
- `src/yt_viral_sim/models/`:
  - `pairwise_ranker.py`: `PairwiseViralityRanker` (Ridge + Bradley-Terry Nested-CV Ensemble + Monoton OOF Temperature Calibration + Güven Katmanları + Skor Dağılımı).
  - `heatmap_retention.py`: Gerçek `heatmap_sustained` ve `heatmap_early_retention` üzerinde eğitilen `CrowdHeatmapRetentionModel`.
  - `evaluator.py`: Sıfır video çakışmalı (`train_vids ∩ val_vids = ∅`) out-of-time değerlendirme.
  - `benchmark.py`: 3 katmanlı benchmark (`Temporal` + `Leave-Channel-Out` + `Vaka/Transkript`).
  - `experiments.py`: 10 Dev kanalı ablasyon suite'i + 300 permütasyon testi + **5 Kilitli Kanal Final Sınavı**.
  - `calibration.py`: Compact CSV ve resmi YouTube Studio `Table data.csv` otomatik çözümleyici + Sim-to-Real kalibrasyon.
- `src/yt_viral_sim/simulator/`: `personas.py`, `feed_arena.py`, `retention_hazard.py`, `comment_debate.py`, `self_play.py`.
- `src/yt_viral_sim/portfolio/`: `bandit.py` (Thompson Sampling + Kill-Gates + CUSUM), `pareto.py` (RPM × Viralite + Viral DNA Transferi), `policy_guard.py`.
- `src/yt_viral_sim/cli.py`, `api/app.py`, `web/index.html`, `web/app.js`.

---

## 2. Zorunlu Anti-Overfitting ve Sıfır-Sızıntı Kuralları

Bir ajan bu repoda model veya özellik değiştiriyorsa şu 5 kural **kesinlikle ihlal edilemez**:

1. **Kilitli Test Kanallarına Dokunma Yasağı:** `LOCKED_TEST_HANDLES` (`@CleoAbram`, `@fern-tv`, `@ColdFusion`, `@GrahamStephan`, `@BebarBilim`) üzerinde asla hiperparametre veya özellik seçimi yapmayın. Tüm geliştirme kararları yalnızca **10 Dev Kanalı** Leave-Channel-Out CV üzerinde verilmelidir.
2. **Ayrık Video Bölünmesi:** `train_vids` ve `val_vids` kümeleri her zaman tamamen ayrık (`isdisjoint`) olmalıdır; çiftleri rastgele veya doğrudan bölmeyin.
3. **Gelecek Verisi Sızıntısı Yasağı:** Dış talep (`external_demand.py`) tarihsel videolarda yalnızca `[upload_date - 14d, upload_date - 1d]` penceresini sorgulamalıdır.
4. **Süre ve VTT Hijyeni:** Monoton `log(duration)` özelliği podcast/derleme kanallarında yanılır — daima simetrik Ters-U süre fiziği kullanın. VTT bulunabilirliği (`available` bayrağı) asla sıralama özelliği olarak eklenmemelidir.
5. **Kanıt Şartı:** Her iyileştirme iddiası `uv run yt-sim experiments` (Dev LCO + `p-value < 0.05` permütasyon testi) ve `uv run pytest -v` ile doğrulanmalıdır.

---

## 3. Sık Kullanılan Komutlar

```bash
uv sync --extra dev
uv run pytest -v
uv run yt-sim mine --channel @veritasium --niche science_explainer --max-videos 20
uv run yt-sim backfill-v1
uv run yt-sim heatmap-train
uv run yt-sim experiments
uv run yt-sim train
uv run yt-sim benchmark --pairs 12
uv run yt-sim vlm-judge --title-a "..." --title-b "..." --niche tech_ai
uv run yt-sim calibrate --studio-csv "Table data.csv"
uv run yt-sim serve
```

## 4. Ortam Değişkenleri

- **Hızlı/Offline Test Bayrakları:** `YT_SIM_DISABLE_ONNX=1`, `YT_SIM_DISABLE_OCR=1`, `YT_SIM_DISABLE_NET=1` (birim testlerde `tests/conftest.py` tarafından otomatik set edilir).
- **Opsiyonel Harici Sağlayıcılar:** `GEMINI_API_KEY` / `GOOGLE_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `OLLAMA_HOST`, `YOUTUBE_API_KEY`.

## 5. Sıradaki Öncelikli Ajan Görevleri (Backlog)

1. **Canlı Radar Kanalı Sim-to-Real Döngüsü:** Gerçek bir YouTube kanalından ilk 10–15 videonun resmi Studio `Table data.csv` ve *Test & Compare* verisiyle persona eşiklerini gerçek `Browse CTR` ve `1sn Retention` üzerine kalibre etmek.
2. **Shorts Özel Veri Havuzu:** Mevcut 320 videonun büyük bölümü Long-Form; `/shorts` sekmesinden `Viewed vs. Swiped Away` + loop-dikişli Shorts veri seti toplayıp ayrı Shorts ranker eğitmek.
3. **Batch Vision-Language (VLM) Saliency & İfade Analizi:** Yerel veya bulut VLM ile thumbnail yüz ifadesi / kompozisyon gerilimini doğrudan görsel üzerinden puanlayıp `PairwiseViralityRanker`'a kalibre edilmiş bir sinyal olarak eklemek.
4. **Otonom Üretim Bağlantısı:** `self_play.py` turnuvasının ilk %10 kazanan konseptini doğrudan video üretim boru hattına (senaryo + thumbnail brief + seslendirme) bağlamak.
