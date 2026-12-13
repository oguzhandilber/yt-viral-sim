# yt-viral-sim

Eğitilebilir **YouTube Viralite Simülasyon Motoru**, **Feed-Context Arena (400ms & 200ms Blink-Test)**, **Zaman Serisi Retention Tehlike Analizörü**, **Adversarial Self-Play Turnuvası** ve **Çoklu Kanal Multi-Armed Bandit Portföy Stüdyosu**.

## Mimari Özet

- **Sıfır Videoyla Cold-Start Eğitim (`miner` + `outlier`):** Hedef nişlerdeki gerçek YouTube kanallarından `yt-dlp` ile video/thumbnail verisi çeker, kanal büyüklüğü yanlılığını (`channel-size confounding`) ortadan kaldırmak için kanal-içi `Outlier_Score = views / median` ve **Counterfactual Çiftler** üretir.
- **Multimodal CV + NLP Pairwise Ranker (`features` + `models`):** `Pillow + NumPy + SciPy` tabanlı **Spectral Residual Saliency (200ms Blink-Test)**, renk/kontrast/entropi/metin-bölgesi çıkarımı ve Türkçe+İngilizce NLP sinyalleriyle **Bradley-Terry L2 Logistic + Gradient Boosted Pairwise Ensemble** eğitir.
- **Goodhart & Trend Bozunumu Savunması:** İzleme sonrası pişmanlık cezası (`R_regret`), son 30 günün klon paketlerini cezalandıran `crowding_index` ve üstel zaman bozunumu içerir.
- **Feed-Context Arena & Retention Hazard (`simulator`):** Thumbnail + başlığı 11 gerçek rakibin yanında Latin-kare permütasyonlu 12'li akışta 4 heterojen izleyici personasına (NicheExpert, LateNightScroller, SkepticalNonSub, BingeWatcher) karşı simüle eder; senaryoyu saniye saniye tehlike eğrisi ve *"0:18'de neden kapattım?"* çıkış mülakatlarıyla denetler.
- **Sim-to-Real Kalibrasyon:** YouTube Studio CSV ve native *Test & Compare* A/B sonuçlarını içeri alarak persona eşiklerini kalibre eder ve ödül modelini günceller.
- **Çoklu Kanal MAB Portföyü & Politika Koruması (`portfolio`):** Thompson Sampling + CUSUM kayma dedektörü, Shorts Radar vs. Long-Form Varlık kanalı izolasyonu, Kill-Gate kararları, RPM × Viralite Pareto analizi ve AdSense Blast-Radius koruması.

## Kurulum & Çalıştırma

```bash
uv sync --extra dev
uv run yt-sim serve
```

Tarayıcıda `http://127.0.0.1:8765` adresini açın.
