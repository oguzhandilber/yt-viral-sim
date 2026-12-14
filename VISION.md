# VISION.md — `yt-viral-sim` Misyonu ve Bilimsel Felsefesi

## Projenin Amacı (Neden Var?)

**`yt-viral-sim`**, çoklu YouTube kanalı kurmak ve büyütmek isteyen üreticiler için geliştirilmiş, **gerçek dünya telemetrisinden öğrenen, kendi kendini kalibre eden bir viralite simülasyonu ve kanal portföyü motorudur**.

Sıradan yapay zekâ araçları *"Bu başlığa 1–10 arası puan ver"* sorusuna bağlamdan kopuk, pohpohlayıcı ve her şeye 7/10 veren yanıtlar üretir. **`yt-viral-sim`** bunun yerine şu 5 bilimsel ilkeye dayanır:

1. **Feed-Context Arena (Boşlukta Değil, Rekabet İçinde Simülasyon):** Bir başlık ve thumbnail asla tek başına ölçülmez; aynı nişteki 11 gerçek rakip videonun yanına konur, **200ms Mobil Göz-Takip Saliency (Blink-Test)** ve **400ms Rekabetçi Softmax** altında test edilir.
2. **Counterfactual Kanal-İçi Eğitim (Sıfır Videoyla Cold-Start):** Kanal büyüklüğü yanlılığını (`channel-size confounding`) çözmek için mutlak izlenmeler değil, **aynı kanalın kendi medyanına göre patlamış (`>= 1.5x`) ve sönük kalmış (`<= 0.85x`) aynı formatlı video çiftleri** kullanılır.
3. **Gerçek Çok Modlu Sinyaller (Gören, Okuyan, Dış Talebi Bilen Mimari):**
   - **Thumbnail OCR (`RapidOCR`):** Görseldeki yazıyı gerçekten okuyup başlıkla arasındaki **tekrar etmeyen bilgi kazancını** ölçer.
   - **Dış Talep & Trend Katmanı:** Tarih-sızıntısız Wikipedia talep/trend sıçraması + canlı YouTube Autocomplete ile *"paketleme iyi ama konu ölü mü?"* ayrımını yapar.
   - **Gerçek YouTube `heatmap` Retention Modeli:** İzleyicilerin gerçek videolarda en çok tekrar izlediği/tutunduğu 100 dilimli crowd-heatmap eğrileri üzerinde gözetimli model eğitir.
   - **Pozisyon-Takaslı VLM/LLM Hakemi:** İki varyantı `(A vs B)` ve `(B vs A)` sıralarında yarıştırarak konum yanlılığını sıfırlar.
4. **Sıfır-Overfitting ve Dürüst Güven Katmanı:** Tüm modeller ayrık zaman dilimlerinde, **görülmemiş kanallar (Leave-Channel-Out)** üzerinde ve **5 kilitli test kanalında** permütasyon testi (`p-value`) ile sınanır. Emin olunamayan dış gündem vakalarında sistem uydurma kesinlik yerine **`Belirsiz / Dış Gündem Bağımlı`** bayrağı kaldırır.
5. **Radar Kanalları vs. Varlık Kanalları & Sim-to-Real Çarkı:** Shorts testleri Long-Form kitle grafiğini kirletmemek için izole Radar kanallarında yapılır; Multi-Armed Bandit (`%70 Exploit / %20 Mutate / %10 Explore`) kapasiteyi yönetir ve gerçek YouTube Studio `Browse CTR` + `1sn Retention` + `Test & Compare` sonuçları geldikçe sistem kendi personalarını kalibre eder.

---

## Kuzey Yıldızı (v2 Hedefi)

- Her hafta niş radarlarından otomatik 20 konsept üretip 1000 sentetik rollout ve VLM hakemliğinde yalnızca üst %10'u prodüksiyona sokmak;
- Canlı Radar kanallarından akan gerçek Studio `CTR / AVD / Viewer Satisfaction` sinyalleriyle kapalı döngü **Sim-to-Real** öğrenimini otomatikleştirmek.
