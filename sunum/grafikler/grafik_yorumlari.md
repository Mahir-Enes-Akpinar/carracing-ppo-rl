```markdown
# Grafik Yorumları

## 00_checkpoint_selection_curve.png

**Gözlem:** Bu grafik, eğitim sırasında kaydedilen PPO checkpointlerinin kısa deterministic evaluation sonuçlarını göstermektedir. Performansın episode sayısı arttıkça doğrusal biçimde yükselmediği, bazı checkpointlerde belirgin artış ve düşüşler olduğu görülmektedir.

**Karşılaştırma:** Yaklaşık 550--600. episode civarındaki checkpointler en yüksek mean evaluation reward değerlerine ulaşmıştır. Buna karşılık 250. ve 450. episode civarındaki checkpointlerde performans daha düşük kalmıştır.

**Açıklama:** Pekiştirmeli öğrenmede son checkpoint her zaman en iyi checkpoint olmayabilir. Eğitim ilerledikçe politika bazı dönemlerde iyileşirken, bazı dönemlerde value function hataları, keşif davranışı veya yüksek varyans nedeniyle performans düşebilir.

**Sonuç:** Final model seçiminde yalnızca son episode modeli kullanılmamalı; deterministic evaluation sonucunda daha yüksek performans gösteren checkpoint dikkate alınmalıdır.

---

## 01_learning_curve.png

**Gözlem:** PPO eğitimi episode return üzerinden izlenmiştir. Hareketli ortalama kısa vadeli dalgalanmaları azaltarak genel öğrenme eğilimini daha görünür hale getirmiştir. Eğitim başlangıcında reward değerleri düşük seviyedeyken, ilerleyen episode'larda belirgin bir artış görülmektedir.

**Karşılaştırma:** Seed ortalaması ve standart sapma bandı PPO'nun ortalama performansını ve seed duyarlılığını birlikte göstermektedir. Gölgeli alanın geniş olması, farklı seedlerde performansın ciddi biçimde değişebildiğini göstermektedir.

**Açıklama:** CarRacing-v3 görüntü tabanlı ve sürekli aksiyonlu bir ortam olduğu için keşif davranışı, pist farklılıkları ve politika güncellemeleri episode getirilerinde yüksek varyans oluşturabilir. Grafikte ilerleyen episode'larda yaşanan düşüş, son modelin her zaman en iyi model olmayabileceğini desteklemektedir.

**Sonuç:** Nihai yorum tek bir episode veya tek bir seed üzerinden değil, 4 seed ortalaması, standart sapma bandı ve checkpoint evaluation sonuçları birlikte dikkate alınarak yapılmalıdır.

---

## 02_eval_curve.png

**Gözlem:** Deterministic evaluation eğrisi, eğitim sırasındaki keşif davranışından ayrılmış PPO politika performansını göstermektedir. Ortalama evaluation reward genel olarak pozitif bölgede ve random baseline seviyesinin oldukça üzerindedir.

**Karşılaştırma:** Eğitim eğrisinde yüksek dalgalanma görülmesine rağmen deterministic evaluation eğrisi daha dengeli bir performans göstermektedir. Bunun nedeni evaluation sırasında stochastic keşif davranışının kapatılmasıdır.

**Açıklama:** PPO eğitim sırasında stochastic policy ile aksiyon seçerken, evaluation aşamasında öğrenilen politika deterministic biçimde test edilir. Bu yüzden evaluation grafiği, politikanın gerçek test performansını eğitim reward eğrisinden daha güvenilir biçimde gösterir.

**Sonuç:** Raporun performans iddiası yalnızca eğitim eğrisine değil, deterministic evaluation sonuçlarına dayandırılmalıdır.

---

## 03_loss_curve.png

**Gözlem:** Loss grafiği TensorBoard'da bulunan PPO metriklerini eğitim adımına göre göstermektedir. Grafikte `entropy_loss`, `loss`, `policy_gradient_loss` ve `value_loss` değerleri yer almaktadır.

**Karşılaştırma:** Policy gradient loss küçük değerlere yakın seyrederken, value loss daha belirgin dalgalanmalar göstermektedir. Entropy loss ise politikanın aksiyon dağılımındaki belirsizlikle ilişkilidir.

**Açıklama:** Pekiştirmeli öğrenmede loss değerleri supervised learning problemlerindeki gibi tek başına başarı göstergesi değildir. Düşük loss her zaman yüksek episode return anlamına gelmez; çünkü policy güncellemesi, advantage tahmini, value function öğrenimi ve entropy etkisi birlikte çalışır.

**Sonuç:** Loss grafiği PPO optimizasyon sürecini izlemek için yardımcı metrik olarak kullanılmalıdır. Nihai başarı yorumu episode return, deterministic evaluation ve baseline karşılaştırmasıyla birlikte yapılmalıdır.

---

## 04_hyperparameter_sensitivity.png

**Gözlem:** PPO için `gamma` ve `clip_range` parametreleri tek seed üzerinde incelenmiştir. Gamma deneylerinde en yüksek mean evaluation reward değeri `gamma=0.95` için elde edilmiştir. Clip range deneylerinde ise `clip_range=0.20`, `0.05` değerine çok yakın fakat biraz daha yüksek performans üretmiştir; `0.40` değeri belirgin şekilde düşük kalmıştır.

**Karşılaştırma:** `gamma=0.85` düşük performans üretirken, `gamma=0.95` en iyi sonucu vermiştir. `gamma=0.99` ise daha uzun vadeli ödülleri daha fazla önemsemesine rağmen bu kısa eğitim koşulunda `gamma=0.95` kadar başarılı olmamıştır.

**Açıklama:** Gamma uzun vadeli ödül etkisini belirler. CarRacing-v3 ortamında her frame için zaman cezası olduğu için ajan yalnızca uzun vadeli ödüle değil, kısa ve orta vadeli pist takibine de dengeli biçimde odaklanmalıdır. Clip range ise PPO güncelleme büyüklüğünü etkiler; çok yüksek değerler politika güncellemesini fazla agresif hale getirerek kararsızlığa neden olabilir.

**Sonuç:** Sensitivity deneyleri nihai performans iddiası olarak değil, final PPO konfigürasyonunu seçmek için yardımcı analiz olarak yorumlanmıştır. Bu sonuçlara göre final eğitimde `gamma=0.95` ve `clip_range=0.20` kullanılmıştır.

---

## 05_baseline_comparison.png

**Gözlem:** Random policy baseline ile eğitilmiş PPO ajanı aynı evaluation reward ölçeğinde karşılaştırılmıştır. Random policy negatif ortalama reward üretirken, PPO ajanı belirgin şekilde pozitif ortalama reward elde etmiştir.

**Karşılaştırma:** PPO ajanı random baseline'ı açık biçimde geçmiştir. Bu fark, öğrenilen politikanın yalnızca ortam şansından kaynaklanmadığını ve rastgele aksiyon seçimine göre anlamlı bir avantaj sağladığını göstermektedir.

**Açıklama:** CarRacing-v3'te sürekli kontrol, görsel gözlem ve gecikmeli ödül yapısı rastgele aksiyonlarla tutarlı pist takibini zorlaştırır. Random policy direksiyon, gaz ve fren değerlerini rastgele seçtiği için araç çoğu durumda pist üzerinde kararlı ilerleyemez. PPO ise eğitim sonunda görüntülerden daha uygun aksiyonlar üretmeyi öğrenmiştir.

**Sonuç:** Baseline grafiği, PPO ajanının pratik faydasını gösteren ana kontrol deneyidir. PPO'nun random baseline'a göre yüksek performans göstermesi, ajanın anlamlı bir sürüş politikası öğrendiğini desteklemektedir.
```
