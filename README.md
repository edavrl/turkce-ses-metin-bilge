# FLEURS Türkçe Verisi Üzerinde Ses-Metin Araması

## Bilge Embedding Değerlendirmesi

## Proje Özeti

Bu projede, Türkçe konuşma kayıtları ile transkriptlerini eşleştirme görevinde Bilge Embedding-1B'nin metin encoder'ı olarak kullanımı değerlendirildi.

Referans sistem olarak `google/embeddinggemma-2` kullanıldı. Model, metin ve ses girdilerini ayrı encoder'larla ortak 768 boyutlu embedding uzayında temsil ediyor. Bu sayede metin ve ses vektörleri cosine benzerliğiyle doğrudan karşılaştırılabiliyor.

Bilge Embedding-1B metinleri 2048 boyutlu vektörlere dönüştürdü. Bilge metin vektörleri ile referans modelin ses vektörleri farklı boyutlarda ve farklı embedding uzaylarında olduğundan doğrudan karşılaştırılamadı. FLEURS train bölümündeki eşleşmiş çiftlerden Ridge adlı doğrusal dönüşüm öğrenilerek Bilge vektörleri referans ses uzayına taşındı.

## Araştırma Sorusu

Referans sistemin metin encoder'ı Bilge Embedding-1B ile değiştirildiğinde ve metin vektörleri referans ses uzayına eşlendiğinde Türkçe konuşma-metin arama başarısı nasıl değişir?

Deney ses ve metin aramasıyla sınırlıdır. Video değerlendirmesi yapılmamıştır.

## Veri Kümesi

FLEURS Türkçe (`tr_tr`) ses-transkript eşleşmeleri kullanıldı.

| Bölüm | Çift sayısı | Kullanım |
|---|---:|---|
| Train | 2526 | Ridge uzay eşlemesini öğrenme |
| Validation | 338 | Ridge `alpha` ayarını seçme |
| Test | 743 | Nihai değerlendirme |

Referans ve Bilge koşullarının nihai değerlendirmesinde aynı 743 test çifti kullanıldı.

## Sistemler

### Referans: EmbeddingGemma 2

`google/embeddinggemma-2` metin ve ses için ayrı encoder'lar kullanır. İki encoder da ortak 768 boyutlu embedding uzayında çıktı üretir. Her transkript ve ses kaydı vektörleştirildi; eşleşmeler cosine benzerliğine göre sıralandı.

### Bilge: Bilge Embedding-1B + Ridge

`BILGEM-AI/Bilge-embedding-1B` metin encoder'ı olarak kullanıldı. Model metinleri 2048 boyutlu vektörlere dönüştürdü. Bu vektörleri EmbeddingGemma 2'nin 768 boyutlu ses vektörleriyle karşılaştırabilmek için FLEURS train çiftlerinde Ridge dönüşümü öğrenildi.

Ridge dönüşümünde `alpha` için `0.01`, `0.1`, `1`, `10` ve `100` değerleri denendi. Validation bölümünde metinden sese MRR'yi en yüksek yapan `alpha=0.1` seçildi. Nihai dönüşüm train verisinde eğitildi ve 743 test metnine uygulandı. Test bölümü dönüşümü öğrenmek veya ayar seçmek için kullanılmadı.

Bilge'nin ses encoder'ı olmadığı için ses tarafında referans EmbeddingGemma 2'nin önceden üretilmiş ses vektörleri kullanıldı. Dolayısıyla Bilge koşulu, doğrudan bir metin encoder değişiminden ziyade Bilge metin encoder'ı ve öğrenilmiş uzay eşlemesinden oluşur.

## Vektörleştirme ve Benzerlik

Encoder'lar metin veya ses girdilerini sayısal embedding vektörlerine dönüştürür. Referans model metin ve sesi 768 boyutlu, Bilge metni 2048 boyutlu vektörlerle temsil etti.

Benzerlik cosine benzerliğiyle ölçüldü:

\[
\operatorname{cosine}(x,y)=
\frac{x \cdot y}{\|x\|\,\|y\|}
\]

Embedding'ler normalize edildi. Bilge dönüşümünün testte ürettiği metin vektörleri de cosine benzerliği hesaplanmadan önce yeniden normalize edildi.

EmbeddingGemma 2 metin girdilerinde `SearchQuery`, Bilge'de `query` promptu kullanıldı. Ses girdilerine prompt eklenmedi. Deney Google Colab T4 GPU üzerinde yürütüldü; EmbeddingGemma 2 BF16 ile çalıştırıldı.

## Metrikler

- **Recall@1:** Doğru eşleşmenin ilk sırada bulunma oranı.
- **Recall@5:** Doğru eşleşmenin ilk beş sonuç içinde bulunma oranı.
- **Recall@10:** Doğru eşleşmenin ilk on sonuç içinde bulunma oranı.
- **MRR:** Doğru eşleşmenin sıralamadaki yerini ölçer.

Her sorgu için tek bir doğru eşleşme bulunduğundan top-1 doğruluk, Recall@1 ve micro Precision@1/micro-F1@1 aynı sayısal değeri verir.

## Sonuçlar

Aşağıdaki sonuçlar aynı 743 FLEURS Türkçe test çifti üzerinde ölçülmüştür.

| Yön ve metrik | EmbeddingGemma 2 | Bilge + Ridge |
|---|---:|---:|
| Metinden sese Recall@1 | %44,28 | %38,90 |
| Metinden sese Recall@5 | %99,46 | %90,98 |
| Metinden sese Recall@10 | %100,00 | %95,42 |
| Metinden sese MRR | 0,687 | 0,619 |
| Sesten metne Recall@1 | %41,72 | %40,51 |
| Sesten metne Recall@5 | %99,87 | %98,12 |
| Sesten metne Recall@10 | %100,00 | %99,33 |
| Sesten metne MRR | 0,676 | 0,657 |

Bilge + Ridge koşulunun Recall@1 değeri referanstan metinden sese yönde 5,38 yüzde puan, sesten metne yönde 1,21 yüzde puan düşüktür. MRR de iki yönde referans koşulunda daha yüksektir. Bu sonuç, Bilge metin vektörlerinin öğrenilmiş Ridge dönüşümüyle referans ses uzayında kullanıldığı deney düzeni için geçerlidir.

## Yayımlanmış Sonuçla İlişkisi

Magibu'nun `embeddingmagibu2` model kartında `google/embeddinggemma-2` teacher modeli için FLEURS Türkçe'de 500 çift üzerinden metinden sese Recall@1 %56,8, sesten metne Recall@1 %56,6 raporlanmıştır.

Bu proje 743 test çiftiyle yeniden ölçüm yaptığı için 500 çiftlik yayımlanmış değerler ile proje ölçümleri aynı test kümesinde alınmış skorlar değildir. Bu nedenle yayımlanmış sonuç, kendi yeniden ölçümümüzden ayrı tutulmuştur. Bilge ile adil karşılaştırma, aynı 743 test çifti üzerinde aldığımız EmbeddingGemma 2 ve Bilge + Ridge sonuçları arasındadır.

## Sınırlılıklar

- Bilge metin embedding'leri ses uzayında doğrudan kullanılmadı; train verisiyle öğrenilmiş Ridge dönüşümü uygulandı.
- `alpha=0.1` validation bölümünde seçildi; nihai değerlendirme test bölümünde yapıldı.
- Yayımlanmış 500 çiftlik sonuçlarla bu projedeki 743 çiftlik sonuçları farklı örnek kümelerine dayanıyor.
- Deney FLEURS Türkçe ses-transkript eşleşmeleriyle sınırlı; video değerlendirilmedi.

## Kaynaklar

1. Conneau, A. ve diğerleri. “FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech.” [arXiv](https://arxiv.org/abs/2205.12446)
2. Google. “EmbeddingGemma 2: The Developer Guide.” [Google Developers](https://developers.googleblog.com/en/embeddinggemma-2-the-developer-guide/)
3. Google. [FLEURS veri kümesi](https://huggingface.co/datasets/google/fleurs)
4. Magibu AI Research. [embeddingmagibu2 model kartı ve FLEURS sonuçları](https://huggingface.co/magibu/embeddingmagibu2)
5. TÜBİTAK BİLGEM. [Bilge Embedding-1B model kartı](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B)
