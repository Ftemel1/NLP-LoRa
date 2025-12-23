# NLP-LoRa
1. Özet
Bu çalışmada Qwen2.5-Coder-1.5B-Instruct modeli üzerinde LoRA tabanlı fine-tuning uygulanmıştır. İki farklı eğitim senaryosu karşılaştırılmıştır:
•	deep_instruction: daha “derin/analitik açıklama” odaklı yönergeler
•	diverse_instruction: daha “çeşitli ve geniş kapsamlı” yönergeler
Eğitim sonrası performans; (i) train/validation loss eğrileri, (ii) test loss, (iii) LiveCodeBench Pass@1 metrikleriyle değerlendirilmiştir. Sonuçlar, diverse_instruction senaryosunun benchmark tarafında daha istikrarlı/yüksek performans verebildiğini; deep_instruction’ın ise eğitim kaybını daha agresif düşürse de benchmarkta her zaman aynı ölçüde kazanç sağlamadığını göstermektedir.
 deep_instruction Loss
<img width="516" height="334" alt="image" src="https://github.com/user-attachments/assets/d3073467-9494-41c6-b56e-33380472b35b" />

<img width="1440" height="356" alt="image" src="https://github.com/user-attachments/assets/b07a2e77-5052-4bd7-be0d-e1b79224ea63" />

Gözlem:
•	Training loss düzenli biçimde düşmektedir.
•	Validation loss da düşerek belirli bir noktada plato yapmaktadır.
•	Eğitim sonunda train–val farkı çok büyük açılmıyorsa overfitting sınırlıdır; fark açılıyorsa erken durdurma/regularization tercih edilebilir.
diverse_instruction Loss
<img width="515" height="333" alt="image" src="https://github.com/user-attachments/assets/65d36ba3-1195-4d04-8131-bb0348fa4d48" />
<img width="1442" height="461" alt="image" src="https://github.com/user-attachments/assets/7f72e3f1-6622-4e50-a6bf-f73eec2fbcd0" />

Gözlem:
•	Training loss düşmektedir.
•	Validation loss daha yatay/az değişen bir seyir izlemektedir.
•	Train düşerken val sabit/yükseliyorsa bu, overfitting işareti olabilir. Bu durumda “en iyi checkpoint” seçimi kritik hale gelir (val loss minimum olduğu adım).

 Benchmark Değerlendirmesi (LiveCodeBench)
 
| Model               | Best Checkpoint | Pass@1  | Solved Question |
|---------------------|-----------------|---------|-----------------|
| Base Model          | -               | %17.07  | 8/41            |
| Deep_instruction    | step-846         | %24.39  | 10/41           |
| Diverse_instruction | step-400         | %29.27  | 12/41           |



![1](https://github.com/user-attachments/assets/1a6f58e1-f91f-434e-a479-9ae15bd478ef)

