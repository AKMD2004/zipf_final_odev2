# Ödev 2 – Word2Vec Metin Benzerliği (BBC News)

## Gereksinimler
- Python 3.10–3.12
- Paketler: `gensim`, `pandas`, `numpy`, `scikit-learn`, `seaborn`, `matplotlib`

## Kurulum
```bash
pip install gensim pandas numpy scikit-learn seaborn matplotlib
```

## Çalıştırma
1. Bu klasöre gidin:
   ```bash
   cd zipf_final_odev2-main
   ```
2. Gerekli CSV dosyalarının mevcut olduğundan emin olun:
   - `bbc_lemmatized.csv`
   - `bbc_stemmed.csv`
3. Notebook'u çalıştırın:
   ```bash
   jupyter notebook odev2.ipynb
   ```
   veya
   ```bash
   jupyter lab odev2.ipynb
   ```

## Alternatif: Tek komutla rapor üretimi
Proje kökünde (Documents/final) bulunan script tüm modelleri eğitir, sonuçları hesaplar ve `final-odev.docx` raporunu oluşturur:
```bash
python run_odev2_pipeline.py
```

## Çıktılar
- `models/` → 16 Word2Vec model dosyası (`.model`)
- `jaccard_heatmap.png` → 16×16 Jaccard heatmap
- `cosine_comparison.png` → cosine karşılaştırma grafiği (notebook)
- `../final-odev.docx` → teslim raporu 

## Model listesi
8 parametre × 2 veri seti = **16 model**
- CBOW / SkipGram
- window = 2 veya 4
- vector_size = 100 veya 300
- lemmatized ve stemmed

I wanted to upload all the project files (code, models, report) to GitHub, but GitHub didn't accept them because the model files were too large. So, to keep all the files (including code) in one place, I uploaded them to Google Drive. The link is publicly shared and included in the report
For your information, have a good day

https://drive.google.com/drive/folders/1aq7AdtPJqUb_dtQA6LubGazAjSNyRZd7?usp=sharing



