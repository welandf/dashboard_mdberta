# Dashboard Pengujian mDeBERTa-v3 NER untuk Email Promosi Panjang

## Cara pakai
1. Simpan checkpoint di `mdeberta-v3-email-promo-ner/`, sejajar dengan `app.py`. Folder ini berisi `config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`, dan `labels.json`.
2. Jalankan perintah berikut dari root repositori untuk memasang dependensi.

```bash
pip install -r requirements.txt
```

3. Jalankan dashboard dari folder yang sama.

```bash
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud

1. Jalankan `git lfs install --local` dari repositori Git sebelum commit pertama. Aturan di `.gitattributes` menyimpan `model.safetensors` lewat Git LFS. Setelah clone, jalankan `git lfs pull` jika bobot model belum terunduh.
2. Push repositori ke GitHub. Di Streamlit Community Cloud, pilih repositori dan branch tersebut, lalu isi `app.py` sebagai **Main file path**. Dependensi dibaca dari `requirements.txt`.
3. Aktifkan akses publik melalui **App settings → Sharing**. Buka URL `*.streamlit.app` di jendela incognito dan jalankan satu inferensi dengan email contoh sebelum membagikan tautan.

## Fitur
- Input textarea untuk email promosi panjang.
- Tombol paste dari clipboard browser.
- Sliding-window inference untuk teks panjang.
- Highlight entitas di dalam teks.
- Tabel hasil berisi Start, End, Label, Teks, Score.
- Visualisasi distribusi entitas, confidence score, dan posisi entitas.
- Evaluasi exact-span precision, recall, dan F1 bila tersedia gold annotation JSON.
- Ekspor hasil ke CSV/JSON.

## Catatan
Tombol paste membutuhkan izin clipboard dari browser dan paket `streamlit-js-eval`. Jika tidak berjalan di environment tertentu, gunakan Ctrl+V langsung pada textarea.
