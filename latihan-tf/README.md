# Latihan Klasifikasi Gambar dengan TensorFlow

Latihan klasifikasi gambar **kucing vs anjing** menggunakan TensorFlow/Keras sebagai bagian dari pembelajaran Machine Learning untuk pemula. Notebook membandingkan dua pendekatan:

1. **CNN dari nol** (baseline)
2. **Transfer learning MobileNetV2**, dengan fine-tuning opsional

## Dataset

Dataset yang digunakan adalah **[Cats and Dogs image classification](https://www.kaggle.com/datasets/samuelcortinhas/cats-and-dogs-image-classification)** karya **Samuel Cortinhas** di Kaggle (klasifikasi biner antara kucing dan anjing). Seluruh hak atas dataset ada pada pemiliknya. Repositori ini hanya menggunakannya untuk keperluan belajar. Ketentuan lisensi dapat dilihat di halaman dataset di Kaggle.

Jumlah gambar yang dipakai pada latihan ini:

| Bagian | Kucing | Anjing | Total |
|--------|-------:|-------:|------:|
| Train  | 279    | 278    | 557   |
| Test   | 70     | 70     | 140   |

Data latih dibagi 80% untuk latihan (446 gambar) dan 20% untuk validasi (111 gambar). Hasil pengecekan: tidak ada file rusak, tidak ada gambar duplikat, dan tidak ada gambar yang sama di data latih dan test.

Dataset **tidak disertakan** di repositori ini. Unduh sendiri dari [halaman Kaggle di atas](https://www.kaggle.com/datasets/samuelcortinhas/cats-and-dogs-image-classification), ekstrak, lalu letakkan folder `train/` dan `test/` sejajar dengan notebook:

```
.
├── Latihan_Klasifikasi_Gambar_TensorFlow_v2.ipynb
├── train/
│   ├── cats/
│   └── dogs/
└── test/
    ├── cats/
    └── dogs/
```

## Metode

- **Praproses:** gambar diubah ke 160×160 piksel, label biner (`cats`=0, `dogs`=1).
- **Augmentasi:** flip horizontal, rotasi (0,1), dan zoom (0,1), karena data latih sedikit.
- **CNN dari nol:** 4 blok `Conv2D` + `MaxPooling2D`, `Dropout(0.5)`, `Dense(256)`, dan keluaran sigmoid.
- **MobileNetV2:** bobot pralatihan ImageNet dibekukan, ditambah `GlobalAveragePooling2D`, `Dropout(0.3)`, dan keluaran sigmoid.
- **Fine-tuning:** 30 lapisan terakhir MobileNetV2 ikut dilatih dengan learning rate 1e-5.
- **Optimizer & loss:** Adam, `binary_crossentropy`. `EarlyStopping` memantau `val_accuracy`.

## Hasil

Akurasi pada 140 gambar data test:

| Model | Akurasi test | Gambar benar (dari 140) |
|-------|-------------:|------------------------:|
| CNN dari nol | 59,29% | 83 |
| MobileNetV2 | 92,14% | 129 |
| MobileNetV2 + fine-tuning | 90,71% | 127 |

![Perbandingan akurasi](hasil_perbandingan.png)

Analisis singkat:

- **Transfer learning meningkatkan akurasi sekitar 33 poin persentase.** CNN dari nol hanya sedikit di atas tebakan acak (50%) karena datanya kecil (446 gambar latih) dan modelnya belajar tanpa pengetahuan awal. MobileNetV2 sudah mengenali bentuk, tekstur, dan wajah hewan dari ImageNet, sehingga hanya perlu belajar memisahkan kucing dan anjing.
- **Fine-tuning tidak memberi peningkatan.** Selisih 92,14% dan 90,71% hanya 2 gambar dari 140. Dengan data test sekecil ini, selisih tersebut masih dalam rentang variasi antar-run, jadi belum cukup untuk menyimpulkan bahwa fine-tuning merugikan. Yang bisa disimpulkan, pada dataset ini fine-tuning tidak terbukti lebih baik daripada melatih lapisan akhir saja.
- Angka bisa sedikit berbeda antar-run karena inisialisasi acak dan perbedaan lingkungan.

## Cara menjalankan

1. Pasang Python 3.9 sampai 3.13 (sesuaikan dengan dukungan versi TensorFlow yang terpasang).
2. Buat lingkungan virtual dan pasang kebutuhan:
   ```bash
   python -m venv venv
   venv\Scripts\activate          # Windows
   # source venv/bin/activate     # Mac/Linux
   pip install jupyterlab tensorflow matplotlib pillow numpy
   ```
3. Letakkan folder `train/` dan `test/` di folder yang sama dengan notebook.
4. Jalankan JupyterLab:
   ```bash
   jupyter lab
   ```
5. Buka `Latihan_Klasifikasi_Gambar_TensorFlow_v2.ipynb`, lalu pilih **Run → Run All Cells**.

Pada saat pertama kali menjalankan MobileNetV2, bobot ImageNet diunduh otomatis sehingga perlu koneksi internet. Training berjalan di CPU dan memerlukan beberapa menit.

## Output

Notebook menyimpan dua model ke folder kerja:

- `model_cnn_dari_nol.keras`
- `model_mobilenetv2.keras`

Kedua file ini sudah dimasukkan ke `.gitignore` karena ukurannya besar.

## Teknologi

Python, TensorFlow/Keras, NumPy, Matplotlib, JupyterLab.

## Sitasi dan ucapan terima kasih

- Dataset: Samuel Cortinhas, *Cats and Dogs image classification*, Kaggle. https://www.kaggle.com/datasets/samuelcortinhas/cats-and-dogs-image-classification
- Model pralatihan: MobileNetV2 (bobot ImageNet) dari `keras.applications`.

Terima kasih kepada Samuel Cortinhas yang telah membagikan dataset ini secara terbuka.
