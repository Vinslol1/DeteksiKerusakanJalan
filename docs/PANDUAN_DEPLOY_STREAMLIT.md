# Panduan deploy demo Streamlit

1. Buka `03_Source_Code/notebooks/04_demo_streamlit.ipynb` di Google Colab (runtime CPU cukup).
2. Isi `GITHUB_USER` (nama akun GitHub) dan `REPO` di sel pertama, lalu pilih **Runtime → Run all**.
3. Notebook membuat `MyDrive/CV_RoadDamage/06_Demo/streamlit_repo/` (berisi `best.onnx`) dan `streamlit_repo_tanpa_model.zip` (kode saja).

## Deploy (semua lewat browser)

**A. Buat repo GitHub (Public)**
1. github.com → **New repository** → nama persis sama dengan `REPO` → pilih **Public** → Create.
2. Ekstrak `streamlit_repo_tanpa_model.zip` di komputer, lalu di halaman repo klik **Add file → Upload files** dan seret **semua isinya** (`app.py`, `detector.py`, `requirements.txt`, `demo_config.json`, `README.md`, folder `examples/`) → **Commit changes**.
   `best.onnx` (±38 MB) **tidak** diunggah di sini karena unggahan web GitHub dibatasi 25 MB per file.

**B. Unggah model sebagai Release**
3. Di repo: **Releases → Create a new release** → tag persis sama dengan `RELEASE_TAG` (mis. `v1.0`) → seret `best.onnx` dari `MyDrive/CV_RoadDamage/06_Demo/streamlit_repo/` ke kotak lampiran → **Publish release**.
4. Pastikan alamat aset sama dengan `model_url` yang dicetak di atas (klik kanan `best.onnx` di halaman release → Copy link). Aplikasi mengunduh model dari alamat ini saat pertama kali dijalankan.

**C. Deploy di Streamlit Community Cloud**
5. Buka **share.streamlit.io** → login dengan akun GitHub → **Create app → Deploy a public app from GitHub**.
6. Repository: `GITHUB_USER/REPO`, Branch: `main`, Main file path: `app.py`. Di **Advanced settings** pilih Python **3.12**. Klik **Deploy**.
7. Tunggu instalasi (±1–3 menit). Setelah aplikasi tampil, pilih contoh gambar untuk mencoba, lalu salin URL `https://<nama>.streamlit.app` ke Bab V 5.3, tabel identitas, artikel, dan slide 12/15.

**Jika error:** buka **Manage app → Logs**. `HTTP Error 404` saat memuat model berarti tag Release atau nama file berbeda dari `model_url`; ubah `demo_config.json` di GitHub (ikon pensil) lalu **Reboot app**. Aplikasi gratis akan *sleep* bila tidak dipakai beberapa hari; klik tombol bangunkan saat membukanya.
