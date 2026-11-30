# Panduan Setup Flow Node-RED -> Grup Telegram (v2)

Flow baru [telegram_notification_flow.json](telegram_notification_flow.json) dirancang **terpisah 100%** dari flow MS Teams lama (`teams_notification_flow.json`) dan **tidak membutuhkan install palette tambahan** (murni memakai node bawaan Node-RED).

- Endpoint MS Teams lama (v1): `POST http://127.0.0.1:1880/ai-inspection` *(tetap utuh)*
- Endpoint Telegram baru (v2): `POST http://127.0.0.1:1880/ai-inspection-v2`

---

## 1. Membuat Bot Telegram (`@BotFather`)
1. Buka Telegram, cari **`@BotFather`**.
2. Kirim perintah `/newbot`, lalu masukkan nama bot (mis. `AI Conveyor Alert Bot`) dan username berakhiran `bot` (mis. `ai_conveyor_slat_bot`).
3. Simpan **HTTP API Token** yang diberikan (format: `123456789:ABCdef...`).

## 2. Membuat Grup Telegram & Mendapatkan `chat_id` Grup
1. Buat Grup Telegram baru (mis. `AI Conveyor Maintenance Alert`) dan masukkan anggota tim maintenance/leader.
2. Tambahkan Bot yang baru dibuat ke dalam grup tersebut.
3. Kirim 1 pesan apa saja di dalam grup (mis. `halo bot`).
4. Buka browser dan akses URL berikut (ganti `<TOKEN>` dengan token bot Anda):
   ```text
   https://api.telegram.org/bot<TOKEN>/getUpdates
   ```
5. Cari bagian `"chat":{"id":-100xxxxxxxxxx,"title":"AI Conveyor Maintenance Alert",...}`. Nilai negatif tersebut (contoh `-1001234567890` atau `-4123456789`) adalah **`TELEGRAM_CHAT_ID`** grup Anda.

## 3. Import Flow Baru ke Node-RED (Tanpa Mengganggu Flow MS Teams)
1. Buka editor Node-RED (`http://127.0.0.1:1880`).
2. Klik menu pojok kanan atas -> **Import** -> pilih file `Documentation/telegram_notification_flow.json` -> pilih **"new flow"** -> klik **Import**.
3. Akan muncul tab baru **`AI Conveyor v2 -> Telegram Group`** berdampingan dengan tab MS Teams lama.
4. **Klik ganda (double-click)** nama tab `AI Conveyor v2 -> Telegram Group` -> buka tab **Env** -> isi:
   - `TELEGRAM_BOT_TOKEN` = token dari `@BotFather`
   - `TELEGRAM_CHAT_ID` = ID grup (angka negatif)
   - `DASHBOARD_BASE_URL` = alamat Web Dashboard (mis. `http://192.168.1.50:5173` saat di jaringan pabrik, atau `http://localhost:5173` saat tes lokal)
5. Klik **Done** -> klik **Deploy**.

> **Catatan tentang tombol Dashboard:** Telegram Bot API menolak URL `localhost` di dalam inline button. Flow ini otomatis menyertakan URL sebagai teks saat `DASHBOARD_BASE_URL` berupa `localhost`, dan otomatis memunculkan tombol klik **`🔍 Buka Tiket & Tindak Lanjuti di Dashboard`** saat menggunakan IP LAN / domain pabrik.

## 4. Uji Coba Cepat
- **Tes 1 (Dari dalam Node-RED):** Klik tombol kotak di sebelah kiri node **`Test Simulasi NG v2`**. Pesan simulasi Bolt LH + Pin Luar RH akan langsung masuk ke Grup Telegram.
- **Tes 2 (Dari Python `Program_v2`):**
  ```powershell
  python teams_notifier.py --url http://127.0.0.1:1880/ai-inspection-v2 --scenario bolt-cam01
  python teams_notifier.py --url http://127.0.0.1:1880/ai-inspection-v2 --scenario outer-pin
  ```
- Jika field `annotated_image_path` valid dan dapat dibaca Node-RED, foto bukti NG akan otomatis terkirim via `sendPhoto`. Jika file belum ada/tidak terbaca, flow otomatis fallback ke `sendMessage` (teks) sehingga alert tidak pernah hilang.
