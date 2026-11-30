# Folder Model AI — Outer Pin Inspection (CAM-02 RH & CAM-03 LH)

Letakkan file bobot model YOLO hasil training deteksi **Pin Luar** di folder ini:

- `best_outer_pin.pt` *(PyTorch — untuk laptop / training PC)*
- `best_outer_pin.onnx` *(Opsional — ONNX Runtime CUDA)*
- `best_outer_pin.engine` *(Opsional — TensorRT FP16 untuk NVIDIA Jetson Orin Nano)*

## Nama Kelas yang Didukung (`configs/outer_pin_config.json`)
- **Pin Normal (OK):** `outer_pin_ok`, `pin_ok`, `pin_present`, atau `pin`
- **Pin Hilang (NG / MISSING):** `outer_pin_missing`, `pin_missing`, `pin_ng`, atau `missing_pin`

> Selama file model belum tersedia, `OuterPinConveyorInspector` berjalan aman dalam mode **STANDBY** tanpa crash sehingga integrasi multi-kamera, WebSocket, dan Dashboard tetap dapat diuji.
