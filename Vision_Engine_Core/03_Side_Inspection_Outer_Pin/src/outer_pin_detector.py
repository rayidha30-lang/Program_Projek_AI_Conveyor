"""
==============================================================================
OUTER PIN DETECTOR (CAM-02 RH & CAM-03 LH — ROLLER CHAIN OUTER PIN)
Target: AI Slat Rib Conveyor v2
==============================================================================
Deskripsi:
  Detektor khusus Pin Luar pada rantai samping konveyor dengan:
  1. CLAHE Anti-Glare preprocessing (mengurangi silau backlight celah atas slat).
  2. Sweet-Spot Inspection Gate ROI (fokus di zona ketajaman lensa terbaik).
  3. Fokus evaluasi: Pin Hilang (MISSING) menggunakan model YOLO (.pt/.onnx/.engine).
==============================================================================
"""

import json
import os
import cv2
import numpy as np


DEFAULT_OUTER_PIN_CONFIG = {
    "sweet_spot_roi_norm": [0.20, 0.25, 0.80, 0.85],
    "conf_threshold": 0.45,
    "iou_threshold": 0.35,
    "confirm_frames": 4,
    "cooldown_frames": 30,
    "use_clahe_anti_glare": True,
    "clahe_clip_limit": 2.5,
    "clahe_tile_grid": [8, 8],
    "ok_classes": ["outer_pin_ok", "pin_ok", "pin_present", "pin"],
    "missing_classes": ["outer_pin_missing", "pin_missing", "pin_ng", "missing_pin"],
}


class OuterPinDetector:
    """
    Detektor Pin Luar berbasis YOLO dengan fokus deteksi kondisi MISSING.
    """

    def __init__(
        self,
        model_path=None,
        config_path=None,
        device=None,
        infer_fn=None,
    ):
        self.device = device
        self._infer_fn = infer_fn
        self.model = None
        self.model_ready = False

        base_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
        if config_path is None:
            config_path = os.path.join(base_dir, "configs", "outer_pin_config.json")
        self.config_path = config_path
        self.config = dict(DEFAULT_OUTER_PIN_CONFIG)
        self._load_config()

        if model_path is None:
            model_path = os.environ.get("MODEL_OUTER_PIN_PATH") or os.path.join(
                base_dir, "models", "best_outer_pin.pt"
            )
        self.model_path = model_path

        grid = self.config.get("clahe_tile_grid", [8, 8])
        self._clahe = cv2.createCLAHE(
            clipLimit=float(self.config.get("clahe_clip_limit", 2.5)),
            tileGridSize=(int(grid[0]), int(grid[1])),
        )

        if self._infer_fn is not None:
            self.model_ready = True
        else:
            self._load_model()

    def _load_config(self):
        if self.config_path and os.path.exists(self.config_path):
            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    self.config.update(loaded)
            except Exception as e:
                print(f"[OuterPinDetector WARN] Gagal membaca config {self.config_path}: {e}")

    def _load_model(self):
        if not self.model_path or not os.path.exists(self.model_path):
            print(
                f"[OuterPinDetector] Model belum ditemukan di '{self.model_path}'. "
                "Berjalan dalam mode STANDBY sampai bobot training Pin Luar tersedia."
            )
            self.model_ready = False
            return

        actual_path = self.model_path
        stem = os.path.splitext(self.model_path)[0]
        if str(self.device).lower() != "cpu":
            for ext in (".engine", ".onnx"):
                cand = stem + ext
                if os.path.exists(cand):
                    actual_path = cand
                    break

        try:
            from ultralytics import YOLO

            is_exported = str(actual_path).endswith((".engine", ".onnx"))
            self.model = YOLO(actual_path, task="detect") if is_exported else YOLO(actual_path)
            self.model_ready = True
            print(f"[OuterPinDetector] Model siap: {os.path.basename(actual_path)}")
        except Exception as e:
            print(f"[OuterPinDetector WARN] Gagal memuat model '{actual_path}': {e}")
            self.model_ready = False

    def get_sweet_spot_roi(self, frame_shape):
        h, w = int(frame_shape[0]), int(frame_shape[1])
        r = self.config.get("sweet_spot_roi_norm", [0.20, 0.25, 0.80, 0.85])
        x1 = max(0, min(w - 1, int(round(float(r[0]) * w))))
        y1 = max(0, min(h - 1, int(round(float(r[1]) * h))))
        x2 = max(x1 + 1, min(w, int(round(float(r[2]) * w))))
        y2 = max(y1 + 1, min(h, int(round(float(r[3]) * h))))
        return (x1, y1, x2, y2)

    def preprocess_anti_glare(self, crop):
        """Terapkan CLAHE pada channel L (LAB) untuk menekan silau backlight celah slat."""
        if not self.config.get("use_clahe_anti_glare", True):
            return crop
        if crop is None or crop.size == 0 or crop.ndim != 3:
            return crop
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_eq = self._clahe.apply(l_ch)
        merged = cv2.merge((l_eq, a_ch, b_ch))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    def detect_in_roi(self, frame):
        """
        Jalankan deteksi pada Sweet-Spot ROI dan kembalikan dict hasil deteksi.
        """
        roi = self.get_sweet_spot_roi(frame.shape)
        x1, y1, x2, y2 = roi
        crop = frame[y1:y2, x1:x2]

        if not self.model_ready:
            return {
                "ready": False,
                "roi": roi,
                "ok_detections": [],
                "missing_detections": [],
                "all_detections": [],
            }

        prep_crop = self.preprocess_anti_glare(crop)
        raw_dets = self._run_inference(prep_crop)

        ok_cls = {c.lower() for c in self.config.get("ok_classes", [])}
        missing_cls = {c.lower() for c in self.config.get("missing_classes", [])}

        ok_dets = []
        missing_dets = []
        all_dets = []

        for d in raw_dets:
            lbl = str(d.get("label", "")).strip().lower()
            conf = float(d.get("conf", 0.0))
            bx1, by1, bx2, by2 = d["box"]
            enriched = {
                "label": lbl,
                "conf": conf,
                "box": (bx1, by1, bx2, by2),
                "frame_box": (bx1 + x1, by1 + y1, bx2 + x1, by2 + y1),
            }
            all_dets.append(enriched)
            if lbl in missing_cls:
                missing_dets.append(enriched)
            elif lbl in ok_cls:
                ok_dets.append(enriched)

        return {
            "ready": True,
            "roi": roi,
            "ok_detections": ok_dets,
            "missing_detections": missing_dets,
            "all_detections": all_dets,
        }

    def _run_inference(self, crop):
        if self._infer_fn is not None:
            return list(self._infer_fn(crop) or [])

        if self.model is None or crop is None or crop.size == 0:
            return []

        conf = float(self.config.get("conf_threshold", 0.45))
        iou = float(self.config.get("iou_threshold", 0.35))
        kwargs = {"conf": conf, "iou": iou, "verbose": False}
        if self.device is not None:
            kwargs["device"] = self.device

        results = self.model.predict(crop, **kwargs)
        dets = []
        if not results:
            return dets

        res0 = results[0]
        names = getattr(res0, "names", None) or getattr(self.model, "names", {}) or {}
        boxes = getattr(res0, "boxes", None)
        if boxes is None:
            return dets

        for box in boxes:
            cls_id = int(box.cls[0].item()) if hasattr(box.cls[0], "item") else int(box.cls[0])
            score = float(box.conf[0].item()) if hasattr(box.conf[0], "item") else float(box.conf[0])
            xyxy = box.xyxy[0].tolist()
            label = str(names.get(cls_id, cls_id)).strip().lower()
            dets.append(
                {
                    "label": label,
                    "conf": score,
                    "box": (int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])),
                }
            )
        return dets
