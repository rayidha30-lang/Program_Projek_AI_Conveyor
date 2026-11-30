"""
==============================================================================
TOP BOLT MISSING DETECTOR (CAM-01 OVERHEAD — DUAL-ZONE LH & RH ROI CROP)
Target: AI Slat Rib Conveyor v2
==============================================================================
Deskripsi:
  Mendeteksi kondisi Bolt Missing (hilang saja) pada posisi kamera CAM-01
  eksisting dengan memotong 2 zona resolusi asli (LH Kiri & RH Kanan) agar
  kepala baut kecil tidak terdistorsi downscale full-frame dan tetap ringan
  untuk NVIDIA Jetson Orin Nano.
==============================================================================
"""

import json
import os
import cv2
import numpy as np


DEFAULT_TOP_BOLT_CONFIG = {
    "lh_roi_norm": [0.06, 0.50, 0.24, 0.80],
    "rh_roi_norm": [0.76, 0.50, 0.94, 0.80],
    "conf_threshold": 0.45,
    "iou_threshold": 0.35,
    "confirm_frames": 3,
    "cooldown_frames": 25,
    "expected_bolts_per_side": 1,
    "present_classes": ["bolt_ok", "bolt_present", "bolt"],
    "missing_classes": ["bolt_missing", "bolt_ng", "missing_bolt"],
}


class TopBoltDetector:
    """
    Detektor Bolt Missing (LH & RH) untuk CAM-01 Overhead berbasis Dual-Zone ROI Crop.
    """

    def __init__(
        self,
        model_path=None,
        config_path=None,
        enabled=False,
        device=None,
        infer_fn=None,
    ):
        self.enabled = bool(enabled)
        self.device = device
        self._infer_fn = infer_fn
        self.model = None
        self.model_ready = False

        base_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
        if config_path is None:
            config_path = os.path.join(base_dir, "configs", "top_bolt_roi_config.json")
        self.config_path = config_path
        self.config = dict(DEFAULT_TOP_BOLT_CONFIG)
        self._load_config()

        if model_path is None:
            model_path = os.environ.get("MODEL_TOP_BOLT_PATH") or os.path.join(
                base_dir, "models", "best_top_bolt.pt"
            )
        self.model_path = model_path

        # Temporal confirmation state per side (anti false-alarm 1 frame blur)
        self._lh_missing_streak = 0
        self._rh_missing_streak = 0
        self._lh_cooldown = 0
        self._rh_cooldown = 0

        if self._infer_fn is not None:
            self.model_ready = True
        elif self.enabled:
            self._load_model()

    def _load_config(self):
        if self.config_path and os.path.exists(self.config_path):
            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    self.config.update(loaded)
            except Exception as e:
                print(f"[TopBoltDetector WARN] Gagal membaca config {self.config_path}: {e}")

    def _load_model(self):
        if not self.model_path or not os.path.exists(self.model_path):
            print(
                f"[TopBoltDetector] Model belum ditemukan di '{self.model_path}'. "
                "Berjalan dalam mode STANDBY sampai bobot hasil training tersedia."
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
            print(f"[TopBoltDetector] Model siap: {os.path.basename(actual_path)}")
        except Exception as e:
            print(f"[TopBoltDetector WARN] Gagal memuat model '{actual_path}': {e}")
            self.model_ready = False

    def reset(self):
        self._lh_missing_streak = 0
        self._rh_missing_streak = 0
        self._lh_cooldown = 0
        self._rh_cooldown = 0

    @staticmethod
    def _norm_to_pixel_roi(norm_box, w, h):
        x1 = max(0, min(w - 1, int(round(float(norm_box[0]) * w))))
        y1 = max(0, min(h - 1, int(round(float(norm_box[1]) * h))))
        x2 = max(x1 + 1, min(w, int(round(float(norm_box[2]) * w))))
        y2 = max(y1 + 1, min(h, int(round(float(norm_box[3]) * h))))
        return (x1, y1, x2, y2)

    def get_zone_boxes(self, frame_shape):
        h, w = int(frame_shape[0]), int(frame_shape[1])
        return {
            "LH": self._norm_to_pixel_roi(self.config["lh_roi_norm"], w, h),
            "RH": self._norm_to_pixel_roi(self.config["rh_roi_norm"], w, h),
        }

    def _run_inference_on_crop(self, crop, side):
        """
        Mengembalikan list deteksi: [{"label": str, "conf": float, "box": (x1, y1, x2, y2)}]
        dalam koordinat lokal crop.
        """
        if self._infer_fn is not None:
            return list(self._infer_fn(crop, side) or [])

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

    def _evaluate_side_detections(self, dets):
        present_cls = {c.lower() for c in self.config.get("present_classes", [])}
        missing_cls = {c.lower() for c in self.config.get("missing_classes", [])}
        expected = int(self.config.get("expected_bolts_per_side", 1))

        present_dets = [d for d in dets if str(d.get("label", "")).lower() in present_cls]
        missing_dets = [d for d in dets if str(d.get("label", "")).lower() in missing_cls]

        if missing_dets:
            top_conf = max(float(d.get("conf", 0.9)) for d in missing_dets)
            return True, top_conf, len(present_dets)

        if present_dets:
            top_conf = max(float(d.get("conf", 0.9)) for d in present_dets)
            is_missing = len(present_dets) < expected
            return is_missing, top_conf, len(present_dets)

        # Tidak ada deteksi sama sekali pada gerbang aktif -> indikasi missing
        return True, 0.85, 0

    def inspect_frame(self, frame, gate_active=True):
        """
        Evaluasi Bolt Missing pada zona LH dan RH secara independen.
        """
        base_result = {
            "enabled": self.enabled,
            "ready": self.model_ready,
            "status": "STANDBY",
            "is_ng": False,
            "lh_missing": False,
            "rh_missing": False,
            "lh": "STANDBY",
            "rh": "STANDBY",
            "lh_confidence": None,
            "rh_confidence": None,
            "lh_roi": None,
            "rh_roi": None,
            "detections": {"LH": [], "RH": []},
        }

        if not self.enabled or not self.model_ready or frame is None or frame.size == 0:
            return base_result

        zones = self.get_zone_boxes(frame.shape)
        base_result["lh_roi"] = zones["LH"]
        base_result["rh_roi"] = zones["RH"]

        if not gate_active:
            base_result["status"] = "WAIT"
            base_result["lh"] = "WAIT"
            base_result["rh"] = "WAIT"
            return base_result

        if self._lh_cooldown > 0:
            self._lh_cooldown -= 1
        if self._rh_cooldown > 0:
            self._rh_cooldown -= 1

        confirm_n = max(1, int(self.config.get("confirm_frames", 3)))
        cooldown_n = max(0, int(self.config.get("cooldown_frames", 25)))

        lh_box = zones["LH"]
        rh_box = zones["RH"]
        lh_crop = frame[lh_box[1]:lh_box[3], lh_box[0]:lh_box[2]]
        rh_crop = frame[rh_box[1]:rh_box[3], rh_box[0]:rh_box[2]]

        lh_dets = self._run_inference_on_crop(lh_crop, "LH")
        rh_dets = self._run_inference_on_crop(rh_crop, "RH")

        # Translasi bbox ke koordinat full frame
        for d in lh_dets:
            bx1, by1, bx2, by2 = d["box"]
            base_result["detections"]["LH"].append(
                {**d, "frame_box": (bx1 + lh_box[0], by1 + lh_box[1], bx2 + lh_box[0], by2 + lh_box[1])}
            )
        for d in rh_dets:
            bx1, by1, bx2, by2 = d["box"]
            base_result["detections"]["RH"].append(
                {**d, "frame_box": (bx1 + rh_box[0], by1 + rh_box[1], bx2 + rh_box[0], by2 + rh_box[1])}
            )

        lh_raw_missing, lh_conf, _ = self._evaluate_side_detections(lh_dets)
        rh_raw_missing, rh_conf, _ = self._evaluate_side_detections(rh_dets)

        self._lh_missing_streak = (self._lh_missing_streak + 1) if lh_raw_missing else 0
        self._rh_missing_streak = (self._rh_missing_streak + 1) if rh_raw_missing else 0

        lh_confirmed = self._lh_missing_streak >= confirm_n and self._lh_cooldown == 0
        rh_confirmed = self._rh_missing_streak >= confirm_n and self._rh_cooldown == 0

        if lh_confirmed:
            self._lh_cooldown = cooldown_n
        if rh_confirmed:
            self._rh_cooldown = cooldown_n

        base_result["lh_missing"] = bool(lh_confirmed)
        base_result["rh_missing"] = bool(rh_confirmed)
        base_result["lh_confidence"] = round(float(lh_conf), 3)
        base_result["rh_confidence"] = round(float(rh_conf), 3)
        base_result["lh"] = "NG (MISSING)" if lh_confirmed else "OK"
        base_result["rh"] = "NG (MISSING)" if rh_confirmed else "OK"
        base_result["is_ng"] = bool(lh_confirmed or rh_confirmed)
        base_result["status"] = "NG" if base_result["is_ng"] else "OK"
        return base_result

    def draw_overlay(self, canvas, bolt_res):
        """Gambar kotak zona LH & RH Bolt serta status pada kanvas HUD/Annotated."""
        if canvas is None or not bolt_res or not bolt_res.get("enabled"):
            return canvas

        for side_key, roi_key, miss_key in (
            ("LH", "lh_roi", "lh_missing"),
            ("RH", "rh_roi", "rh_missing"),
        ):
            roi = bolt_res.get(roi_key)
            if not roi:
                continue
            x1, y1, x2, y2 = roi
            is_miss = bool(bolt_res.get(miss_key, False))
            color = (0, 0, 255) if is_miss else (0, 220, 120)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            label = f"BOLT {side_key}: {'MISSING (NG)' if is_miss else 'OK'}"
            cv2.putText(
                canvas,
                label,
                (x1, max(18, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )

            for det in (bolt_res.get("detections", {}).get(side_key) or []):
                fb = det.get("frame_box")
                if fb:
                    dx1, dy1, dx2, dy2 = fb
                    d_col = (0, 0, 255) if "miss" in det.get("label", "") or "ng" in det.get("label", "") else (80, 255, 160)
                    cv2.rectangle(canvas, (dx1, dy1), (dx2, dy2), d_col, 2)

        return canvas
