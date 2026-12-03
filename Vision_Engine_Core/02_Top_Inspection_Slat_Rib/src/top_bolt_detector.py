"""
==============================================================================
TOP BOLT MISSING DETECTOR (CAM-01 OVERHEAD — FULL-FRAME + DUAL-CHANNEL HYBRID)
Target: AI Slat Rib Conveyor v2 (best_bolt_v1_cam1.pt / YOLO26n)
==============================================================================
Deskripsi:
  Mendeteksi kondisi Bolt Missing (hilang saja) pada posisi kamera CAM-01
  eksisting secara independen untuk sisi Kiri (LH) dan Kanan (RH) dengan:
    1. Full-Frame Inference (1x forward pass, imgsz=640) + Spatial ROI Filter
       LH & RH agar skala/konteks baut identik dengan dataset training.
    2. Dual-Channel Hybrid Logic (mengatasi dataset OK-dominated / NG minim):
       - Jalur A (Direct): deteksi langsung kelas `bolt_ng` (threshold adaptif).
       - Jalur B (Spatial Gap): deteksi celah kosong abnormal di antara barisan
         `bolt_ok` yang terdeteksi stabil (terkalibrasi secara perspektif oleh
         tinggi kotak baut lokal, bounded oleh tetangga atas & bawah).
    3. Temporal Confirmation + Cooldown anti false-alarm & Frame Stride opsional.
==============================================================================
"""

import json
import math
import os
import sys
import threading
import cv2
import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    _PROG_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    if _PROG_ROOT not in sys.path:
        sys.path.insert(0, _PROG_ROOT)
    from gpu_vision_ops import create_gpu_yolo_runner
    HAS_GPU_ONNX_OPS = True
except Exception:
    create_gpu_yolo_runner = None
    HAS_GPU_ONNX_OPS = False


DEFAULT_TOP_BOLT_CONFIG = {
    "infer_mode": "full_frame",
    "missing_logic_mode": "direct_only",  # 'direct_only' | 'hybrid' | 'gap_only'
    "imgsz": 640,
    "lh_roi_norm": [0.00, 0.22, 0.22, 0.68],
    "rh_roi_norm": [0.78, 0.22, 1.00, 0.68],
    "gap_check_y_norm": [0.28, 0.65],
    "ok_conf_threshold": 0.45,
    "gap_veto_ok_conf": 0.18,
    "ng_conf_threshold": 0.35,
    "iou_threshold": 0.35,
    "min_chain_bolts": 4,
    "gap_ratio_threshold": 1.80,
    "min_normalized_gap": 2.95,
    "confirm_frames": 3,
    "cooldown_frames": 25,
    "infer_every_n_frames": 2,
    "async_inference": True,
    "present_classes": ["bolt_ok", "bolt_present", "bolt"],
    "missing_classes": ["bolt_ng", "bolt_missing", "missing_bolt"],
}


class TopBoltDetector:
    """
    Detektor Bolt Missing (LH & RH) untuk CAM-01 Overhead berbasis Full-Frame
    YOLO + Spatial ROI Filtering + Dual-Channel Hybrid (Direct NG + Spatial Gap).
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
        self.device = self._resolve_device(device)
        self._infer_fn = infer_fn
        self.model = None
        self._gpu_onnx_runner = None
        self.model_ready = False
        self.use_half = False

        base_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
        if config_path is None:
            config_path = os.path.join(base_dir, "configs", "top_bolt_roi_config.json")
        self.config_path = config_path
        self.config = dict(DEFAULT_TOP_BOLT_CONFIG)
        self._load_config()

        if model_path is None:
            env_m = os.environ.get("MODEL_TOP_BOLT_PATH")
            if env_m and os.path.exists(env_m):
                model_path = env_m
            elif env_m and os.path.exists(os.path.join(_PROG_ROOT, env_m)):
                model_path = os.path.join(_PROG_ROOT, env_m)
            else:
                v1_cand = os.path.join(base_dir, "models", "best_bolt_v1_cam1.pt")
                default_cand = os.path.join(base_dir, "models", "best_top_bolt.pt")
                model_path = v1_cand if os.path.exists(v1_cand) else default_cand
        self.model_path = model_path

        # Temporal confirmation & stride cache
        self._lh_missing_streak = 0
        self._rh_missing_streak = 0
        self._lh_cooldown = 0
        self._rh_cooldown = 0
        self._frame_counter = 0
        self._cached_raw_dets = []

        # Async non-blocking worker state (zero critical-path latency on CAM-01)
        self._async_lock = threading.Lock()
        self._async_event = threading.Event()
        self._async_stop = threading.Event()
        self._async_thread = None
        self._async_pending = None
        self._async_latest_res = None
        self._async_latest_seq = 0
        self._async_consumed_seq = 0
        self._async_submit_counter = 0

        if self._infer_fn is not None:
            self.model_ready = True
        elif self.enabled:
            self._load_model()

    @staticmethod
    def _resolve_device(device):
        if device is None or str(device).strip().lower() in ("", "auto"):
            return 0 if (HAS_TORCH and torch.cuda.is_available()) else "cpu"
        s = str(device).strip().lower()
        if s in ("cuda", "gpu"):
            return 0 if (HAS_TORCH and torch.cuda.is_available()) else "cpu"
        if s.isdigit():
            return int(s) if (HAS_TORCH and torch.cuda.is_available()) else "cpu"
        return s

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
        if self.device != "cpu":
            has_ort_cuda = False
            try:
                import onnxruntime as _ort
                has_ort_cuda = "CUDAExecutionProvider" in _ort.get_available_providers()
            except Exception:
                has_ort_cuda = False

            engine_cand = stem + ".engine"
            onnx_cand = stem + ".onnx"
            if os.path.exists(engine_cand):
                actual_path = engine_cand
            elif has_ort_cuda and str(self.model_path).endswith(".pt") and os.path.exists(onnx_cand):
                actual_path = onnx_cand

        try:
            is_trt_or_onnx = str(actual_path).endswith((".engine", ".onnx"))
            if (
                is_trt_or_onnx
                and self.device != "cpu"
                and HAS_GPU_ONNX_OPS
                and create_gpu_yolo_runner is not None
            ):
                try:
                    dev_idx = self.device if isinstance(self.device, int) else 0
                    runner = create_gpu_yolo_runner(actual_path, device_id=dev_idx)
                    if runner is not None:
                        self._gpu_onnx_runner = runner
                        self.use_half = True if str(actual_path).endswith(".engine") else runner.is_fp16
                        self.model_ready = True
                        print(f"[TopBoltDetector] GPU Runner aktif: {os.path.basename(actual_path)}")
                        return
                except Exception:
                    self._gpu_onnx_runner = None

            from ultralytics import YOLO

            self.model = YOLO(actual_path, task="detect") if is_trt_or_onnx else YOLO(actual_path)
            self.use_half = bool(self.device != "cpu" and HAS_TORCH and torch.cuda.is_available())
            self.model_ready = True
            print(
                f"[TopBoltDetector] Model siap: {os.path.basename(actual_path)} | "
                f"Device: {self.device} | Mode: {self.config.get('missing_logic_mode', 'hybrid')}"
            )
        except Exception as e:
            print(f"[TopBoltDetector WARN] Gagal memuat model '{actual_path}': {e}")
            self.model_ready = False

    def reset(self):
        self._lh_missing_streak = 0
        self._rh_missing_streak = 0
        self._lh_cooldown = 0
        self._rh_cooldown = 0
        self._frame_counter = 0
        self._cached_raw_dets = []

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

    def _run_full_frame_inference(self, frame):
        """
        Menjalankan 1x inferensi full-frame dan mengembalikan list deteksi:
        [{"label": str, "conf": float, "box": (x1, y1, x2, y2)}] dalam koordinat full frame.
        """
        if self._infer_fn is not None:
            return list(self._infer_fn(frame) or [])

        if frame is None or frame.size == 0:
            return []

        ok_conf = float(self.config.get("ok_conf_threshold", 0.45))
        gap_veto_conf = float(self.config.get("gap_veto_ok_conf", 0.18))
        ng_conf = float(self.config.get("ng_conf_threshold", 0.35))
        min_conf = min(ok_conf, gap_veto_conf, ng_conf)
        iou = float(self.config.get("iou_threshold", 0.35))
        imgsz = int(self.config.get("imgsz", 640))

        if self._gpu_onnx_runner is not None:
            xyxy_arr, confs_arr, cls_arr = self._gpu_onnx_runner.predict(
                frame, conf_thresh=min_conf, iou_thresh=iou, agnostic_nms=True
            )
            names = getattr(self._gpu_onnx_runner, "class_names", {}) or {}
            dets = []
            for box_xyxy, score, cid in zip(xyxy_arr, confs_arr, cls_arr):
                cls_id = int(cid)
                label = str(names.get(cls_id, cls_id)).strip().lower()
                dets.append(
                    {
                        "label": label,
                        "conf": float(score),
                        "box": (
                            int(box_xyxy[0]),
                            int(box_xyxy[1]),
                            int(box_xyxy[2]),
                            int(box_xyxy[3]),
                        ),
                    }
                )
            return dets

        if self.model is None:
            return []

        kwargs = {
            "conf": min_conf,
            "iou": iou,
            "imgsz": imgsz,
            "verbose": False,
            "device": self.device,
        }
        if self.use_half and self.device != "cpu":
            kwargs["half"] = True

        results = self.model.predict(frame, **kwargs)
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

    @staticmethod
    def _point_in_roi(cx, cy, roi):
        return (roi[0] <= cx <= roi[2]) and (roi[1] <= cy <= roi[3])

    def _detect_spatial_gaps(self, ok_dets, frame_h):
        """
        Jalur B: Mendeteksi celah kosong abnormal (missing bolt) di antara barisan
        `bolt_ok` yang terdeteksi rapi di sepanjang rel.

        Syarat anti false-alarm:
          1. Minimal `min_chain_bolts` (default 4) `bolt_ok` terdeteksi di sisi ini.
          2. Celah dibatasi oleh 2 baut nyata (di atas & di bawah — bounded gap).
          3. Titik tengah celah berada di zona fokus `gap_check_y_norm`.
          4. Jarak celah ternormalisasi terhadap tinggi baut lokal memenuhi:
             `norm_gap >= min_normalized_gap` DAN `norm_gap / median >= gap_ratio_threshold`.
        """
        min_chain = max(3, int(self.config.get("min_chain_bolts", 4)))
        if len(ok_dets) < min_chain:
            return []

        gap_ratio_thresh = float(self.config.get("gap_ratio_threshold", 1.80))
        min_norm_gap = float(self.config.get("min_normalized_gap", 2.95))
        y_band = self.config.get("gap_check_y_norm", [0.28, 0.65])
        y_min_px = float(y_band[0]) * frame_h
        y_max_px = float(y_band[1]) * frame_h

        # Urutkan dari atas (y kecil) ke bawah (y besar)
        ordered = sorted(
            ok_dets,
            key=lambda d: 0.5 * (d["frame_box"][1] + d["frame_box"][3]),
        )

        segments = []
        for i in range(len(ordered) - 1):
            b1 = ordered[i]["frame_box"]
            b2 = ordered[i + 1]["frame_box"]
            cx1, cy1 = 0.5 * (b1[0] + b1[2]), 0.5 * (b1[1] + b1[3])
            cx2, cy2 = 0.5 * (b2[0] + b2[2]), 0.5 * (b2[1] + b2[3])
            h1 = max(8.0, float(b1[3] - b1[1]))
            h2 = max(8.0, float(b2[3] - b2[1]))
            w_avg = max(8.0, 0.5 * (float(b1[2] - b1[0]) + float(b2[2] - b2[0])))
            h_avg = 0.5 * (h1 + h2)

            dist = math.hypot(cx2 - cx1, cy2 - cy1)
            norm_gap = dist / h_avg
            segments.append(
                {
                    "norm_gap": norm_gap,
                    "mid_x": 0.5 * (cx1 + cx2),
                    "mid_y": 0.5 * (cy1 + cy2),
                    "w_avg": w_avg,
                    "h_avg": h_avg,
                }
            )

        if not segments:
            return []

        norm_gaps = [s["norm_gap"] for s in segments]
        med_gap = float(np.median(norm_gaps))
        if med_gap <= 1e-6:
            return []

        anomalies = []
        for seg in segments:
            ratio = seg["norm_gap"] / med_gap
            if (
                y_min_px <= seg["mid_y"] <= y_max_px
                and seg["norm_gap"] >= min_norm_gap
                and ratio >= gap_ratio_thresh
            ):
                half_w = 0.6 * seg["w_avg"]
                half_h = 0.6 * seg["h_avg"]
                gap_box = (
                    int(round(seg["mid_x"] - half_w)),
                    int(round(seg["mid_y"] - half_h)),
                    int(round(seg["mid_x"] + half_w)),
                    int(round(seg["mid_y"] + half_h)),
                )
                anomalies.append(
                    {
                        "frame_box": gap_box,
                        "norm_gap": round(seg["norm_gap"], 2),
                        "gap_ratio": round(ratio, 2),
                        "confidence": round(min(0.95, 0.70 + 0.10 * (ratio - gap_ratio_thresh)), 3),
                    }
                )
        return anomalies

    def _evaluate_side(self, side_dets, frame_h):
        present_cls = {c.lower() for c in self.config.get("present_classes", [])}
        missing_cls = {c.lower() for c in self.config.get("missing_classes", [])}
        ok_conf_th = float(self.config.get("ok_conf_threshold", 0.45))
        gap_veto_th = float(self.config.get("gap_veto_ok_conf", 0.18))
        ng_conf_th = float(self.config.get("ng_conf_threshold", 0.35))
        logic_mode = str(self.config.get("missing_logic_mode", "hybrid")).strip().lower()
        min_chain = max(3, int(self.config.get("min_chain_bolts", 4)))

        # Baut kuat (conf >= ok_conf_threshold) untuk bukti visibilitas kamera & tampilan utama
        ok_dets = [
            d for d in side_dets
            if str(d.get("label", "")).lower() in present_cls and float(d.get("conf", 0.0)) >= ok_conf_th
        ]
        # Baut termasuk confidence rendah (conf >= gap_veto_ok_conf) untuk mencegah
        # baut yang gelap/terbayang rib memicu false alarm Spatial Gap
        gap_ok_dets = [
            d for d in side_dets
            if str(d.get("label", "")).lower() in present_cls and float(d.get("conf", 0.0)) >= min(ok_conf_th, gap_veto_th)
        ]
        direct_ng_dets = [
            d for d in side_dets
            if str(d.get("label", "")).lower() in missing_cls and float(d.get("conf", 0.0)) >= ng_conf_th
        ]

        gap_anomalies = []
        if logic_mode in ("hybrid", "gap_only") and len(ok_dets) >= min_chain:
            gap_anomalies = self._detect_spatial_gaps(gap_ok_dets, frame_h)

        # Evaluasi status mentah per frame
        direct_hit = (logic_mode in ("hybrid", "direct_only")) and bool(direct_ng_dets)
        gap_hit = (logic_mode in ("hybrid", "gap_only")) and bool(gap_anomalies)

        if direct_hit:
            top_conf = max(float(d.get("conf", 0.85)) for d in direct_ng_dets)
            reason = "DIRECT_BOLT_NG"
            raw_missing = True
        elif gap_hit:
            top_conf = max(float(g["confidence"]) for g in gap_anomalies)
            max_r = max(float(g["gap_ratio"]) for g in gap_anomalies)
            reason = f"SPATIAL_GAP (ratio={max_r:.2f}x)"
            raw_missing = True
        elif ok_dets:
            top_conf = max(float(d.get("conf", 0.85)) for d in ok_dets)
            reason = "OK"
            raw_missing = False
        else:
            # 0 baut terdeteksi (kamera kosong/gelap/transisi) -> WAIT, BUKAN false alarm NG!
            top_conf = None
            reason = "WAIT"
            raw_missing = False

        shown_ok_dets = (
            gap_ok_dets if (logic_mode in ("hybrid", "gap_only") and len(ok_dets) > 0) else ok_dets
        )
        return {
            "raw_missing": raw_missing,
            "reason": reason,
            "confidence": top_conf,
            "ok_count": len(shown_ok_dets),
            "ng_count": len(direct_ng_dets),
            "ok_dets": shown_ok_dets,
            "ng_dets": direct_ng_dets,
            "gap_anomalies": gap_anomalies,
        }

    def inspect_frame(self, frame, gate_active=True, _bypass_stride=False):
        """
        Evaluasi Bolt Missing pada zona LH dan RH dari 1x inferensi Full-Frame.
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
            "lh_reason": "STANDBY",
            "rh_reason": "STANDBY",
            "lh_ok_count": 0,
            "rh_ok_count": 0,
            "lh_confidence": None,
            "rh_confidence": None,
            "lh_roi": None,
            "rh_roi": None,
            "detections": {"LH": [], "RH": []},
            "gap_anomalies": {"LH": [], "RH": []},
        }

        if not self.enabled or not self.model_ready or frame is None or frame.size == 0:
            return base_result

        h_f, w_f = frame.shape[:2]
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

        stride = 1 if _bypass_stride else max(1, int(self.config.get("infer_every_n_frames", 1)))
        self._frame_counter += 1
        if stride == 1 or (self._frame_counter - 1) % stride == 0 or not self._cached_raw_dets:
            raw_dets = self._run_full_frame_inference(frame)
            self._cached_raw_dets = raw_dets
        else:
            raw_dets = self._cached_raw_dets

        # Filter spasial ke zona LH dan RH
        lh_roi = zones["LH"]
        rh_roi = zones["RH"]
        lh_dets = []
        rh_dets = []

        for d in raw_dets:
            bx1, by1, bx2, by2 = d["box"]
            cx = 0.5 * (bx1 + bx2)
            cy = 0.5 * (by1 + by2)
            enriched = {**d, "frame_box": (int(bx1), int(by1), int(bx2), int(by2))}
            if self._point_in_roi(cx, cy, lh_roi):
                lh_dets.append(enriched)
            elif self._point_in_roi(cx, cy, rh_roi):
                rh_dets.append(enriched)

        lh_eval = self._evaluate_side(lh_dets, h_f)
        rh_eval = self._evaluate_side(rh_dets, h_f)

        base_result["detections"]["LH"] = lh_eval["ok_dets"] + lh_eval["ng_dets"]
        base_result["detections"]["RH"] = rh_eval["ok_dets"] + rh_eval["ng_dets"]
        base_result["gap_anomalies"]["LH"] = lh_eval["gap_anomalies"]
        base_result["gap_anomalies"]["RH"] = rh_eval["gap_anomalies"]
        base_result["lh_ok_count"] = lh_eval["ok_count"]
        base_result["rh_ok_count"] = rh_eval["ok_count"]
        base_result["lh_reason"] = lh_eval["reason"]
        base_result["rh_reason"] = rh_eval["reason"]

        confirm_n = max(1, int(self.config.get("confirm_frames", 4)))
        cooldown_n = max(0, int(self.config.get("cooldown_frames", 30)))

        if lh_eval["raw_missing"]:
            self._lh_missing_streak += 1
        else:
            self._lh_missing_streak = 0

        if rh_eval["raw_missing"]:
            self._rh_missing_streak += 1
        else:
            self._rh_missing_streak = 0

        lh_confirmed = self._lh_missing_streak >= confirm_n and self._lh_cooldown == 0
        rh_confirmed = self._rh_missing_streak >= confirm_n and self._rh_cooldown == 0

        if lh_confirmed:
            self._lh_cooldown = cooldown_n
        if rh_confirmed:
            self._rh_cooldown = cooldown_n

        base_result["lh_missing"] = bool(lh_confirmed)
        base_result["rh_missing"] = bool(rh_confirmed)
        base_result["lh_confidence"] = round(float(lh_eval["confidence"]), 3) if lh_eval["confidence"] is not None else None
        base_result["rh_confidence"] = round(float(rh_eval["confidence"]), 3) if rh_eval["confidence"] is not None else None

        if lh_confirmed:
            base_result["lh"] = "NG (MISSING)"
        elif lh_eval["ok_count"] > 0:
            base_result["lh"] = f"OK ({lh_eval['ok_count']})"
        else:
            base_result["lh"] = "WAIT"

        if rh_confirmed:
            base_result["rh"] = "NG (MISSING)"
        elif rh_eval["ok_count"] > 0:
            base_result["rh"] = f"OK ({rh_eval['ok_count']})"
        else:
            base_result["rh"] = "WAIT"

        base_result["is_ng"] = bool(lh_confirmed or rh_confirmed)
        if base_result["is_ng"]:
            base_result["status"] = "NG"
        elif lh_eval["ok_count"] > 0 or rh_eval["ok_count"] > 0:
            base_result["status"] = "OK"
        else:
            base_result["status"] = "WAIT"
        return base_result

    def _ensure_async_worker(self):
        if self._async_thread is not None and self._async_thread.is_alive():
            return
        self._async_stop.clear()
        self._async_thread = threading.Thread(
            target=self._async_worker_loop,
            daemon=True,
            name="TopBoltAsyncWorker",
        )
        self._async_thread.start()

    def _async_worker_loop(self):
        while not self._async_stop.is_set():
            if not self._async_event.wait(timeout=0.15):
                continue
            self._async_event.clear()
            with self._async_lock:
                job = self._async_pending
                self._async_pending = None
            if job is None:
                continue
            frame_copy, gate_active = job
            try:
                res = self.inspect_frame(frame_copy, gate_active=gate_active, _bypass_stride=True)
                with self._async_lock:
                    self._async_latest_seq += 1
                    res["seq"] = self._async_latest_seq
                    self._async_latest_res = res
            except Exception as e:
                print(f"[TopBoltDetector ASYNC WARN] {e}")

    def inspect_frame_async(self, frame, gate_active=True):
        """
        Versi non-blocking untuk loop realtime CAM-01:
        - Mengirim salinan frame ke background worker tiap `infer_every_n_frames`
          (menimpa slot 1-frame agar nol lag).
        - Langsung mengembalikan hasil terbaru (< 0.1 ms di thread utama).
        - Flag `lh_missing` / `rh_missing` hanya dikirim 1x per hasil inferensi baru
          agar tidak memicu duplikasi DB pada frame cache.
        """
        if not self.enabled or not self.model_ready or frame is None or frame.size == 0:
            return {
                "enabled": self.enabled,
                "ready": self.model_ready,
                "status": "STANDBY",
                "is_ng": False,
                "lh_missing": False,
                "rh_missing": False,
                "lh": "STANDBY",
                "rh": "STANDBY",
                "lh_ok_count": 0,
                "rh_ok_count": 0,
                "detections": {"LH": [], "RH": []},
                "gap_anomalies": {"LH": [], "RH": []},
            }

        self._ensure_async_worker()
        stride = max(1, int(self.config.get("infer_every_n_frames", 2)))
        self._async_submit_counter += 1
        if stride == 1 or (self._async_submit_counter - 1) % stride == 0:
            with self._async_lock:
                self._async_pending = (frame.copy(), bool(gate_active))
            self._async_event.set()

        with self._async_lock:
            latest = self._async_latest_res
            latest_seq = self._async_latest_seq
            already_consumed = (latest_seq == self._async_consumed_seq)
            if latest is not None and not already_consumed:
                self._async_consumed_seq = latest_seq

        if latest is None:
            zones = self.get_zone_boxes(frame.shape)
            return {
                "enabled": True,
                "ready": True,
                "status": "WAIT",
                "is_ng": False,
                "lh_missing": False,
                "rh_missing": False,
                "lh": "WAIT",
                "rh": "WAIT",
                "lh_ok_count": 0,
                "rh_ok_count": 0,
                "lh_roi": zones["LH"],
                "rh_roi": zones["RH"],
                "detections": {"LH": [], "RH": []},
                "gap_anomalies": {"LH": [], "RH": []},
            }

        if already_consumed and latest.get("is_ng", False):
            # Untuk overlay tetap tampilkan kotak deteksi, tapi cegah re-emit NG berulang pada frame cache
            cached = dict(latest)
            cached["lh_missing"] = False
            cached["rh_missing"] = False
            cached["is_ng"] = False
            return cached
        return latest

    def close(self):
        """Hentikan async worker thread secara bersih."""
        self._async_stop.set()
        self._async_event.set()
        if self._async_thread is not None and self._async_thread.is_alive():
            self._async_thread.join(timeout=1.0)

    def draw_overlay(self, canvas, bolt_res, scale_x=1.0, scale_y=1.0):
        """
        Gambar kotak zona LH & RH Bolt, deteksi bolt_ok / bolt_ng, serta marker
        celah spatial gap pada kanvas HUD (baik full-res maupun resized).
        """
        if canvas is None or not bolt_res or not bolt_res.get("enabled"):
            return canvas

        missing_cls = {c.lower() for c in self.config.get("missing_classes", [])}

        for side_key, roi_key, miss_key, cnt_key in (
            ("LH", "lh_roi", "lh_missing", "lh_ok_count"),
            ("RH", "rh_roi", "rh_missing", "rh_ok_count"),
        ):
            roi = bolt_res.get(roi_key)
            if not roi:
                continue
            x1 = int(round(roi[0] * scale_x))
            y1 = int(round(roi[1] * scale_y))
            x2 = int(round(roi[2] * scale_x))
            y2 = int(round(roi[3] * scale_y))
            is_miss = bool(bolt_res.get(miss_key, False))
            ok_cnt = int(bolt_res.get(cnt_key, 0) or 0)

            roi_col = (0, 0, 255) if is_miss else ((0, 210, 120) if ok_cnt > 0 else (180, 180, 60))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), roi_col, 1, cv2.LINE_AA)
            badge = f"BOLT {side_key}: {'MISSING!' if is_miss else f'OK({ok_cnt})'}"
            cv2.putText(
                canvas,
                badge,
                (max(4, x1 + 4), max(16, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48 if scale_x < 0.8 else 0.60,
                roi_col,
                2 if is_miss else 1,
                cv2.LINE_AA,
            )

            for det in (bolt_res.get("detections", {}).get(side_key) or []):
                fb = det.get("frame_box")
                if not fb:
                    continue
                dx1 = int(round(fb[0] * scale_x))
                dy1 = int(round(fb[1] * scale_y))
                dx2 = int(round(fb[2] * scale_x))
                dy2 = int(round(fb[3] * scale_y))
                lbl = str(det.get("label", "")).lower()
                is_ng_det = lbl in missing_cls
                d_col = (0, 0, 255) if is_ng_det else (60, 240, 140)
                cv2.rectangle(canvas, (dx1, dy1), (dx2, dy2), d_col, 2 if is_ng_det else 1)
                if is_ng_det:
                    cv2.putText(
                        canvas,
                        f"NG {det.get('conf', 0):.2f}",
                        (dx1, max(14, dy1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.42,
                        (0, 0, 255),
                        1,
                        cv2.LINE_AA,
                    )

            for gap in (bolt_res.get("gap_anomalies", {}).get(side_key) or []):
                gb = gap.get("frame_box")
                if not gb:
                    continue
                gx1 = int(round(gb[0] * scale_x))
                gy1 = int(round(gb[1] * scale_y))
                gx2 = int(round(gb[2] * scale_x))
                gy2 = int(round(gb[3] * scale_y))
                cv2.rectangle(canvas, (gx1, gy1), (gx2, gy2), (0, 0, 255), 2)
                cv2.putText(
                    canvas,
                    f"GAP {gap.get('gap_ratio', 0):.1f}x",
                    (gx1, max(14, gy1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (0, 0, 255),
                    1,
                    cv2.LINE_AA,
                )

        return canvas
