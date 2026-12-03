"""
==============================================================================
OUTER PIN CONVEYOR INSPECTOR PIPELINE (CAM-02 RH & CAM-03 LH)
Target: AI Slat Rib Conveyor v2
==============================================================================
Deskripsi:
  Pipeline mandiri terpisah (TIDAK menyentuh 01_Side_Inspection_Bolt_Pin_Lekukan)
  khusus deteksi Pin Luar Hilang (MISSING) dengan:
  - Antarmuka 100% kompatibel dengan SideConveyorInspector di runner multi-kamera.
  - Multi-frame temporal confirmation (mencegah false alarm akibat motion blur/glare).
  - Payload siap kirim ke InspectionDBBridge (SQLite v2) & Node-RED Grup Telegram.
==============================================================================
"""

import os
import sys
import cv2
import numpy as np

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

PROGRAM_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "..", "..", ".."))
if PROGRAM_DIR not in sys.path:
    sys.path.insert(0, PROGRAM_DIR)

from outer_pin_detector import OuterPinDetector

try:
    from db_bridge import InspectionDBBridge
except ImportError:
    InspectionDBBridge = None


class OuterPinConveyorInspector:
    """
    Pipeline Inspeksi Pin Luar Sisi Samping (CAM-02 RH / CAM-03 LH) — Fokus MISSING.
    """

    def __init__(
        self,
        camera_id="CAM-02",
        side="RIGHT",
        preset="outer_pin",
        model_path=None,
        config_path=None,
        enable_db=False,
        device=None,
        infer_fn=None,
    ):
        side_norm = (side or "RIGHT").upper().strip()
        if side_norm in ("RIGHT", "RH", "KANAN"):
            self.side = "RH"
            default_cam = "CAM-02"
        elif side_norm in ("LEFT", "LH", "KIRI"):
            self.side = "LH"
            default_cam = "CAM-03"
        else:
            self.side = "RH"
            default_cam = "CAM-02"

        if not camera_id or camera_id == "CAM-01":
            camera_id = default_cam
        self.camera_id = camera_id
        self.preset = preset or "outer_pin"
        self.auto_preset_mode = False
        self.device = device

        self.detector = OuterPinDetector(
            model_path=model_path,
            config_path=config_path,
            device=device,
            infer_fn=infer_fn,
        )

        # Temporal voting state
        self._missing_streak = 0
        self._emit_cooldown = 0
        self.pin_event_count = 0
        self.ng_event_count = 0

        # Kompatibilitas atribut HUD / WebSocket dengan SideConveyorInspector
        self.master_roi = None
        self.polygon_pts = None

        self.db_bridge = None
        if InspectionDBBridge is not None and enable_db:
            try:
                self.db_bridge = InspectionDBBridge(enabled=True, camera_id=self.camera_id)
            except Exception as e:
                print(f"[OuterPinPipeline WARN] Gagal inisialisasi DB Bridge: {e}")

    def resolve_preset_from_source(self, source_path):
        return "outer_pin"

    def set_preset(self, preset_name, verbose=False):
        self.preset = preset_name or "outer_pin"
        if verbose:
            print(f"[OuterPinPipeline] {self.camera_id} ({self.side}) preset: {self.preset}")

    def is_db_enabled(self):
        return bool(self.db_bridge is not None and self.db_bridge.is_enabled())

    def toggle_db(self):
        if self.db_bridge is None and InspectionDBBridge is not None:
            self.db_bridge = InspectionDBBridge(enabled=True, camera_id=self.camera_id)
            return True
        if self.db_bridge is not None:
            return self.db_bridge.toggle()
        return False

    def reset_state(self):
        self._missing_streak = 0
        self._emit_cooldown = 0

    def reset_active_tracking(self):
        """Kompatibilitas dengan SideConveyorInspector: reset streak aktif saat transisi jadwal/standby."""
        self._missing_streak = 0

    def reset_session(self):
        """Kompatibilitas dengan SideConveyorInspector: reset sesi saat video loop ulang atau ganti sumber."""
        self._missing_streak = 0
        self._emit_cooldown = 0
        self.pin_event_count = 0
        self.ng_event_count = 0

    def process_frame(self, frame, render_display=True):
        """
        Memproses 1 frame kamera samping (CAM-02 / CAM-03) untuk mendeteksi Pin Luar Hilang.
        Mengembalikan tuple (display_frame, payload) kompatibel dengan runner multi-kamera.
        """
        if frame is None or frame.size == 0:
            return frame, {
                "camera_id": self.camera_id,
                "side": self.side,
                "overall_result": "WAIT",
                "should_emit": False,
                "components": [],
            }

        det_res = self.detector.detect_in_roi(frame)
        roi = det_res["roi"]
        self.master_roi = roi

        if not det_res["ready"]:
            payload = {
                "camera_id": self.camera_id,
                "side": self.side,
                "mode": "outer_pin",
                "overall_result": "STANDBY",
                "should_emit": False,
                "components": [],
                "roi": roi,
            }
            display = self._render_hud(frame, det_res, payload) if render_display else frame
            return display, payload

        if self._emit_cooldown > 0:
            self._emit_cooldown -= 1

        confirm_n = max(1, int(self.detector.config.get("confirm_frames", 4)))
        cooldown_n = max(0, int(self.detector.config.get("cooldown_frames", 30)))

        missing_dets = det_res["missing_detections"]
        ok_dets = det_res["ok_detections"]

        if missing_dets:
            self._missing_streak += 1
        elif ok_dets:
            self._missing_streak = 0
            self.pin_event_count += 1
        else:
            # Tidak ada link pin di dalam sweet-spot gate -> decay streak agar tidak trigger saat kosong
            self._missing_streak = max(0, self._missing_streak - 1)

        is_confirmed_ng = self._missing_streak >= confirm_n
        should_emit = bool(is_confirmed_ng and self._emit_cooldown == 0)

        top_conf = (
            max(float(d.get("conf", 0.9)) for d in missing_dets)
            if missing_dets
            else (max(float(d.get("conf", 0.9)) for d in ok_dets) if ok_dets else 0.0)
        )

        components = []
        if is_confirmed_ng:
            overall = "NG"
            components.append(
                {
                    "name": "PIN",
                    "result": "NG",
                    "status_detail": "MISSING",
                    "outer_pin": True,
                    "target_area": "OUTER_CHAIN_PIN",
                    "confidence": round(top_conf, 3),
                    "metrics": f"Konfirmasi Temporal: {self._missing_streak}/{confirm_n} frame (Conf: {top_conf:.2f})",
                }
            )
            if should_emit:
                self.ng_event_count += 1
                self._emit_cooldown = cooldown_n
        elif ok_dets:
            overall = "OK"
            components.append(
                {
                    "name": "PIN",
                    "result": "OK",
                    "status_detail": "NORMAL",
                    "outer_pin": True,
                    "target_area": "OUTER_CHAIN_PIN",
                    "confidence": round(top_conf, 3),
                }
            )
        else:
            overall = "WAIT"

        payload = {
            "camera_id": self.camera_id,
            "side": self.side,
            "mode": "outer_pin",
            "overall_result": overall,
            "should_emit": should_emit,
            "components": components,
            "missing_streak": self._missing_streak,
            "confirm_frames": confirm_n,
            "roi": roi,
            "detections": det_res["all_detections"],
            "slat_number": self.ng_event_count if should_emit else None,
        }

        display = self._render_hud(frame, det_res, payload) if (render_display or should_emit) else frame
        if should_emit:
            payload["emit_raw_frame"] = frame.copy()
            payload["emit_ann_frame"] = display.copy() if display is not None else frame.copy()

        return display, payload

    def _render_hud(self, frame, det_res, payload):
        canvas = frame.copy()
        x1, y1, x2, y2 = det_res["roi"]
        status = payload.get("overall_result", "WAIT")

        if status == "NG":
            gate_color = (0, 0, 255)
        elif status == "OK":
            gate_color = (0, 220, 120)
        elif status == "STANDBY":
            gate_color = (0, 200, 255)
        else:
            gate_color = (220, 180, 40)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), gate_color, 2)
        cv2.putText(
            canvas,
            f"OUTER PIN GATE ({self.camera_id} {self.side}) - {status}",
            (x1, max(24, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            gate_color,
            2,
            cv2.LINE_AA,
        )

        for d in det_res.get("all_detections", []):
            bx1, by1, bx2, by2 = d["frame_box"]
            lbl = d.get("label", "")
            conf = float(d.get("conf", 0.0))
            is_miss = "miss" in lbl or "ng" in lbl
            col = (0, 0, 255) if is_miss else (0, 255, 120)
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), col, 2)
            cv2.putText(
                canvas,
                f"{lbl.upper()} {conf:.2f}",
                (bx1, max(18, by1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                col,
                2,
                cv2.LINE_AA,
            )

        if status == "STANDBY":
            cv2.putText(
                canvas,
                "MODEL OUTER PIN BELUM TERPASANG (models/best_outer_pin.pt)",
                (20, 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 200, 255),
                2,
                cv2.LINE_AA,
            )
        else:
            streak = payload.get("missing_streak", 0)
            confirm = payload.get("confirm_frames", 4)
            cv2.putText(
                canvas,
                f"NG Streak: {streak}/{confirm} | Total NG: {self.ng_event_count}",
                (20, 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                gate_color,
                2,
                cv2.LINE_AA,
            )
        return canvas

    def close(self):
        if self.db_bridge is not None:
            try:
                self.db_bridge.close()
            except Exception:
                pass
