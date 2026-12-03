#!/usr/bin/env python3
"""
========================================================================================
🎥 SIMULATOR SUDUT PANDANG (FOV) & MAJU LENSA CCTV — PROGRAM_V2 (DRY-RUN EVALUATION)
========================================================================================
Deskripsi:
  Alat uji mandiri (100% Dry-Run — TANPA menulis DB & TANPA notifikasi Telegram) untuk
  mengevaluasi hasil deteksi Plat Slat, Sirip Rib, dan Bolt LH/RH dari rekaman kamera
  posisi sekarang (default: Logitech MX Brio 4K @ 720p, DFOV 90°) ketika disimulasikan
  menjadi berbagai sudut pandang CCTV (105°, 90°, 78°, 70°, 65°, 60°, 50°) ditambah
  kompensasi panjang bodi CCTV yang memaju ke depan (0–45 cm).

Cara Menjalankan:
  python scripts/cctv_fov_simulator.py
  python scripts/cctv_fov_simulator.py --source "path/ke/video.mp4" --fov 78 --forward-cm 20

Kontrol Cepat:
  [1] 105° (Wide 2.8mm) | [2] 90° (Asli MX Brio) | [3] 78° (~4.0mm) | [4] 70°
  [5] 65° (~5.0mm)      | [6] 60° (~5.6mm)       | [7] 50° (~6.9mm)
  [W]/[S] Maju/Mundur Bodi CCTV (+-5 cm) | [T]/[G] Pitch | [A]/[D] Yaw
  [M] Mode Compare <-> Full Dashboard    | [K] Auto-Align Rel | [V] Ganti Video
  [SPACE] Pause | [[]/[]] +-10s | [-]/[=] +-60s | [R] Reset | [Q] Keluar
========================================================================================
"""

import os
import sys
import math
import time
import glob
import argparse
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
TOP_SRC_DIR = os.path.join(PROJECT_ROOT, "Vision_Engine_Core", "02_Top_Inspection_Slat_Rib", "src")

for _p in (PROJECT_ROOT, TOP_SRC_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# Preset sudut DFOV populer (Hotkey 1..7)
FOV_PRESETS = {
    ord("1"): ("CCTV Wide 2.8mm", 105.0),
    ord("2"): ("MX Brio Asli (~3.2mm)", 90.0),
    ord("3"): ("CCTV ~4.0mm", 78.0),
    ord("4"): ("CCTV ~4.6mm", 70.0),
    ord("5"): ("MX Brio 65° (~5.0mm)", 65.0),
    ord("6"): ("CCTV ~5.6mm", 60.0),
    ord("7"): ("CCTV Tele ~6.9mm", 50.0),
}


@dataclass
class CCTVOpticsState:
    source_dfov_deg: float = 90.0     # Default: Logitech MX Brio 4K @ 720p (90 deg DFOV)
    target_dfov_deg: float = 90.0     # Target DFOV CCTV yang disimulasikan
    working_dist_cm: float = 120.0    # Estimasi jarak lensa webcam saat ini ke conveyor
    forward_shift_cm: float = 0.0     # Seberapa maju lensa CCTV akibat panjang bodi/bracket
    pitch_shift_pct: float = 0.0      # Geser vertikal (-25..+25% tinggi frame)
    yaw_shift_pct: float = 0.0        # Geser horizontal (-15..+15% lebar frame)


def compute_cctv_optics(state: CCTVOpticsState, frame_w: int = 1280, frame_h: int = 720) -> Dict[str, float]:
    """
    Hitung parameter optik pinhole secara eksak dari perubahan DFOV & pergeseran maju lensa.
    """
    src_dfov = float(np.clip(state.source_dfov_deg, 30.0, 140.0))
    tgt_dfov = float(np.clip(state.target_dfov_deg, 30.0, 140.0))
    work_d = max(40.0, float(state.working_dist_cm))
    fwd_cm = float(np.clip(state.forward_shift_cm, 0.0, work_d - 20.0))

    tan_src = math.tan(math.radians(src_dfov * 0.5))
    tan_tgt = math.tan(math.radians(tgt_dfov * 0.5))
    zoom_fov = tan_src / max(1e-6, tan_tgt)
    zoom_dist = work_d / max(20.0, work_d - fwd_cm)
    total_zoom = zoom_fov * zoom_dist

    # Hitung HFOV & VFOV target berdasarkan rasio aspek frame (16:9)
    aspect = float(max(1, frame_w)) / float(max(1, frame_h))
    diag_norm = math.sqrt(aspect * aspect + 1.0)
    hfov_deg = 2.0 * math.degrees(math.atan(tan_tgt * (aspect / diag_norm)))
    vfov_deg = 2.0 * math.degrees(math.atan(tan_tgt * (1.0 / diag_norm)))

    # Estimasi focal length ekuivalen untuk sensor CCTV standar 1/2.8" (diagonal ~6.46 mm)
    sensor_diag_mm = 6.46
    equiv_focal_mm = sensor_diag_mm / max(1e-6, 2.0 * tan_tgt)

    # Estimasi FOV efektif setelah memperhitungkan panjang bodi maju
    eff_tan = tan_src / max(1e-6, total_zoom)
    eff_dfov_deg = 2.0 * math.degrees(math.atan(eff_tan))

    return {
        "source_dfov_deg": src_dfov,
        "target_dfov_deg": tgt_dfov,
        "eff_dfov_deg": eff_dfov_deg,
        "hfov_deg": hfov_deg,
        "vfov_deg": vfov_deg,
        "equiv_focal_mm": equiv_focal_mm,
        "working_dist_cm": work_d,
        "forward_shift_cm": fwd_cm,
        "zoom_fov": zoom_fov,
        "zoom_dist": zoom_dist,
        "total_zoom": total_zoom,
    }


def simulate_cctv_frame(
    frame_bgr: np.ndarray,
    state: CCTVOpticsState,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """
    Transformasi frame sumber (mis. MX Brio 90°) menjadi tampilan simulasi CCTV.
    - Jika total_zoom >= 1.0 (FOV lebih sempit dan/atau lensa maju): crop optik eksak + resize.
    - Jika total_zoom < 1.0 (lensa lebih lebar dari sumber): scale-down + padding margin gelap
      untuk memvisualisasikan seberapa lega ruang ekstra frame.
    """
    h, w = frame_bgr.shape[:2]
    optics = compute_cctv_optics(state, frame_w=w, frame_h=h)
    z = float(optics["total_zoom"])
    pitch_frac = float(np.clip(state.pitch_shift_pct, -30.0, 30.0)) / 100.0
    yaw_frac = float(np.clip(state.yaw_shift_pct, -20.0, 20.0)) / 100.0

    if z >= 0.999:
        crop_w = max(64, int(round(w / z)))
        crop_h = max(48, int(round(h / z)))
        cx = int(round(w * (0.5 + yaw_frac)))
        cy = int(round(h * (0.5 + pitch_frac)))

        x1 = int(np.clip(cx - crop_w // 2, 0, max(0, w - crop_w)))
        y1 = int(np.clip(cy - crop_h // 2, 0, max(0, h - crop_h)))
        x2 = min(w, x1 + crop_w)
        y2 = min(h, y1 + crop_h)

        crop = frame_bgr[y1:y2, x1:x2]
        sim = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)
        crop_rect = (x1, y1, x2, y2)
        mode_tag = "ZOOM_IN"
    else:
        # Target FOV lebih lebar dari sumber (mis. 105° dari video 90°):
        # tampilkan frame sumber terskala di tengah + margin ekstra di pinggir.
        scaled_w = max(64, min(w, int(round(w * z))))
        scaled_h = max(48, min(h, int(round(h * z))))
        resized = cv2.resize(frame_bgr, (scaled_w, scaled_h), interpolation=cv2.INTER_AREA)

        sim = np.full((h, w, 3), 24, dtype=np.uint8)
        ox = int(np.clip((w - scaled_w) // 2 - int(round(yaw_frac * w)), 0, max(0, w - scaled_w)))
        oy = int(np.clip((h - scaled_h) // 2 - int(round(pitch_frac * h)), 0, max(0, h - scaled_h)))
        sim[oy:oy + scaled_h, ox:ox + scaled_w] = resized
        cv2.rectangle(sim, (ox, oy), (ox + scaled_w - 1, oy + scaled_h - 1), (0, 215, 255), 2)
        cv2.putText(
            sim,
            "AREA EKSTRA LENSA WIDE (DI LUAR REKAMAN ASLI 90 DEG)",
            (18, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 215, 255),
            2,
            cv2.LINE_AA,
        )
        crop_rect = (0, 0, w, h)
        mode_tag = "WIDE_MARGIN"

    # Evaluasi risiko clipping Bolt LH [0..22%] & Bolt RH [78..100%] pada frame sumber
    x1_norm = crop_rect[0] / float(max(1, w))
    x2_norm = crop_rect[2] / float(max(1, w))
    # Jalur baut tipikal berada di ~3%..21% (LH) dan ~79%..97% (RH)
    lh_vis = max(0.0, min(0.21, x2_norm) - max(0.03, x1_norm)) / 0.18
    rh_vis = max(0.0, min(0.97, x2_norm) - max(0.79, x1_norm)) / 0.18
    min_bolt_vis = min(lh_vis, rh_vis)

    if mode_tag == "WIDE_MARGIN" or min_bolt_vis >= 0.80:
        bolt_clip_status = "AMAN (Bolt LH/RH Masuk Frame)"
        bolt_clip_color = (60, 230, 90)
    elif min_bolt_vis >= 0.45:
        bolt_clip_status = f"RAWAN TERPOTONG (Sisa Baut ~{int(min_bolt_vis * 100)}%)"
        bolt_clip_color = (0, 190, 255)
    else:
        bolt_clip_status = f"TERPOTONG! (Sisa Baut ~{int(min_bolt_vis * 100)}%)"
        bolt_clip_color = (40, 60, 255)

    meta = dict(optics)
    meta.update(
        {
            "crop_rect": crop_rect,
            "sim_mode": mode_tag,
            "bolt_lh_vis_ratio": lh_vis,
            "bolt_rh_vis_ratio": rh_vis,
            "bolt_clip_status": bolt_clip_status,
            "bolt_clip_color": bolt_clip_color,
        }
    )
    return sim, meta


def _find_default_video() -> Optional[str]:
    """Cari video TOP bawaan di Video_Testing atau .env jika --source tidak diberikan."""
    env_p = os.path.join(PROJECT_ROOT, ".env")
    if os.path.exists(env_p):
        try:
            with open(env_p, "r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if s.startswith("TOP_VIDEO_PATH=") and "=" in s:
                        val = s.split("=", 1)[1].strip().strip("'\"")
                        if val and os.path.exists(val):
                            return val
        except Exception:
            pass

    cand_dirs = [
        os.path.join(PROJECT_ROOT, "Video_Testing"),
        os.path.join(os.path.dirname(PROJECT_ROOT), "Program", "Video_Testing"),
    ]
    for d in cand_dirs:
        if os.path.isdir(d):
            vids = sorted(glob.glob(os.path.join(d, "*.mp4")) + glob.glob(os.path.join(d, "*.avi")))
            if vids:
                return vids[0]
    return None


def _pick_video_file(initial_dir: Optional[str] = None) -> Optional[str]:
    """Buka file explorer ringan via Tkinter untuk memilih file video."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
            root.lift()
            root.focus_force()
        except Exception:
            pass
        init_d = initial_dir if (initial_dir and os.path.isdir(initial_dir)) else PROJECT_ROOT
        fp = filedialog.askopenfilename(
            parent=root,
            title="Pilih Video Posisi Sekarang (MX Brio 90 deg) untuk Simulasi CCTV",
            initialdir=init_d,
            filetypes=[
                ("File Video (*.mp4;*.avi;*.mkv;*.mov)", "*.mp4 *.avi *.mkv *.mov"),
                ("Semua File (*.*)", "*.*"),
            ],
        )
        root.destroy()
        return os.path.abspath(fp) if fp and os.path.exists(fp) else None
    except Exception:
        return None


def _draw_compare_view(
    orig_frame: np.ndarray,
    sim_frame: np.ndarray,
    inspect_res: Dict,
    inspector,
    meta: Dict,
    fps_val: float,
    cur_frame_idx: int,
    total_frames: int,
    is_paused: bool,
) -> np.ndarray:
    """Render tampilan side-by-side: Kiri = Asli MX Brio 90° + Kotak Crop CCTV | Kanan = Simulasi CCTV + AI."""
    pane_w, pane_h = 680, 382
    h_o, w_o = orig_frame.shape[:2]
    sx = pane_w / float(max(1, w_o))
    sy = pane_h / float(max(1, h_o))

    # --- Panel Kiri: Asli + area terpotong digelapkan + kotak kuning target CCTV ---
    left = cv2.resize(orig_frame, (pane_w, pane_h), interpolation=cv2.INTER_AREA)
    x1, y1, x2, y2 = meta["crop_rect"]
    cx1, cy1, cx2, cy2 = int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy)
    if meta["sim_mode"] == "ZOOM_IN":
        dimmed = (left.astype(np.float32) * 0.35).astype(np.uint8)
        dimmed[cy1:cy2, cx1:cx2] = left[cy1:cy2, cx1:cx2]
        left = dimmed
        cv2.rectangle(left, (cx1, cy1), (cx2 - 1, cy2 - 1), (0, 230, 255), 2, cv2.LINE_AA)
    # Tampilkan garis bantu zona Bolt LH / RH di frame asli agar clipping terlihat jelas
    lh_x = int(0.21 * pane_w)
    rh_x = int(0.79 * pane_w)
    cv2.line(left, (lh_x, 0), (lh_x, pane_h), (255, 190, 0), 1, cv2.LINE_AA)
    cv2.line(left, (rh_x, 0), (rh_x, pane_h), (255, 190, 0), 1, cv2.LINE_AA)
    cv2.putText(left, "BOLT LH", (6, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 200, 60), 1, cv2.LINE_AA)
    cv2.putText(left, "BOLT RH", (pane_w - 72, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 200, 60), 1, cv2.LINE_AA)

    cv2.rectangle(left, (0, 0), (pane_w, 28), (20, 24, 34), -1)
    cv2.putText(
        left,
        f"ASLI: Logitech MX Brio ({meta['source_dfov_deg']:.0f} deg) | Kotak Kuning = View CCTV",
        (10, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (235, 240, 255),
        1,
        cv2.LINE_AA,
    )

    # --- Panel Kanan: Hasil Simulasi CCTV + Overlay AI Nyata (Plat, Rib, Bolt) ---
    right_full = inspector.render_annotated_fullres(
        sim_frame,
        inspect_res,
        getattr(inspector.slat_inspector, "slat_count", 0),
        getattr(inspector.rib_inspector, "rib_count", 0),
    )
    if right_full is None:
        right_full = sim_frame.copy()
    right = cv2.resize(right_full, (pane_w, pane_h), interpolation=cv2.INTER_AREA)
    cv2.rectangle(right, (0, 0), (pane_w, 28), (20, 24, 34), -1)
    cv2.putText(
        right,
        f"SIMULASI CCTV: {meta['target_dfov_deg']:.0f} deg (~{meta['equiv_focal_mm']:.1f}mm) | Maju +{meta['forward_shift_cm']:.0f}cm | Zoom {meta['total_zoom']:.2f}x",
        (10, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (0, 235, 255),
        1,
        cv2.LINE_AA,
    )

    # Gabungkan kiri + kanan + footer analitik
    top_row = np.hstack([left, right])
    footer_h = 152
    canvas = np.zeros((pane_h + footer_h, pane_w * 2, 3), dtype=np.uint8)
    canvas[:pane_h, :] = top_row
    canvas[pane_h:, :] = (22, 26, 36)

    slat_res = inspect_res.get("slat_res", {})
    rib_res = inspect_res.get("rib_res", {})
    bolt_res = inspect_res.get("bolt_res", {})

    s_stat = slat_res.get("display_status", slat_res.get("status", "WAIT"))
    r_stat = rib_res.get("status", "WAIT")
    r_span = float(rib_res.get("raw_span_px", 0.0) or 0.0)
    b_lh_ok = len(bolt_res.get("lh_ok_boxes", []) or [])
    b_rh_ok = len(bolt_res.get("rh_ok_boxes", []) or [])
    b_lh_ng = len(bolt_res.get("lh_ng_boxes", []) or [])
    b_rh_ng = len(bolt_res.get("rh_ng_boxes", []) or [])
    b_stat = bolt_res.get("status", "OFF")

    y0 = pane_h + 26
    cv2.putText(
        canvas,
        f"OPTIK: Target DFOV={meta['target_dfov_deg']:.0f} deg (HFOV {meta['hfov_deg']:.1f} x VFOV {meta['vfov_deg']:.1f}) | "
        f"Lensa 1/2.8\" ~{meta['equiv_focal_mm']:.1f} mm | Jarak={meta['working_dist_cm']:.0f}cm, Maju=+{meta['forward_shift_cm']:.0f}cm | "
        f"Eff.DFOV={meta['eff_dfov_deg']:.1f} deg (Zoom {meta['total_zoom']:.2f}x)",
        (16, y0),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (230, 235, 245),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"EVALUASI CAKUPAN BOLT: {meta['bolt_clip_status']}",
        (16, y0 + 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        meta["bolt_clip_color"],
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"DETEKSI AI LIVE (DRY-RUN):  SLAT=[{s_stat}]  |  RIB=[{r_stat}] (Span={r_span:.0f}px)  |  "
        f"BOLT=[{b_stat}] (LH: {b_lh_ok} OK / {b_lh_ng} NG, RH: {b_rh_ok} OK / {b_rh_ng} NG)  |  "
        f"FPS={fps_val:.1f}  |  Frame={cur_frame_idx}/{total_frames}{' [PAUSED]' if is_paused else ''}",
        (16, y0 + 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (140, 255, 210),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "PRESET DERAJAT: [1] 105° (2.8mm)  [2] 90° (Asli)  [3] 78° (4mm)  [4] 70°  [5] 65° (5mm)  [6] 60° (5.6mm)  [7] 50°",
        (16, y0 + 88),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (190, 205, 225),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "KONTROL: [W/S] Maju/Mundur (+-5cm) | [T/G] Pitch | [A/D] Yaw | [M] Compare/Dashboard | [K] Auto-Align | [V] Video | [SPACE] Pause | [[/]] +-10s | [-/=] +-60s | [R] Reset | [Q] Keluar",
        (16, y0 + 114),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (165, 180, 200),
        1,
        cv2.LINE_AA,
    )
    return canvas


def run_simulator(args):
    from combined_top_inspector import CombinedTopInspector

    src_path = args.source
    if not src_path or not os.path.exists(src_path):
        src_path = _find_default_video()
    if not src_path or not os.path.exists(src_path):
        src_path = _pick_video_file()
    if not src_path or not os.path.exists(src_path):
        print("[!] Tidak ada file video yang dipilih. Simulator dihentikan.")
        return 1

    print("=" * 84)
    print("🎥 SIMULATOR SUDUT PANDANG (FOV) & MAJU LENSA CCTV — PROGRAM_V2 (DRY-RUN)")
    print(f"   Video Sumber   : {src_path}")
    print(f"   Kamera Sumber  : Logitech MX Brio ({args.source_fov:.0f}° DFOV)")
    print(f"   Target Awal    : {args.fov:.0f}° DFOV | Maju +{args.forward_cm:.0f} cm | Jarak {args.distance_cm:.0f} cm")
    print("   Mode Keamanan  : 100% DRY-RUN (DB OFF, Telegram OFF)")
    print("=" * 84)

    inspector = CombinedTopInspector(
        rib_mode=args.rib_mode,
        device=args.device,
        enable_db=False,
        force_default_on_start=True,
    )

    cap = cv2.VideoCapture(src_path)
    if not cap.isOpened():
        print(f"[!] Gagal membuka video: {src_path}")
        return 1

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if not (5.0 <= vid_fps <= 120.0):
        vid_fps = 30.0

    state = CCTVOpticsState(
        source_dfov_deg=float(args.source_fov),
        target_dfov_deg=float(args.fov),
        working_dist_cm=float(args.distance_cm),
        forward_shift_cm=float(args.forward_cm),
        pitch_shift_pct=float(args.pitch_pct),
        yaw_shift_pct=float(args.yaw_pct),
    )

    win_main = "CCTV FOV & Zoom Simulator — Program_v2 [DRY-RUN]"
    win_ctrl = "Kontrol Optik CCTV (Slider)"
    cv2.namedWindow(win_main, cv2.WINDOW_NORMAL)
    cv2.namedWindow(win_ctrl, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_ctrl, 420, 210)

    def _noop(_v):
        pass

    cv2.createTrackbar("DFOV (deg)", win_ctrl, int(round(state.target_dfov_deg)), 115, _noop)
    cv2.setTrackbarMin("DFOV (deg)", win_ctrl, 45)
    cv2.createTrackbar("Maju (cm)", win_ctrl, int(round(state.forward_shift_cm)), 45, _noop)
    cv2.createTrackbar("Jarak (cm)", win_ctrl, int(round(state.working_dist_cm)), 250, _noop)
    cv2.setTrackbarMin("Jarak (cm)", win_ctrl, 60)
    cv2.createTrackbar("Pitch 50=0%", win_ctrl, int(round(state.pitch_shift_pct + 50)), 75, _noop)
    cv2.setTrackbarMin("Pitch 50=0%", win_ctrl, 25)
    cv2.createTrackbar("Yaw 50=0%", win_ctrl, int(round(state.yaw_shift_pct + 50)), 65, _noop)
    cv2.setTrackbarMin("Yaw 50=0%", win_ctrl, 35)

    def _sync_trackbars_from_state():
        try:
            cv2.setTrackbarPos("DFOV (deg)", win_ctrl, int(np.clip(round(state.target_dfov_deg), 45, 115)))
            cv2.setTrackbarPos("Maju (cm)", win_ctrl, int(np.clip(round(state.forward_shift_cm), 0, 45)))
            cv2.setTrackbarPos("Jarak (cm)", win_ctrl, int(np.clip(round(state.working_dist_cm), 60, 250)))
            cv2.setTrackbarPos("Pitch 50=0%", win_ctrl, int(np.clip(round(state.pitch_shift_pct + 50), 25, 75)))
            cv2.setTrackbarPos("Yaw 50=0%", win_ctrl, int(np.clip(round(state.yaw_shift_pct + 50), 35, 65)))
        except Exception:
            pass

    def _read_trackbars_into_state():
        try:
            state.target_dfov_deg = float(cv2.getTrackbarPos("DFOV (deg)", win_ctrl))
            state.forward_shift_cm = float(cv2.getTrackbarPos("Maju (cm)", win_ctrl))
            state.working_dist_cm = float(cv2.getTrackbarPos("Jarak (cm)", win_ctrl))
            state.pitch_shift_pct = float(cv2.getTrackbarPos("Pitch 50=0%", win_ctrl) - 50)
            state.yaw_shift_pct = float(cv2.getTrackbarPos("Yaw 50=0%", win_ctrl) - 50)
        except Exception:
            pass

    view_mode = "COMPARE"
    is_paused = False
    step_once = False
    cur_frame = None
    cur_idx = 0
    fps_ema = 15.0
    t_prev = time.perf_counter()

    try:
        while True:
            _read_trackbars_into_state()

            if (not is_paused) or step_once or (cur_frame is None):
                ret, frame = cap.read()
                if not ret or frame is None:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    inspector.reset_active_tracking(from_seek=True)
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        break
                cur_frame = frame
                cur_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                step_once = False

            sim_frame, meta = simulate_cctv_frame(cur_frame, state)
            inspect_res = inspector.inspect(sim_frame)

            t_now = time.perf_counter()
            dt = max(1e-4, t_now - t_prev)
            t_prev = t_now
            fps_ema = 0.85 * fps_ema + 0.15 * (1.0 / dt)

            if view_mode == "COMPARE":
                vis = _draw_compare_view(
                    cur_frame,
                    sim_frame,
                    inspect_res,
                    inspector,
                    meta,
                    fps_ema,
                    cur_idx,
                    total_frames,
                    is_paused,
                )
            else:
                vis = inspector.render_combined_dashboard(
                    frame=sim_frame,
                    inspect_result=inspect_res,
                    fps=fps_ema,
                    frame_idx=cur_idx,
                    total_frames=total_frames,
                    is_paused=is_paused,
                )
                cv2.rectangle(vis, (0, 0), (vis.shape[1], 30), (20, 24, 34), -1)
                cv2.putText(
                    vis,
                    f"[SIMULASI CCTV] {meta['target_dfov_deg']:.0f} deg (~{meta['equiv_focal_mm']:.1f}mm) | Maju +{meta['forward_shift_cm']:.0f}cm | "
                    f"Zoom {meta['total_zoom']:.2f}x | {meta['bolt_clip_status']} | [M]: Compare",
                    (12, 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    meta["bolt_clip_color"],
                    1,
                    cv2.LINE_AA,
                )

            cv2.imshow(win_main, vis)
            key = cv2.waitKey(20 if is_paused else 1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in FOV_PRESETS:
                label, deg = FOV_PRESETS[key]
                state.target_dfov_deg = deg
                _sync_trackbars_from_state()
                inspector.reset_active_tracking(from_seek=True)
                print(f"[*] Preset FOV -> {deg:.0f}° ({label})")
            elif key in (ord("w"), ord("W")):
                state.forward_shift_cm = min(45.0, state.forward_shift_cm + 5.0)
                _sync_trackbars_from_state()
                print(f"[*] Bodi CCTV Maju -> +{state.forward_shift_cm:.0f} cm")
            elif key in (ord("s"), ord("S")):
                state.forward_shift_cm = max(0.0, state.forward_shift_cm - 5.0)
                _sync_trackbars_from_state()
                print(f"[*] Bodi CCTV Maju -> +{state.forward_shift_cm:.0f} cm")
            elif key in (ord("t"), ord("T")):
                state.pitch_shift_pct = max(-25.0, state.pitch_shift_pct - 2.0)
                _sync_trackbars_from_state()
            elif key in (ord("g"), ord("G")):
                state.pitch_shift_pct = min(25.0, state.pitch_shift_pct + 2.0)
                _sync_trackbars_from_state()
            elif key in (ord("a"), ord("A")):
                state.yaw_shift_pct = max(-15.0, state.yaw_shift_pct - 2.0)
                _sync_trackbars_from_state()
            elif key in (ord("d"), ord("D")):
                state.yaw_shift_pct = min(15.0, state.yaw_shift_pct + 2.0)
                _sync_trackbars_from_state()
            elif key in (ord("m"), ord("M")):
                view_mode = "DASHBOARD" if view_mode == "COMPARE" else "COMPARE"
                print(f"[*] Mode tampilan -> {view_mode}")
            elif key == 32:
                is_paused = not is_paused
            elif key in (ord("n"), ord("N")):
                is_paused = True
                step_once = True
            elif key in (ord("["), ord("]"), ord("-"), ord("="), ord("+")):
                delta_sec = -10.0 if key == ord("[") else (10.0 if key == ord("]") else (-60.0 if key == ord("-") else 60.0))
                tgt = int(np.clip(cur_idx + round(delta_sec * vid_fps), 0, max(0, total_frames - 1)))
                cap.set(cv2.CAP_PROP_POS_FRAMES, tgt)
                inspector.reset_active_tracking(from_seek=True)
                step_once = True
                print(f"[*] Seek {delta_sec:+.0f}s -> Frame {tgt}/{total_frames}")
            elif key in (ord("k"), ord("K")):
                if hasattr(inspector, "auto_align_rails_instant"):
                    inspector.auto_align_rails_instant(sim_frame)
            elif key in (ord("r"), ord("R")):
                state.target_dfov_deg = state.source_dfov_deg
                state.forward_shift_cm = 0.0
                state.pitch_shift_pct = 0.0
                state.yaw_shift_pct = 0.0
                _sync_trackbars_from_state()
                inspector.reset_counters()
                print("[*] Optik di-reset ke posisi asli (90°, +0 cm) & counter di-reset.")
            elif key in (ord("v"), ord("V")):
                new_vid = _pick_video_file(os.path.dirname(src_path))
                if new_vid:
                    cap.release()
                    src_path = new_vid
                    cap = cv2.VideoCapture(src_path)
                    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
                    inspector.reset_counters()
                    cur_frame = None
                    print(f"[*] Video diganti ke: {src_path}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if hasattr(inspector, "close"):
            inspector.close()
    return 0


def main():
    parser = argparse.ArgumentParser(description="Simulator Sudut Pandang (FOV) & Panjang Maju CCTV — Program_v2")
    parser.add_argument("--source", type=str, default="", help="Path file video sumber (MX Brio 90 deg @ 720p)")
    parser.add_argument("--source-fov", type=float, default=90.0, help="DFOV kamera sumber dalam derajat (default: 90)")
    parser.add_argument("--fov", type=float, default=78.0, help="Target DFOV CCTV awal dalam derajat (default: 78)")
    parser.add_argument("--forward-cm", type=float, default=0.0, help="Jarak maju lensa CCTV akibat bodi/bracket dalam cm (default: 0)")
    parser.add_argument("--distance-cm", type=float, default=120.0, help="Estimasi jarak kamera sumber saat ini ke conveyor dalam cm (default: 120)")
    parser.add_argument("--pitch-pct", type=float, default=0.0, help="Geser pitch vertikal awal dalam persen (-25..25)")
    parser.add_argument("--yaw-pct", type=float, default=0.0, help="Geser yaw horizontal awal dalam persen (-15..15)")
    parser.add_argument("--rib-mode", type=str, default="HYBRID", choices=["HYBRID", "YOLO_ONLY", "DUAL_POLARITY_ONLY"])
    parser.add_argument("--device", type=str, default="auto", help="Device komputasi ('auto', '0', 'cpu')")
    args = parser.parse_args()
    raise SystemExit(run_simulator(args))


if __name__ == "__main__":
    main()
