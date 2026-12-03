#!/usr/bin/env python3
"""
========================================================================================
🚀 STANDALONE CROSS-PLATFORM GUI DIALOG RUNNER (ZERO-CRASH ISOLATION)
========================================================================================
Deskripsi:
  Dialog mandiri terisolasi untuk pemilihan Sumber Kamera & File Video (CAM-01 Top & CAM-02 Side).
  Didesain 100% bebas ketergantungan OpenCV / CUDA / PyTorch untuk mencegah konflik memori
  X11 / GTK (Anti "stack smashing detected") pada Jetson Orin Nano (Ubuntu Linux) dan Windows.

Fitur:
  1. Linux (Jetson Ubuntu): Menggunakan Native GNOME/Ubuntu Zenity sebagai prioritas utama.
     - Mode Dual: Menggunakan zenity --forms untuk menampilkan panel CAM-01 Top dan CAM-02 Side
       secara bersamaan dalam SATU jendela dialog GTK terpadu.
     - 100% kebal dari buffer overflow / glibc stack smashing Tcl/Tk.
  2. Windows: Menggunakan Tkinter murni dengan desain antarmuka modern (Segoe UI).
  3. Protokol Output Ganda: Selalu mencetak RESULT_SOURCE dan RESULT_FILE agar pembaruan
     sumber video selalu berhasil diterapkan seketika pada runner OpenCV.
========================================================================================
"""

import os
import sys
import glob
import shutil
import subprocess
import argparse

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
VIDEO_DIR = os.path.join(PROJECT_ROOT, "Video_Testing")
DISABLED_TOKENS = {"off", "none", "disabled", "nonaktif", "null"}


def _is_disabled_source(val):
    return val is not None and str(val).strip().lower() in DISABLED_TOKENS


def get_available_cameras(max_devices=6):
    """Mendeteksi daftar index webcam tanpa memblokir / mengimpor OpenCV DirectShow."""
    if sys.platform.startswith("win"):
        # Hindari cv2.VideoCapture(i, CAP_DSHOW) sinkron sebelum Tkinter tampil karena
        # dapat macet/timeout saat proses induk OpenCV sedang aktif di Windows.
        return list(range(min(max_devices, 4)))

    cams = []
    nodes = sorted(glob.glob("/dev/video[0-9]*"))
    for node in nodes:
        try:
            idx = int(os.path.basename(node).replace("video", ""))
            if idx < max_devices and idx not in cams:
                cams.append(idx)
        except ValueError:
            pass
    if not cams:
        cams = [0, 1, 2, 3]
    return cams


def has_zenity():
    """Mengecek apakah utilitas native GNOME/Ubuntu 'zenity' tersedia di Linux."""
    return sys.platform.startswith("linux") and shutil.which("zenity") is not None


# ======================================================================================
# STRATEGI 1: ZENITY RUNNER (NATIVE UBUNTU LINUX GTK - 100% ZERO CRASH & UNIFIED FORMS)
# ======================================================================================

def _pick_zenity_file(title="Pilih File Video"):
    """Helper untuk membuka file picker Zenity."""
    cmd_f = [
        "zenity",
        "--file-selection",
        f"--title={title}",
        f"--filename={VIDEO_DIR}/",
        "--file-filter=File Video | *.mp4 *.avi *.mkv *.mov *.wmv",
        "--file-filter=Semua File | *"
    ]
    try:
        rf = subprocess.run(cmd_f, stdout=subprocess.PIPE, text=True)
        if rf.returncode == 0 and rf.stdout.strip():
            sel = rf.stdout.strip()
            if os.path.exists(sel):
                return os.path.abspath(sel)
    except Exception:
        pass
    return None


def run_zenity_file(title="Pilih File Video", initial_dir=None):
    """Membuka file dialog native Ubuntu GNOME via Zenity."""
    init_d = initial_dir if (initial_dir and os.path.exists(initial_dir)) else VIDEO_DIR
    cmd = [
        "zenity",
        "--file-selection",
        f"--title={title}",
        f"--filename={init_d}/",
        "--file-filter=File Video | *.mp4 *.avi *.mkv *.mov *.wmv",
        "--file-filter=Semua File | *"
    ]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode == 0:
            selected = res.stdout.strip()
            if selected and os.path.exists(selected):
                norm_p = os.path.abspath(selected)
                print(f"RESULT_FILE:{norm_p}")
                print(f"RESULT_SOURCE:{norm_p}")
                return True
    except Exception as e:
        sys.stderr.write(f"[Zenity] Error file dialog: {e}\n")
    return False


def run_zenity_source(title="Pilih Sumber Kamera / Video", default_source=None):
    """Membuka dialog visual pemilihan input kamera/video via Zenity."""
    cams = get_available_cameras()
    is_default_cam = str(default_source).strip().isdigit() if default_source else False
    def_cam_idx = int(default_source) if is_default_cam else (cams[0] if cams else 0)

    cmd = [
        "zenity",
        "--list",
        "--radiolist",
        f"--title={title}",
        "--text=Pilih salah satu sumber input pengujian:",
        "--column=Pilih",
        "--column=ID / Tipe",
        "--column=Keterangan",
        "--width=520",
        "--height=380"
    ]

    for c in cams:
        is_sel = "TRUE" if (is_default_cam and c == def_cam_idx) else ("FALSE" if is_default_cam else ("TRUE" if c == cams[0] else "FALSE"))
        cmd.extend([is_sel, f"CAM_{c}", f"Live USB Webcam #{c}"])

    file_label = f"File Video: {os.path.basename(str(default_source))}" if (default_source and not is_default_cam) else "Pilih File Rekaman Video Baru..."
    cmd.extend(["FALSE", "FILE", file_label])

    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode == 0:
            choice = res.stdout.strip()
            if choice.startswith("CAM_"):
                cam_id = choice.replace("CAM_", "")
                print(f"RESULT_SOURCE:{cam_id}")
                print(f"RESULT_FILE:{cam_id}")
                return True
            elif choice == "FILE":
                sel = _pick_zenity_file(title=title)
                if sel:
                    print(f"RESULT_SOURCE:{sel}")
                    print(f"RESULT_FILE:{sel}")
                    return True
    except Exception as e:
        sys.stderr.write(f"[Zenity] Error source dialog: {e}\n")
    return False


def run_zenity_dual(
    default_top=None,
    default_side=None,
    side_id="CAM-02",
    default_mode="dual",
    default_sched_mode="continuous",
    default_sched_interval=60.0,
    default_sched_active=15.0,
    default_sched_anchor=0.0,
    default_sched_slots="",
):
    """
    Membuka pengaturan dual camera terpadu menggunakan Zenity --forms.
    Menampilkan pilihan CAM-01 Top, CAM-02 Side, Mode Operasional, dan Jadwal Deteksi dalam SATU dialog GTK.
    """
    cams = get_available_cameras()

    # Opsi dropdown untuk CAM-01 Top
    top_is_off = _is_disabled_source(default_top)
    top_def_label = "Tetap (Nonaktif)" if top_is_off else f"Tetap ({os.path.basename(str(default_top)) if default_top else 'Default'})"
    top_options = [top_def_label]
    for c in cams:
        top_options.append(f"Webcam #{c}")
    top_options.append("Pilih File Video Baru...")
    top_options.append("Nonaktif (Matikan CAM-01)")
    top_combo_str = "|".join(top_options)

    # Opsi dropdown untuk CAM-02 Side
    side_is_off = _is_disabled_source(default_side)
    side_def_label = "Tetap (Nonaktif)" if side_is_off else f"Tetap ({os.path.basename(str(default_side)) if default_side else 'Default'})"
    side_options = [side_def_label]
    for c in cams:
        side_options.append(f"Webcam #{c}")
    side_options.append("Pilih File Video Baru...")
    side_options.append(f"Nonaktif (Matikan {side_id})")
    side_combo_str = "|".join(side_options)

    cur_mode = default_mode if default_mode in ("dual", "opencv", "web", "headless") else "dual"
    mode_map = {
        "dual": "dual (2 Jendela GUI OpenCV + WebSocket)",
        "opencv": "opencv (Hanya 2 Jendela HUD OpenCV, Tanpa WebSocket)",
        "web": "web (Tanpa GUI OpenCV, Hybrid WS 3-Kam)",
        "headless": "headless (Tanpa GUI OpenCV)",
    }
    ordered_modes = [cur_mode] + [m for m in ("dual", "opencv", "web", "headless") if m != cur_mode]
    mode_combo_str = "|".join(mode_map[m] for m in ordered_modes)

    cur_smode = str(default_sched_mode or "continuous").strip().lower()
    if cur_smode not in ("continuous", "periodic", "slots"):
        cur_smode = "continuous"
    smode_map = {
        "continuous": "continuous (Terus-Menerus 24/7)",
        "periodic": f"periodic (Berdurasi {default_sched_active:g}m tiap {default_sched_interval:g}m)",
        "slots": "slots (Slot Jam Khusus HH:MM-HH:MM)",
    }
    ordered_smodes = [cur_smode] + [m for m in ("continuous", "periodic", "slots") if m != cur_smode]
    smode_combo_str = "|".join(smode_map[m] for m in ordered_smodes)

    cmd = [
        "zenity",
        "--forms",
        f"--title=🎥 Pengaturan Dual Kamera, Mode & Jadwal (CAM-01 Top & {side_id} Side)",
        "--text=Atur sumber input, mode operasional, dan jadwal durasi deteksi AI:",
        "--separator=:::",
        f"--add-combo=[CAM-01 TOP] Plat & Sirip Rib",
        f"--combo-values={top_combo_str}",
        f"--add-combo=[{side_id} SIDE] Baut & Pin",
        f"--combo-values={side_combo_str}",
        "--add-combo=[MODE] Mode Operasional",
        f"--combo-values={mode_combo_str}",
        "--add-combo=[JADWAL AI] Mode Deteksi",
        f"--combo-values={smode_combo_str}",
        f"--add-entry=[JADWAL] Interval/Aktif/Menit (ex: {default_sched_interval:g}/{default_sched_active:g}/{default_sched_anchor:g})",
        f"--add-entry=[JADWAL SLOTS] Daftar Jam (ex: {default_sched_slots or '08:00-08:15,09:00-09:15'})",
        "--width=620"
    ]

    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode == 0:
            output = res.stdout.strip()
            parts = output.split(":::")
            ch_top = parts[0].strip() if len(parts) > 0 else ""
            ch_side = parts[1].strip() if len(parts) > 1 else ""
            ch_mode = parts[2].strip() if len(parts) > 2 else ""
            ch_smode = parts[3].strip() if len(parts) > 3 else ""
            ch_periodic = parts[4].strip() if len(parts) > 4 else ""
            ch_slots = parts[5].strip() if len(parts) > 5 else ""

            # 1. Resolusi Sumber CAM-01 Top
            final_top = "OFF" if top_is_off else (str(default_top) if default_top else "0")
            if ch_top.startswith("Webcam #"):
                final_top = ch_top.replace("Webcam #", "").strip()
            elif ch_top == "Pilih File Video Baru...":
                f_top = _pick_zenity_file(title="Pilih File Video [CAM-01 TOP]")
                if f_top:
                    final_top = f_top
            elif ch_top.startswith("Nonaktif"):
                final_top = "OFF"
            elif ch_top == top_def_label:
                final_top = "OFF" if top_is_off else (str(default_top) if default_top else "0")

            # 2. Resolusi Sumber Side
            final_side = "OFF" if side_is_off else (str(default_side) if default_side else "1")
            if ch_side.startswith("Webcam #"):
                final_side = ch_side.replace("Webcam #", "").strip()
            elif ch_side == "Pilih File Video Baru...":
                f_side = _pick_zenity_file(title=f"Pilih File Video [{side_id} SIDE]")
                if f_side:
                    final_side = f_side
            elif ch_side.startswith("Nonaktif"):
                final_side = "OFF"
            elif ch_side == side_def_label:
                final_side = "OFF" if side_is_off else (str(default_side) if default_side else "1")

            # Cegah kedua kamera nonaktif bersamaan
            if _is_disabled_source(final_top) and _is_disabled_source(final_side):
                final_top = str(default_top) if (default_top and not top_is_off) else "DEFAULT"

            final_mode = cur_mode
            if ch_mode:
                final_mode = ch_mode.split(" ", 1)[0].strip().lower()
                if final_mode not in ("dual", "opencv", "web", "headless"):
                    final_mode = cur_mode

            final_smode = cur_smode
            if ch_smode:
                cand_sm = ch_smode.split(" ", 1)[0].strip().lower()
                if cand_sm in ("continuous", "periodic", "slots"):
                    final_smode = cand_sm

            final_interval = float(default_sched_interval)
            final_active = float(default_sched_active)
            final_anchor = float(default_sched_anchor)
            if ch_periodic:
                p_nums = [x.strip() for x in ch_periodic.replace(",", "/").split("/") if x.strip()]
                try:
                    if len(p_nums) >= 1:
                        final_interval = float(p_nums[0])
                    if len(p_nums) >= 2:
                        final_active = float(p_nums[1])
                    if len(p_nums) >= 3:
                        final_anchor = float(p_nums[2])
                except ValueError:
                    pass
            final_slots = ch_slots if ch_slots else str(default_sched_slots or "")

            if final_top:
                print(f"RESULT_DUAL_TOP:{final_top}")
            if final_side:
                print(f"RESULT_DUAL_SIDE:{final_side}")
            print(f"RESULT_DUAL_MODE:{final_mode}")
            print(f"RESULT_SCHED_MODE:{final_smode}")
            print(f"RESULT_SCHED_INTERVAL:{final_interval:g}")
            print(f"RESULT_SCHED_ACTIVE:{final_active:g}")
            print(f"RESULT_SCHED_ANCHOR:{final_anchor:g}")
            print(f"RESULT_SCHED_SLOTS:{final_slots}")
            return True
    except Exception as e:
        sys.stderr.write(f"[Zenity Dual] Error: {e}\n")
    return False


# ======================================================================================
# STRATEGI 2: TKINTER RUNNER (STANDALONE UNTUK WINDOWS & LINUX NON-ZENITY)
# ======================================================================================

def run_tkinter_file(title="Pilih File Video", initial_dir=None):
    """Membuka dialog file explorer menggunakan Tkinter murni."""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    if sys.platform.startswith("win"):
        try:
            root.attributes("-topmost", True)
            root.lift()
            root.focus_force()
            root.after(150, lambda: (root.lift(), root.focus_force()))
        except Exception:
            pass

    init_d = initial_dir if (initial_dir and os.path.exists(initial_dir)) else VIDEO_DIR
    fp = filedialog.askopenfilename(
        parent=root,
        title=title,
        initialdir=init_d,
        filetypes=[
            ("File Video (*.mp4;*.avi;*.mkv;*.mov;*.wmv)", "*.mp4 *.avi *.mkv *.mov *.wmv"),
            ("Semua File (*.*)", "*.*")
        ]
    )
    try:
        root.destroy()
    except Exception:
        pass

    if fp and os.path.exists(fp):
        norm_p = os.path.abspath(fp)
        print(f"RESULT_FILE:{norm_p}")
        print(f"RESULT_SOURCE:{norm_p}")
        return True
    return False


def run_tkinter_source(title="Pilih Sumber Kamera / Video", default_source=None):
    """Dialog pemilihan sumber kamera/video menggunakan Tkinter."""
    import tkinter as tk
    from tkinter import filedialog

    cams = get_available_cameras()
    root = tk.Tk()
    root.title(title)

    if sys.platform.startswith("win"):
        try:
            root.attributes("-topmost", True)
            root.lift()
            root.focus_force()
            root.after(150, lambda: (root.lift(), root.focus_force()))
        except Exception:
            pass

    root.geometry("500x420")
    root.minsize(450, 380)

    f_fam = "Segoe UI" if sys.platform.startswith("win") else "DejaVu Sans"
    f_title = (f_fam, 11, "bold")
    f_sec = (f_fam, 10, "bold")
    f_reg = (f_fam, 9)

    selected_result = {"val": default_source}

    lbl_info = tk.Label(root, text=f"🎥 {title}", font=f_title, pady=10)
    lbl_info.pack()

    frame_options = tk.LabelFrame(root, text="Pilihan Sumber Input", font=f_sec, padx=15, pady=10)
    frame_options.pack(fill="both", expand=True, padx=15, pady=5)

    is_default_cam = str(default_source).strip().isdigit() if default_source else False
    var_choice = tk.StringVar(master=root, value="webcam" if is_default_cam else "file")
    default_cam_idx = int(default_source) if is_default_cam else (cams[0] if cams else 0)
    var_cam_idx = tk.IntVar(master=root, value=default_cam_idx)

    root.var_choice = var_choice
    root.var_cam_idx = var_cam_idx

    rb_cam = tk.Radiobutton(frame_options, text="Gunakan Perangkat Live Webcam USB:", variable=var_choice, value="webcam", font=(f_fam, 9, "bold"))
    rb_cam.pack(anchor="w", pady=(0, 4))

    frame_cams = tk.Frame(frame_options, padx=20)
    frame_cams.pack(fill="x", pady=2)
    candidate_cams = sorted(list(set(cams + [0, 1, 2, 3])))
    for c_idx in candidate_cams:
        tag = " (Aktif)" if c_idx in cams else ""
        tk.Radiobutton(frame_cams, text=f"Webcam #{c_idx}{tag}", variable=var_cam_idx, value=c_idx, command=lambda: var_choice.set("webcam"), font=f_reg).pack(anchor="w", pady=2)

    rb_file = tk.Radiobutton(frame_options, text="Gunakan File Rekaman Video:", variable=var_choice, value="file", font=(f_fam, 9, "bold"))
    rb_file.pack(anchor="w", pady=(12, 4))

    lbl_file_path = tk.Label(
        frame_options,
        text=os.path.basename(str(default_source)) if (default_source and not is_default_cam) else "(Belum memilih file)",
        font=(f_fam, 8, "italic"),
        fg="#555555"
    )
    lbl_file_path.pack(anchor="w", padx=20)

    file_selected_path = {"path": str(default_source) if (default_source and not is_default_cam) else None}

    def on_browse():
        var_choice.set("file")
        f = filedialog.askopenfilename(
            parent=root,
            title="Pilih File Video Pengujian",
            initialdir=VIDEO_DIR,
            filetypes=[
                ("File Video (*.mp4;*.avi;*.mkv;*.mov;*.wmv)", "*.mp4 *.avi *.mkv *.mov *.wmv"),
                ("Semua File (*.*)", "*.*")
            ]
        )
        if f:
            file_selected_path["path"] = os.path.abspath(f)
            lbl_file_path.config(text=os.path.basename(f), fg="blue")

    btn_browse = tk.Button(frame_options, text="📁 Buka File Explorer...", command=on_browse, font=f_reg)
    btn_browse.pack(anchor="w", padx=20, pady=4)

    def on_ok():
        if var_choice.get() == "webcam":
            selected_result["val"] = str(var_cam_idx.get())
        else:
            if file_selected_path["path"]:
                selected_result["val"] = str(file_selected_path["path"])
            else:
                selected_result["val"] = default_source
        root.destroy()

    frame_btn = tk.Frame(root, pady=10)
    frame_btn.pack(side="bottom", fill="x", padx=15)
    tk.Button(frame_btn, text="Pilih Sumber Ini", bg="#007acc", fg="white", font=(f_fam, 9, "bold"), width=15, command=on_ok).pack(side="right", padx=5)
    tk.Button(frame_btn, text="Batal", font=f_reg, width=10, command=root.destroy).pack(side="right")

    root.mainloop()
    if selected_result["val"]:
        val_str = str(selected_result["val"])
        print(f"RESULT_SOURCE:{val_str}")
        print(f"RESULT_FILE:{val_str}")
        return True
    return False


def run_tkinter_dual(
    default_top=None,
    default_side=None,
    side_id="CAM-02",
    default_mode="dual",
    default_sched_mode="continuous",
    default_sched_interval=60.0,
    default_sched_active=15.0,
    default_sched_anchor=0.0,
    default_sched_slots="",
    default_cctv_fov=90.0,
    default_cctv_forward_cm=0.0,
    default_cctv_distance_cm=120.0,
    default_raw_rec=False,
    default_raw_rec_seg_min=15.0,
):
    """
    Dialog visual pengaturan dual camera terpadu (CAM-01 Top, CAM-02 Side, Mode Operasional & Jadwal Deteksi AI).
    Tampilan bawaan untuk Windows.
    """
    import tkinter as tk
    from tkinter import filedialog, messagebox

    cams = get_available_cameras()
    root = tk.Tk()
    root.title(f"Pengaturan Dual Kamera, Mode & Jadwal (CAM-01 Top & {side_id} Side)")

    if sys.platform.startswith("win"):
        try:
            root.attributes("-topmost", True)
            root.lift()
            root.focus_force()
            root.after(150, lambda: (root.lift(), root.focus_force()))
        except Exception:
            pass

    screen_w = root.winfo_screenwidth()
    screen_h = root.winfo_screenheight()
    win_w = min(700, max(580, screen_w - 80))
    win_h = min(520, max(380, int(screen_h * 0.64)))
    pos_x = max(0, (screen_w - win_w) // 2)
    pos_y = max(0, (screen_h - win_h) // 2 - 20)
    root.geometry(f"{win_w}x{win_h}+{pos_x}+{pos_y}")
    root.minsize(560, 380)

    f_fam = "Segoe UI" if sys.platform.startswith("win") else "DejaVu Sans"
    f_title = (f_fam, 11, "bold")
    f_sec = (f_fam, 9, "bold")
    f_reg = (f_fam, 9)
    f_sm = (f_fam, 8)

    init_mode = default_mode if default_mode in ("dual", "opencv", "web", "headless") else "dual"
    init_smode = str(default_sched_mode or "continuous").strip().lower()
    if init_smode not in ("continuous", "periodic", "slots"):
        init_smode = "continuous"

    res = {
        "top": default_top,
        "side": default_side,
        "mode": init_mode,
        "sched_mode": init_smode,
        "sched_interval": float(default_sched_interval if default_sched_interval is not None else 60.0),
        "sched_active": float(default_sched_active if default_sched_active is not None else 15.0),
        "sched_anchor": float(default_sched_anchor if default_sched_anchor is not None else 0.0),
        "sched_slots": str(default_sched_slots or ""),
        "cctv_fov": float(default_cctv_fov if default_cctv_fov is not None else 90.0),
        "cctv_forward_cm": float(default_cctv_forward_cm if default_cctv_forward_cm is not None else 0.0),
        "cctv_distance_cm": float(default_cctv_distance_cm if default_cctv_distance_cm is not None else 120.0),
        "raw_rec": bool(default_raw_rec),
        "raw_rec_seg_min": float(default_raw_rec_seg_min if default_raw_rec_seg_min is not None else 15.0),
    }

    # --- HEADER TETAP (STICKY TOP) ---
    f_header = tk.Frame(root, pady=4)
    f_header.pack(side="top", fill="x")
    lbl_t = tk.Label(f_header, text="🎥 PENGATURAN KAMERA, MODE & JADWAL DETEKSI", font=f_title, pady=2)
    lbl_t.pack()
    lbl_sub = tk.Label(
        f_header,
        text=f"Webcam terdeteksi: {len(cams)} perangkat ({', '.join(['#'+str(c) for c in cams]) if cams else 'Tidak ada'}) • Gulir (scroll) untuk melihat semua opsi",
        font=(f_fam, 8, "italic"),
        fg="#444444"
    )
    lbl_sub.pack(pady=(0, 2))
    tk.Frame(root, height=1, bg="#d4d4d8").pack(side="top", fill="x")

    # --- CONTAINER FOOTER (DI-PACK LEBIH DULU AGAR SELALU TERLIHAT) ---
    f_bottom_wrap = tk.Frame(root)
    f_bottom_wrap.pack(side="bottom", fill="x")
    tk.Frame(f_bottom_wrap, height=1, bg="#d4d4d8").pack(side="top", fill="x")
    f_bottom = tk.Frame(f_bottom_wrap, pady=8)
    f_bottom.pack(side="top", fill="x", padx=14)

    # --- AREA KONTEN SCROLLABLE (TENGAH) ---
    f_scroll_wrap = tk.Frame(root)
    f_scroll_wrap.pack(side="top", fill="both", expand=True)

    scroll_canvas = tk.Canvas(f_scroll_wrap, highlightthickness=0, bd=0)
    v_scrollbar = tk.Scrollbar(f_scroll_wrap, orient="vertical", command=scroll_canvas.yview)
    scroll_canvas.configure(yscrollcommand=v_scrollbar.set)

    v_scrollbar.pack(side="right", fill="y")
    scroll_canvas.pack(side="left", fill="both", expand=True)

    scroll_content = tk.Frame(scroll_canvas, pady=6)
    scroll_win_id = scroll_canvas.create_window((0, 0), window=scroll_content, anchor="nw")

    def _sync_scroll_region(_event=None):
        try:
            scroll_canvas.configure(scrollregion=scroll_canvas.bbox("all"))
        except Exception:
            pass

    def _sync_content_width(event):
        try:
            scroll_canvas.itemconfigure(scroll_win_id, width=event.width)
        except Exception:
            pass

    def _on_mousewheel(event):
        try:
            if not scroll_canvas.winfo_exists():
                return
            bbox = scroll_canvas.bbox("all")
            if not bbox:
                return
            content_h = bbox[3] - bbox[1]
            view_h = scroll_canvas.winfo_height()
            if content_h <= view_h:
                return
            if getattr(event, "num", None) == 4:
                scroll_canvas.yview_scroll(-1, "units")
            elif getattr(event, "num", None) == 5:
                scroll_canvas.yview_scroll(1, "units")
            elif getattr(event, "delta", 0) != 0:
                step = -1 if event.delta > 0 else 1
                scroll_canvas.yview_scroll(step * max(1, abs(int(event.delta / 120))), "units")
        except Exception:
            pass

    scroll_content.bind("<Configure>", _sync_scroll_region)
    scroll_canvas.bind("<Configure>", _sync_content_width)
    root.bind_all("<MouseWheel>", _on_mousewheel)
    root.bind_all("<Button-4>", _on_mousewheel)
    root.bind_all("<Button-5>", _on_mousewheel)

    # --- PANEL TOP ---
    f_top = tk.LabelFrame(scroll_content, text="[CAM-01 TOP] Deteksi Plat Slat, Bilah Rib & Bolt (LH/RH)", font=f_sec, padx=10, pady=4)
    f_top.pack(fill="x", padx=12, pady=4)

    is_top_off = _is_disabled_source(default_top)
    is_top_cam = (not is_top_off) and (str(default_top).strip().isdigit() if default_top else False)
    init_top_choice = "off" if is_top_off else ("webcam" if (is_top_cam or (cams and not default_top)) else "file")
    var_top_choice = tk.StringVar(master=root, value=init_top_choice)
    var_top_cam = tk.IntVar(master=root, value=int(default_top) if is_top_cam else (cams[0] if cams else 0))
    top_file_path = {"path": str(default_top) if (default_top and not is_top_cam and not is_top_off) else None}

    candidate_cams = sorted(list(set(cams + [0, 1, 2, 3])))
    f_top_cams = tk.Frame(f_top)
    f_top_cams.pack(fill="x")
    tk.Radiobutton(f_top_cams, text="Webcam:", variable=var_top_choice, value="webcam", font=(f_fam, 9, "bold")).pack(side="left")
    for c_idx in candidate_cams:
        tk.Radiobutton(f_top_cams, text=f"Cam #{c_idx}", variable=var_top_cam, value=c_idx, command=lambda: var_top_choice.set("webcam"), font=f_reg).pack(side="left", padx=6)

    f_top_file = tk.Frame(f_top, pady=2)
    f_top_file.pack(fill="x")
    tk.Radiobutton(f_top_file, text="File Video:", variable=var_top_choice, value="file", font=(f_fam, 9, "bold")).pack(side="left")
    lbl_top_fname = tk.Label(f_top_file, text=os.path.basename(str(top_file_path["path"])) if top_file_path["path"] else "(Default Video)", font=f_sm, fg="#0055aa")
    lbl_top_fname.pack(side="left", padx=6)

    def browse_top():
        var_top_choice.set("file")
        f = filedialog.askopenfilename(parent=root, title="Pilih Video CAM-01 Top", initialdir=VIDEO_DIR)
        if f:
            top_file_path["path"] = os.path.abspath(f)
            lbl_top_fname.config(text=os.path.basename(f), fg="blue")

    tk.Button(f_top_file, text="Pilih...", command=browse_top, font=f_sm).pack(side="right")

    f_top_off = tk.Frame(f_top, pady=1)
    f_top_off.pack(fill="x")
    tk.Radiobutton(
        f_top_off,
        text="Nonaktif (Matikan CAM-01 Top — Hemat CPU/GPU)",
        variable=var_top_choice,
        value="off",
        font=(f_fam, 9, "bold"),
        fg="#b91c1c",
    ).pack(side="left")

    # --- PANEL SIDE ---
    f_side = tk.LabelFrame(scroll_content, text=f"[{side_id} SIDE] Deteksi Outer Pin Samping", font=f_sec, padx=10, pady=4)
    f_side.pack(fill="x", padx=12, pady=4)

    is_side_off = _is_disabled_source(default_side)
    is_side_cam = (not is_side_off) and (str(default_side).strip().isdigit() if default_side else False)
    init_side_choice = "off" if is_side_off else ("webcam" if (is_side_cam or (len(cams) >= 2 and not default_side)) else "file")
    var_side_choice = tk.StringVar(master=root, value=init_side_choice)
    default_side_idx = int(default_side) if is_side_cam else (cams[1] if len(cams) >= 2 else (cams[0] if cams else 0))
    var_side_cam = tk.IntVar(master=root, value=default_side_idx)
    side_file_path = {"path": str(default_side) if (default_side and not is_side_cam and not is_side_off) else None}

    f_side_cams = tk.Frame(f_side)
    f_side_cams.pack(fill="x")
    tk.Radiobutton(f_side_cams, text="Webcam:", variable=var_side_choice, value="webcam", font=(f_fam, 9, "bold")).pack(side="left")
    for c_idx in candidate_cams:
        tk.Radiobutton(f_side_cams, text=f"Cam #{c_idx}", variable=var_side_cam, value=c_idx, command=lambda: var_side_choice.set("webcam"), font=f_reg).pack(side="left", padx=6)

    f_side_file = tk.Frame(f_side, pady=2)
    f_side_file.pack(fill="x")
    tk.Radiobutton(f_side_file, text="File Video:", variable=var_side_choice, value="file", font=(f_fam, 9, "bold")).pack(side="left")
    lbl_side_fname = tk.Label(f_side_file, text=os.path.basename(str(side_file_path["path"])) if side_file_path["path"] else "(Default Video)", font=f_sm, fg="#0055aa")
    lbl_side_fname.pack(side="left", padx=6)

    def browse_side():
        var_side_choice.set("file")
        f = filedialog.askopenfilename(parent=root, title=f"Pilih Video {side_id} Side", initialdir=VIDEO_DIR)
        if f:
            side_file_path["path"] = os.path.abspath(f)
            lbl_side_fname.config(text=os.path.basename(f), fg="blue")

    tk.Button(f_side_file, text="Pilih...", command=browse_side, font=f_sm).pack(side="right")

    f_side_off = tk.Frame(f_side, pady=1)
    f_side_off.pack(fill="x")
    tk.Radiobutton(
        f_side_off,
        text=f"Nonaktif (Matikan {side_id} Side — Hemat CPU/GPU)",
        variable=var_side_choice,
        value="off",
        font=(f_fam, 9, "bold"),
        fg="#b91c1c",
    ).pack(side="left")

    # --- PANEL MODE OPERASIONAL ---
    f_mode = tk.LabelFrame(scroll_content, text="[MODE OPERASIONAL] Tampilan & Arsitektur Streaming", font=f_sec, padx=10, pady=4)
    f_mode.pack(fill="x", padx=12, pady=4)

    var_mode = tk.StringVar(master=root, value=init_mode)
    tk.Radiobutton(f_mode, text="Dual GUI + Web (dual) — 2 Jendela OpenCV + WebSocket", variable=var_mode, value="dual", font=f_reg, anchor="w").pack(fill="x")
    tk.Radiobutton(f_mode, text="OpenCV HUD Only (opencv) — Hanya 2 Jendela OpenCV (Tanpa WebSocket)", variable=var_mode, value="opencv", font=f_reg, anchor="w").pack(fill="x")
    tk.Radiobutton(f_mode, text="Web Dashboard Only (web) — Tanpa GUI Desktop (Hybrid + WebSocket 3-Kamera)", variable=var_mode, value="web", font=f_reg, anchor="w").pack(fill="x")
    tk.Radiobutton(f_mode, text="Headless (headless) — Tanpa GUI Desktop (Murni Inferensi)", variable=var_mode, value="headless", font=f_reg, anchor="w").pack(fill="x")

    # --- PANEL JADWAL DETEKSI AI (DURASI & SIKLUS) ---
    f_sched = tk.LabelFrame(scroll_content, text="[JADWAL DETEKSI AI] Pengaturan Durasi & Waktu Aktif", font=f_sec, padx=10, pady=5)
    f_sched.pack(fill="x", padx=12, pady=4)

    var_sched_mode = tk.StringVar(master=root, value=init_smode)
    var_sched_interval = tk.StringVar(master=root, value=f"{res['sched_interval']:g}")
    var_sched_active = tk.StringVar(master=root, value=f"{res['sched_active']:g}")
    var_sched_anchor = tk.StringVar(master=root, value=f"{res['sched_anchor']:g}")
    var_sched_slots = tk.StringVar(master=root, value=res["sched_slots"] or "08:00-08:15,09:00-09:15")

    f_smode_row = tk.Frame(f_sched)
    f_smode_row.pack(fill="x")
    tk.Radiobutton(f_smode_row, text="Terus 24/7", variable=var_sched_mode, value="continuous", font=f_reg).pack(side="left", padx=(0, 10))
    tk.Radiobutton(f_smode_row, text="Berdurasi Periodik (Rekomendasi)", variable=var_sched_mode, value="periodic", font=(f_fam, 9, "bold")).pack(side="left", padx=(0, 10))
    tk.Radiobutton(f_smode_row, text="Slot Jam Khusus", variable=var_sched_mode, value="slots", font=f_reg).pack(side="left")

    f_per_row = tk.Frame(f_sched, pady=3)
    f_per_row.pack(fill="x")
    tk.Label(f_per_row, text="Setiap (menit):", font=f_sm).pack(side="left")
    ent_interval = tk.Entry(f_per_row, textvariable=var_sched_interval, width=6, font=f_reg, justify="center")
    ent_interval.pack(side="left", padx=(4, 12))

    tk.Label(f_per_row, text="Aktif Deteksi (menit):", font=f_sm).pack(side="left")
    ent_active = tk.Entry(f_per_row, textvariable=var_sched_active, width=6, font=f_reg, justify="center")
    ent_active.pack(side="left", padx=(4, 12))

    tk.Label(f_per_row, text="Mulai Menit (0-59):", font=f_sm).pack(side="left")
    ent_anchor = tk.Entry(f_per_row, textvariable=var_sched_anchor, width=5, font=f_reg, justify="center")
    ent_anchor.pack(side="left", padx=(4, 0))

    f_slot_row = tk.Frame(f_sched, pady=2)
    f_slot_row.pack(fill="x")
    tk.Label(f_slot_row, text="Slot Jam (HH:MM-HH:MM):", font=f_sm).pack(side="left")
    ent_slots = tk.Entry(f_slot_row, textvariable=var_sched_slots, font=f_sm)
    ent_slots.pack(side="left", fill="x", expand=True, padx=(6, 0))

    lbl_sched_preview = tk.Label(f_sched, text="", font=(f_fam, 8, "italic"), fg="#0055aa", anchor="w")
    lbl_sched_preview.pack(fill="x", pady=(2, 0))

    def _update_sched_preview(*_args):
        sm = var_sched_mode.get()
        if sm == "continuous":
            ent_interval.config(state="disabled")
            ent_active.config(state="disabled")
            ent_anchor.config(state="disabled")
            ent_slots.config(state="disabled")
            lbl_sched_preview.config(text="Preview: AI mendeteksi terus-menerus 24/7 tanpa jeda standby.")
        elif sm == "periodic":
            ent_interval.config(state="normal")
            ent_active.config(state="normal")
            ent_anchor.config(state="normal")
            ent_slots.config(state="disabled")
            try:
                iv = max(1.0, float(var_sched_interval.get()))
                ac = max(0.1, float(var_sched_active.get()))
                an = max(0.0, float(var_sched_anchor.get())) % 60.0
                an_i = int(round(an))
                end_m = int(round((an + ac) % 60))
                end_h_add = int((an + ac) // 60)
                stby_m = max(0.0, iv - ac)
                lbl_sched_preview.config(
                    text=f"Preview: Aktif {ac:g}m tiap {iv:g}m (Standby {stby_m:g}m) — mis. 08:{an_i:02d}-{8+end_h_add:02d}:{end_m:02d}, 09:{an_i:02d}-..."
                )
            except ValueError:
                lbl_sched_preview.config(text="Preview: Masukkan angka menit yang valid (contoh: 60 / 15 / 0).")
        else:
            ent_interval.config(state="disabled")
            ent_active.config(state="disabled")
            ent_anchor.config(state="disabled")
            ent_slots.config(state="normal")
            lbl_sched_preview.config(text=f"Preview Slot: {var_sched_slots.get().strip() or '(kosong -> fallback 24/7)'}")

    var_sched_mode.trace_add("write", _update_sched_preview)
    var_sched_interval.trace_add("write", _update_sched_preview)
    var_sched_active.trace_add("write", _update_sched_preview)
    var_sched_anchor.trace_add("write", _update_sched_preview)
    var_sched_slots.trace_add("write", _update_sched_preview)
    _update_sched_preview()

    # Opsi Rekam Video Mentah CAM-01 (Pure Raw MP4 tanpa overlay AI saat jadwal AKTIF)
    var_raw_rec = tk.BooleanVar(master=root, value=bool(res["raw_rec"]))
    var_raw_rec_seg = tk.StringVar(master=root, value=f"{res['raw_rec_seg_min']:g}")
    f_raw_row = tk.Frame(f_sched, pady=3)
    f_raw_row.pack(fill="x")
    tk.Checkbutton(
        f_raw_row,
        text="Rekam Video Mentah CAM-01 (Pure Raw MP4 tanpa overlay saat jadwal AKTIF)",
        variable=var_raw_rec,
        font=(f_fam, 8, "bold"),
        fg="#0f766e",
    ).pack(side="left")
    tk.Label(f_raw_row, text="Segmen (m):", font=f_sm).pack(side="left", padx=(8, 2))
    ent_raw_seg = tk.Entry(f_raw_row, textvariable=var_raw_rec_seg, width=4, font=f_sm, justify="center")
    ent_raw_seg.pack(side="left")
    root.var_raw_rec = var_raw_rec

    # --- PANEL SIMULASI SUDUT PANDANG CCTV CAM-01 (OPSIONAL) ---
    import math as _math
    f_cctv = tk.LabelFrame(
        scroll_content,
        text="[SIMULASI SUDUT CCTV CAM-01] Evaluasi FOV & Panjang Maju (Sumber: MX Brio 90°)",
        font=f_sec,
        padx=10,
        pady=5,
    )
    f_cctv.pack(fill="x", padx=12, pady=4)

    var_cctv_fov = tk.DoubleVar(master=root, value=res["cctv_fov"])
    var_cctv_fwd = tk.StringVar(master=root, value=f"{res['cctv_forward_cm']:g}")
    var_cctv_dist = tk.StringVar(master=root, value=f"{res['cctv_distance_cm']:g}")

    f_fov_row1 = tk.Frame(f_cctv)
    f_fov_row1.pack(fill="x")
    for lbl_f, val_f in [
        ("90° (Asli MX Brio)", 90.0),
        ("105° (Wide 2.8mm)", 105.0),
        ("78° (CCTV ~4mm)", 78.0),
        ("70° (~4.6mm)", 70.0),
    ]:
        tk.Radiobutton(
            f_fov_row1,
            text=lbl_f,
            variable=var_cctv_fov,
            value=val_f,
            font=(f_fam, 9, "bold") if val_f in (90.0, 78.0) else f_reg,
        ).pack(side="left", padx=(0, 8))

    f_fov_row2 = tk.Frame(f_cctv, pady=2)
    f_fov_row2.pack(fill="x")
    for lbl_f, val_f in [
        ("65° (~5mm)", 65.0),
        ("60° (~5.6mm)", 60.0),
        ("50° (Tele ~7mm)", 50.0),
    ]:
        tk.Radiobutton(
            f_fov_row2,
            text=lbl_f,
            variable=var_cctv_fov,
            value=val_f,
            font=f_reg,
        ).pack(side="left", padx=(0, 10))

    f_fov_num = tk.Frame(f_cctv, pady=2)
    f_fov_num.pack(fill="x")
    tk.Label(f_fov_num, text="Maju Bodi CCTV (cm):", font=f_sm).pack(side="left")
    tk.Entry(f_fov_num, textvariable=var_cctv_fwd, width=6, font=f_reg, justify="center").pack(side="left", padx=(4, 14))
    tk.Label(f_fov_num, text="Jarak Awal Kamera (cm):", font=f_sm).pack(side="left")
    tk.Entry(f_fov_num, textvariable=var_cctv_dist, width=6, font=f_reg, justify="center").pack(side="left", padx=(4, 10))
    tk.Label(f_fov_num, text="(Hotkey [Y] di CAM-01 untuk ganti cepat)", font=(f_fam, 8, "italic"), fg="#555555").pack(side="left")

    lbl_cctv_preview = tk.Label(f_cctv, text="", font=(f_fam, 8, "italic"), fg="#0055aa", anchor="w")
    lbl_cctv_preview.pack(fill="x", pady=(2, 0))

    def _update_cctv_preview(*_args):
        try:
            fov_t = max(35.0, min(130.0, float(var_cctv_fov.get())))
            fwd_v = max(0.0, float(var_cctv_fwd.get() or 0.0))
            dist_v = max(40.0, float(var_cctv_dist.get() or 120.0))
            fwd_v = min(fwd_v, dist_v - 20.0)
            z_fov = _math.tan(_math.radians(45.0)) / max(1e-6, _math.tan(_math.radians(fov_t * 0.5)))
            z_dist = dist_v / max(20.0, dist_v - fwd_v)
            z_tot = z_fov * z_dist
            eff_deg = 2.0 * _math.degrees(_math.atan(1.0 / max(1e-6, z_tot)))
            if abs(fov_t - 90.0) < 0.25 and fwd_v < 0.25:
                lbl_cctv_preview.config(text="Preview: Mode Asli 90° (1.00x — Tanpa Simulasi / Zero Overhead).", fg="#15803d")
            elif z_tot > 1.35:
                lbl_cctv_preview.config(
                    text=f"Preview: CCTV {fov_t:g}° + Maju {fwd_v:g}cm -> Zoom {z_tot:.2f}x (Eff. {eff_deg:.1f}° | Peringatan: Bolt LH/RH rawan terpotong!).",
                    fg="#b91c1c",
                )
            else:
                lbl_cctv_preview.config(
                    text=f"Preview: CCTV {fov_t:g}° + Maju {fwd_v:g}cm -> Zoom {z_tot:.2f}x (Eff. {eff_deg:.1f}°).",
                    fg="#0055aa",
                )
        except ValueError:
            lbl_cctv_preview.config(text="Preview: Masukkan angka cm yang valid (mis. Maju 20, Jarak 120).", fg="#b45309")

    var_cctv_fov.trace_add("write", _update_cctv_preview)
    var_cctv_fwd.trace_add("write", _update_cctv_preview)
    var_cctv_dist.trace_add("write", _update_cctv_preview)
    _update_cctv_preview()

    root.var_top_choice = var_top_choice
    root.var_top_cam = var_top_cam
    root.var_side_choice = var_side_choice
    root.var_side_cam = var_side_cam
    root.var_mode = var_mode
    root.var_sched_mode = var_sched_mode
    root.var_cctv_fov = var_cctv_fov

    def on_confirm_all():
        top_ch = var_top_choice.get()
        side_ch = var_side_choice.get()
        if top_ch == "off" and side_ch == "off":
            messagebox.showwarning(
                "Konfigurasi Kamera",
                f"Minimal satu kamera (CAM-01 Top atau {side_id} Side) harus aktif.",
                parent=root,
            )
            return

        if top_ch == "off":
            res["top"] = "OFF"
        elif top_ch == "webcam":
            res["top"] = str(var_top_cam.get())
        elif top_file_path["path"]:
            res["top"] = str(top_file_path["path"])
        else:
            res["top"] = "DEFAULT"

        if side_ch == "off":
            res["side"] = "OFF"
        elif side_ch == "webcam":
            res["side"] = str(var_side_cam.get())
        elif side_file_path["path"]:
            res["side"] = str(side_file_path["path"])
        else:
            res["side"] = "DEFAULT"

        res["mode"] = var_mode.get()
        res["sched_mode"] = var_sched_mode.get()
        try:
            res["sched_interval"] = max(0.1, float(var_sched_interval.get()))
        except ValueError:
            pass
        try:
            res["sched_active"] = max(0.05, float(var_sched_active.get()))
        except ValueError:
            pass
        try:
            res["sched_anchor"] = max(0.0, float(var_sched_anchor.get()))
        except ValueError:
            pass
        res["sched_slots"] = var_sched_slots.get().strip()
        try:
            res["cctv_fov"] = max(35.0, min(130.0, float(var_cctv_fov.get())))
        except ValueError:
            pass
        try:
            res["cctv_forward_cm"] = max(0.0, min(80.0, float(var_cctv_fwd.get() or 0.0)))
        except ValueError:
            pass
        try:
            res["cctv_distance_cm"] = max(40.0, min(400.0, float(var_cctv_dist.get() or 120.0)))
        except ValueError:
            pass
        res["raw_rec"] = bool(var_raw_rec.get())
        try:
            res["raw_rec_seg_min"] = max(1.0, min(120.0, float(var_raw_rec_seg.get() or 15.0)))
        except ValueError:
            pass
        root.destroy()

    tk.Button(f_bottom, text="Terapkan & Mulai", bg="#007acc", fg="white", font=(f_fam, 10, "bold"), width=18, command=on_confirm_all).pack(side="right", padx=5)
    tk.Button(f_bottom, text="Batal / Bawaan", font=f_reg, width=15, command=root.destroy).pack(side="right")

    root.mainloop()
    if res.get("top"):
        print(f"RESULT_DUAL_TOP:{res['top']}")
    if res.get("side"):
        print(f"RESULT_DUAL_SIDE:{res['side']}")
    if res.get("mode"):
        print(f"RESULT_DUAL_MODE:{res['mode']}")
    print(f"RESULT_SCHED_MODE:{res['sched_mode']}")
    print(f"RESULT_SCHED_INTERVAL:{res['sched_interval']:g}")
    print(f"RESULT_SCHED_ACTIVE:{res['sched_active']:g}")
    print(f"RESULT_SCHED_ANCHOR:{res['sched_anchor']:g}")
    print(f"RESULT_SCHED_SLOTS:{res['sched_slots']}")
    print(f"RESULT_CCTV_FOV:{res['cctv_fov']:g}")
    print(f"RESULT_CCTV_FWD:{res['cctv_forward_cm']:g}")
    print(f"RESULT_CCTV_DIST:{res['cctv_distance_cm']:g}")
    print(f"RESULT_RAW_REC:{1 if res['raw_rec'] else 0}")
    print(f"RESULT_RAW_REC_SEG:{res['raw_rec_seg_min']:g}")
    return True


# ======================================================================================
# ENTRY POINT
# ======================================================================================

def main():
    parser = argparse.ArgumentParser(description="Standalone Cross-Platform GUI Dialog Runner")
    parser.add_argument("--dialog", type=str, required=True, choices=["file", "source", "dual"])
    parser.add_argument("--title", type=str, default="")
    parser.add_argument("--initial-dir", type=str, default="")
    parser.add_argument("--default", type=str, default="")
    parser.add_argument("--top", type=str, default="")
    parser.add_argument("--side", type=str, default="")
    parser.add_argument("--side-id", type=str, default="CAM-02")
    parser.add_argument("--mode", type=str, default="dual")
    parser.add_argument("--schedule-mode", type=str, default="continuous")
    parser.add_argument("--schedule-interval-min", type=float, default=60.0)
    parser.add_argument("--schedule-active-min", type=float, default=15.0)
    parser.add_argument("--schedule-anchor-min", type=float, default=0.0)
    parser.add_argument("--schedule-slots", type=str, default="")
    parser.add_argument("--cctv-fov", type=float, default=90.0)
    parser.add_argument("--cctv-forward-cm", type=float, default=0.0)
    parser.add_argument("--cctv-distance-cm", type=float, default=120.0)
    parser.add_argument("--raw-rec", type=int, default=0)
    parser.add_argument("--raw-rec-segment-min", type=float, default=15.0)
    args = parser.parse_args()

    # Prioritas Linux: Gunakan Zenity 100% native GTK untuk garansi kebal stack smashing Tkinter
    if sys.platform.startswith("linux") and has_zenity():
        if args.dialog == "dual":
            ok = run_zenity_dual(
                default_top=args.top,
                default_side=args.side,
                side_id=args.side_id,
                default_mode=args.mode,
                default_sched_mode=args.schedule_mode,
                default_sched_interval=args.schedule_interval_min,
                default_sched_active=args.schedule_active_min,
                default_sched_anchor=args.schedule_anchor_min,
                default_sched_slots=args.schedule_slots,
            )
            if ok:
                sys.exit(0)
        elif args.dialog == "source":
            ok = run_zenity_source(title=args.title or "Pilih Sumber Kamera / Video", default_source=args.default)
            if ok:
                sys.exit(0)
        elif args.dialog == "file":
            ok = run_zenity_file(title=args.title or "Pilih File Video", initial_dir=args.initial_dir)
            if ok:
                sys.exit(0)

    # Windows / Fallback Non-Zenity: Gunakan Tkinter
    if args.dialog == "dual":
        ok = run_tkinter_dual(
            default_top=args.top,
            default_side=args.side,
            side_id=args.side_id,
            default_mode=args.mode,
            default_sched_mode=args.schedule_mode,
            default_sched_interval=args.schedule_interval_min,
            default_sched_active=args.schedule_active_min,
            default_sched_anchor=args.schedule_anchor_min,
            default_sched_slots=args.schedule_slots,
            default_cctv_fov=args.cctv_fov,
            default_cctv_forward_cm=args.cctv_forward_cm,
            default_cctv_distance_cm=args.cctv_distance_cm,
            default_raw_rec=bool(args.raw_rec),
            default_raw_rec_seg_min=args.raw_rec_segment_min,
        )
        sys.exit(0 if ok else 1)
    elif args.dialog == "source":
        ok = run_tkinter_source(title=args.title or "Pilih Sumber Kamera / Video", default_source=args.default)
        sys.exit(0 if ok else 1)
    elif args.dialog == "file":
        ok = run_tkinter_file(title=args.title or "Pilih File Video", initial_dir=args.initial_dir)
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
