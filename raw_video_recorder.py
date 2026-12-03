"""
==============================================================================
ASYNC PURE-RAW VIDEO RECORDER (DATASET COLLECTION — ZERO FPS DROP)
Target: AI Slat & Rib Conveyor Inspection System (Program_v2 — CAM-01)
==============================================================================
Deskripsi:
  Perekam video mentah (PURE RAW tanpa bounding box, garis metrologi, atau HUD)
  yang berjalan di background thread terpisah agar tidak menurunkan FPS AI.

Fitur Utama:
  1. 100% Pure Raw Frame:
     Menerima salinan frame kamera mentah sebelum anotasi/overlay apa pun.
  2. Sinkron dengan Jadwal Aktif (ACTIVE <-> STANDBY):
     - Otomatis mulai merekam saat jadwal ACTIVE.
     - Otomatis menutup file .mp4 dengan rapi (release) saat masuk STANDBY
       sehingga video bebas korup & tidak membuang ruang disk saat standby.
  3. Auto-Segment & Auto-Prune Disk:
     - Memecah file per segmen durasi (default 15 menit) ke folder:
       Database/raw_recordings_v2/CAM-01/YYYY-MM-DD/CAM-01_YYYYMMDD_HHMMSS.mp4
     - Menghapus file .mp4 tertua otomatis jika total kapasitas melebihi batas
       (default 20 GB) agar SSD Mini PC tidak pernah penuh.
==============================================================================
"""

from __future__ import annotations

import os
import time
import queue
import threading
from datetime import datetime
from typing import Optional

import cv2
import numpy as np


_CMD_FRAME = 1
_CMD_STOP_SEGMENT = 2
_CMD_SHUTDOWN = 3


class AsyncRawVideoRecorder:
    """
    Background non-blocking raw video recorder untuk pengumpulan dataset CAM-01.
    """

    def __init__(
        self,
        output_dir: str,
        camera_id: str = "CAM-01",
        enabled: bool = False,
        target_fps: float = 15.0,
        segment_minutes: float = 15.0,
        max_storage_gb: float = 20.0,
        moving_only: bool = False,
        live_only: bool = False,
        queue_maxsize: int = 45,
    ) -> None:
        self.output_dir = os.path.abspath(output_dir)
        self.camera_id = str(camera_id or "CAM-01").strip().upper()
        self.enabled = bool(enabled)
        self.target_fps = max(1.0, min(60.0, float(target_fps or 15.0)))
        self.segment_minutes = max(0.5, float(segment_minutes or 15.0))
        self.max_storage_bytes = max(0, int(float(max_storage_gb or 0.0) * (1024 ** 3)))
        self.moving_only = bool(moving_only)
        self.live_only = bool(live_only)

        self._min_frame_interval = 1.0 / self.target_fps
        self._last_enqueue_mono = 0.0

        self._lock = threading.Lock()
        self._queue: queue.Queue = queue.Queue(maxsize=max(8, int(queue_maxsize)))
        self._stop_event = threading.Event()

        # Writer state (hanya diakses oleh worker thread)
        self._writer: Optional[cv2.VideoWriter] = None
        self._writer_size: Optional[tuple[int, int]] = None
        self._segment_start_mono: float = 0.0
        self._current_file: Optional[str] = None
        self._is_recording_flag = False

        # Statistik ringan untuk telemetri & unit test
        self.frames_written = 0
        self.frames_dropped = 0
        self.segments_completed = 0
        self.last_saved_file: Optional[str] = None

        self._worker = threading.Thread(
            target=self._worker_loop,
            daemon=True,
            name=f"RawVideoRecorder-{self.camera_id}",
        )
        self._worker.start()

    def is_enabled(self) -> bool:
        with self._lock:
            return self.enabled

    def is_recording(self) -> bool:
        with self._lock:
            return bool(self.enabled and self._is_recording_flag)

    def current_file_path(self) -> Optional[str]:
        with self._lock:
            return self._current_file

    def set_enabled(self, flag: bool, segment_minutes: Optional[float] = None) -> bool:
        new_flag = bool(flag)
        was_enabled = False
        with self._lock:
            was_enabled = self.enabled
            self.enabled = new_flag
            if segment_minutes is not None:
                self.segment_minutes = max(0.5, float(segment_minutes))
        if was_enabled and not new_flag:
            self.stop_segment()
        return new_flag

    def submit_frame(
        self,
        frame_bgr: np.ndarray,
        is_active: bool = True,
        is_conveyor_moving: bool = True,
        is_live_source: bool = True,
        force_no_throttle: bool = False,
    ) -> bool:
        """
        Antrekan 1 frame mentah untuk direkam (100% non-blocking).
        Mengembalikan True jika frame masuk antrean, False jika dilewati.
        """
        if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
            return False

        with self._lock:
            enabled_now = self.enabled
            live_only = self.live_only
            moving_only = self.moving_only

        if not enabled_now:
            return False
        if not is_active:
            self.stop_segment()
            return False
        if live_only and not is_live_source:
            return False
        if moving_only and not is_conveyor_moving:
            return False

        now_m = time.monotonic()
        if (not force_no_throttle) and (now_m - self._last_enqueue_mono) < (self._min_frame_interval * 0.85):
            return False
        self._last_enqueue_mono = now_m

        try:
            self._queue.put_nowait((_CMD_FRAME, frame_bgr.copy()))
            return True
        except queue.Full:
            self.frames_dropped += 1
            return False

    def stop_segment(self) -> None:
        """Tutup segmen video aktif dengan rapi (dipanggil saat masuk STANDBY / pause / ganti sumber)."""
        if self._stop_event.is_set():
            return
        with self._lock:
            active_now = self._is_recording_flag
        if not active_now and self._queue.empty():
            return
        try:
            self._queue.put_nowait((_CMD_STOP_SEGMENT, None))
        except queue.Full:
            # Jika antrean penuh saat transisi standby, buang 1 frame lama agar perintah stop masuk
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except Exception:
                pass
            try:
                self._queue.put_nowait((_CMD_STOP_SEGMENT, None))
            except Exception:
                pass

    def flush(self, timeout: float = 3.0) -> None:
        """Tunggu seluruh perintah di antrean selesai diproses (berguna untuk shutdown & test)."""
        deadline = time.monotonic() + max(0.1, float(timeout))
        while not self._queue.empty() and time.monotonic() < deadline:
            time.sleep(0.01)
        # Beri jeda mikro agar item terakhir yang sudah di-get selesai ditulis
        if time.monotonic() < deadline:
            time.sleep(0.02)

    def close(self) -> None:
        """Hentikan worker thread dan tutup file video yang masih terbuka agar tidak korup."""
        if self._stop_event.is_set():
            return
        try:
            self._queue.put((_CMD_SHUTDOWN, None), timeout=0.5)
        except Exception:
            self._stop_event.set()
        if self._worker.is_alive():
            self._worker.join(timeout=3.0)
        self._stop_event.set()

    # ------------------------------------------------------------------
    # Internal Worker Thread Helpers
    # ------------------------------------------------------------------
    def _build_next_filepath(self) -> str:
        now = datetime.now()
        day_dir = os.path.join(self.output_dir, self.camera_id, now.strftime("%Y-%m-%d"))
        os.makedirs(day_dir, exist_ok=True)
        base_name = f"{self.camera_id}_{now.strftime('%Y%m%d_%H%M%S')}"
        cand = os.path.join(day_dir, f"{base_name}.mp4")
        idx = 1
        while os.path.exists(cand):
            cand = os.path.join(day_dir, f"{base_name}_{idx:02d}.mp4")
            idx += 1
        return cand

    def _prune_old_recordings(self) -> None:
        """Hapus file video tertua di folder kamera jika total ukuran melebihi max_storage_bytes."""
        if self.max_storage_bytes <= 0:
            return
        cam_root = os.path.join(self.output_dir, self.camera_id)
        if not os.path.isdir(cam_root):
            return
        files = []
        total_bytes = 0
        for root, _dirs, names in os.walk(cam_root):
            for nm in names:
                if not nm.lower().endswith((".mp4", ".avi", ".mkv")):
                    continue
                fp = os.path.join(root, nm)
                if fp == self._current_file:
                    continue
                try:
                    st = os.stat(fp)
                    files.append((st.st_mtime, st.st_size, fp))
                    total_bytes += st.st_size
                except OSError:
                    continue

        if total_bytes <= self.max_storage_bytes:
            return

        files.sort(key=lambda item: item[0])  # Tertua lebih dulu
        for _mtime, fsize, fp in files:
            if total_bytes <= self.max_storage_bytes:
                break
            try:
                os.remove(fp)
                total_bytes -= fsize
                print(f"[RAW-REC {self.camera_id}] Auto-prune arsip lama: {os.path.basename(fp)}")
            except OSError:
                continue

    def _open_new_segment(self, width: int, height: int) -> bool:
        self._close_current_segment()
        self._prune_old_recordings()
        out_path = self._build_next_filepath()
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, self.target_fps, (width, height))
        if not writer.isOpened():
            # Fallback aman ke MJPG .avi jika codec mp4v tidak tersedia di OS target
            alt_path = os.path.splitext(out_path)[0] + ".avi"
            writer = cv2.VideoWriter(alt_path, cv2.VideoWriter_fourcc(*"MJPG"), self.target_fps, (width, height))
            if not writer.isOpened():
                print(f"[RAW-REC WARN] Gagal membuka VideoWriter untuk {out_path}")
                return False
            out_path = alt_path

        self._writer = writer
        self._writer_size = (width, height)
        self._segment_start_mono = time.monotonic()
        with self._lock:
            self._current_file = out_path
            self._is_recording_flag = True
        print(f"[*] [RAW-REC {self.camera_id}] Mulai rekam pure raw video -> {out_path}")
        return True

    def _close_current_segment(self) -> None:
        closed_path = None
        if self._writer is not None:
            try:
                self._writer.release()
            except Exception:
                pass
            self._writer = None
            self._writer_size = None
            closed_path = self._current_file
            self.segments_completed += 1
            self.last_saved_file = closed_path
        with self._lock:
            self._current_file = None
            self._is_recording_flag = False
        if closed_path:
            try:
                size_mb = os.path.getsize(closed_path) / (1024.0 * 1024.0)
                print(f"[*] [RAW-REC {self.camera_id}] Selesai simpan segmen -> {os.path.basename(closed_path)} ({size_mb:.1f} MB)")
            except OSError:
                pass

    def _worker_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                try:
                    cmd, payload = self._queue.get(timeout=0.25)
                except queue.Empty:
                    continue

                try:
                    if cmd == _CMD_SHUTDOWN:
                        self._close_current_segment()
                        self._stop_event.set()
                        break
                    elif cmd == _CMD_STOP_SEGMENT:
                        self._close_current_segment()
                    elif cmd == _CMD_FRAME and payload is not None:
                        h, w = payload.shape[:2]
                        with self._lock:
                            seg_sec = self.segment_minutes * 60.0
                        need_rotate = (
                            self._writer is None
                            or self._writer_size != (w, h)
                            or (time.monotonic() - self._segment_start_mono) >= seg_sec
                        )
                        if need_rotate:
                            if not self._open_new_segment(w, h):
                                continue
                        if self._writer is not None:
                            self._writer.write(payload)
                            self.frames_written += 1
                except Exception as exc:
                    print(f"[RAW-REC WARN] Error saat menulis frame: {exc}")
                finally:
                    self._queue.task_done()
        finally:
            self._close_current_segment()
