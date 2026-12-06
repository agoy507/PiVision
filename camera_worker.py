"""
camera_worker.py
----------------
Abstraksi sumber kamera (USB Webcam & PiCamera2) dan QThread pembacaan frame
secara non-blocking lintas OS:
- Windows 10/11 (64-bit): menggunakan cv2.CAP_DSHOW agar webcam terbuka cepat & stabil.
- Linux / Raspberry Pi 5 (64-bit): menggunakan cv2.CAP_V4L2 (fallback default) atau PiCamera2.
"""

from __future__ import annotations

import platform
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal


class CameraSource(ABC):
    """Antarmuka dasar (wrapper) untuk berbagai backend kamera."""

    @abstractmethod
    def open(self) -> Tuple[bool, str]:
        """Membuka koneksi kamera. Mengembalikan (sukses, pesan_error_atau_info)."""

    @abstractmethod
    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Membaca 1 frame BGR (OpenCV format)."""

    @abstractmethod
    def release(self) -> None:
        """Menutup koneksi kamera secara aman."""

    @abstractmethod
    def is_opened(self) -> bool:
        """Status apakah kamera sedang aktif."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Nama deskriptif sumber kamera."""


class USBCameraSource(CameraSource):
    """
    Implementasi kamera USB Webcam lintas OS:
    - Windows: cv2.CAP_DSHOW (DirectShow) untuk inisialisasi cepat & stabil.
    - Linux / RPi 5: cv2.CAP_V4L2 dengan fallback backend default OpenCV.
    """

    def __init__(
        self,
        device_index: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
    ) -> None:
        self.device_index = device_index
        self.width = width
        self.height = height
        self.fps = fps
        self._cap: Optional[cv2.VideoCapture] = None
        self._backend_label: str = "DEFAULT"

    def _try_open_backend(
        self, backend: Optional[int], label: str
    ) -> Optional[cv2.VideoCapture]:
        cap = (
            cv2.VideoCapture(self.device_index)
            if backend is None
            else cv2.VideoCapture(self.device_index, backend)
        )
        if not cap.isOpened():
            cap.release()
            return None

        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # Uji baca 1 frame warm-up untuk mendeteksi webcam yang terkunci aplikasi lain
        for _ in range(10):
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                self._backend_label = label
                return cap
            time.sleep(0.05)

        cap.release()
        return None

    def open(self) -> Tuple[bool, str]:
        self.release()
        os_name = platform.system()

        if os_name == "Windows":
            cap = self._try_open_backend(cv2.CAP_DSHOW, "CAP_DSHOW")
            if cap is None:
                cap = self._try_open_backend(None, "DEFAULT")
            if cap is None:
                return (
                    False,
                    f"Webcam index #{self.device_index} tidak dapat dibuka di Windows (CAP_DSHOW). "
                    "Pastikan kamera terpasang, tidak sedang dipakai aplikasi lain "
                    "(Zoom/Teams/OBS/Camera), dan izin Kamera di Windows Settings aktif.",
                )
        elif os_name == "Linux":
            cap = self._try_open_backend(cv2.CAP_V4L2, "CAP_V4L2")
            if cap is None:
                cap = self._try_open_backend(None, "DEFAULT")
            if cap is None:
                return (
                    False,
                    f"Webcam index #{self.device_index} tidak dapat dibuka di Linux/RPi 5. "
                    "Periksa koneksi USB, pastikan tidak dipakai proses lain, dan cek izin /dev/video* "
                    "(sudo usermod -aG video $USER).",
                )
        else:
            cap = self._try_open_backend(None, "DEFAULT")
            if cap is None:
                return (
                    False,
                    f"Webcam index #{self.device_index} tidak terdeteksi atau sedang dipakai aplikasi lain.",
                )

        self._cap = cap
        return True, self.name

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self._cap is None or not self._cap.isOpened():
            return False, None
        ret, frame = self._cap.read()
        if not ret or frame is None or frame.size == 0:
            return False, None
        return True, frame

    def release(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None

    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    @property
    def name(self) -> str:
        return (
            f"USB Camera #{self.device_index} "
            f"({self.width}x{self.height} · {self._backend_label})"
        )


class PiCamera2Source(CameraSource):
    """
    Wrapper siap pakai untuk modul kamera CSI Raspberry Pi (IMX219/IMX477/IMX708)
    menggunakan library resmi picamera2.
    Ganti camera_backend ke 'picamera2' di config.json untuk mengaktifkan di RPi 5.
    """

    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self.width = width
        self.height = height
        self._picam2 = None
        self._opened = False

    def open(self) -> Tuple[bool, str]:
        self.release()
        if platform.system() != "Linux":
            return (
                False,
                "PiCamera2 hanya didukung di Linux/Raspberry Pi OS. "
                "Gunakan camera_backend='usb' saat debug di Windows.",
            )
        try:
            from picamera2 import Picamera2  # type: ignore

            picam2 = Picamera2()
            config = picam2.create_preview_configuration(
                main={"size": (self.width, self.height), "format": "RGB888"}
            )
            picam2.configure(config)
            picam2.start()
            self._picam2 = picam2
            self._opened = True
            return True, self.name
        except Exception as exc:
            self._picam2 = None
            self._opened = False
            return False, f"Gagal membuka PiCamera2 CSI: {exc}"

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if not self._opened or self._picam2 is None:
            return False, None
        try:
            frame_rgb = self._picam2.capture_array()
            if frame_rgb is None:
                return False, None
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            return True, frame_bgr
        except Exception:
            return False, None

    def release(self) -> None:
        if self._picam2 is not None:
            try:
                self._picam2.stop()
                self._picam2.close()
            except Exception:
                pass
            finally:
                self._picam2 = None
        self._opened = False

    def is_opened(self) -> bool:
        return self._opened

    @property
    def name(self) -> str:
        return f"PiCamera2 CSI ({self.width}x{self.height})"


class MediaFileCameraSource(CameraSource):
    """
    Sumber kamera offline dari file video (.mp4/.avi/.mkv/.mov) atau gambar statis
    (.png/.jpg/.bmp) untuk simulasi konveyor dan pengujian regresi tanpa webcam fisik.
    """

    IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

    def __init__(self, media_path: str) -> None:
        self.media_path = media_path.strip()
        self._cap: Optional[cv2.VideoCapture] = None
        self._static_frame: Optional[np.ndarray] = None
        self._is_image: bool = False
        self._opened: bool = False
        self._frame_interval_sec: float = 1.0 / 15.0
        self._next_frame_ts: float = 0.0
        self._dims: Tuple[int, int] = (0, 0)

    def open(self) -> Tuple[bool, str]:
        self.release()
        if not self.media_path:
            return False, "Path file video/gambar belum dipilih."
        p = Path(self.media_path)
        if not p.exists() or not p.is_file():
            return False, f"File media tidak ditemukan: {self.media_path}"

        suffix = p.suffix.lower()
        if suffix in self.IMAGE_EXTS:
            try:
                raw = np.frombuffer(p.read_bytes(), dtype=np.uint8)
                img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            except Exception as exc:
                return False, f"Gagal membaca gambar '{p.name}': {exc}"
            if img is None or img.size == 0:
                return False, f"File gambar rusak atau tidak didukung: {p.name}"
            self._static_frame = img
            self._is_image = True
            self._opened = True
            self._dims = (int(img.shape[1]), int(img.shape[0]))
            self._frame_interval_sec = 1.0 / 15.0
            self._next_frame_ts = 0.0
            return True, self.name

        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            cap.release()
            return False, f"Gagal membuka file video: {p.name}"

        ok, first = cap.read()
        if not ok or first is None or first.size == 0:
            cap.release()
            return False, f"File video tidak memiliki frame yang dapat dibaca: {p.name}"

        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        capped_fps = max(5.0, min(60.0, raw_fps if np.isfinite(raw_fps) and raw_fps > 0 else 25.0))
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self._cap = cap
        self._is_image = False
        self._opened = True
        self._dims = (int(first.shape[1]), int(first.shape[0]))
        self._frame_interval_sec = 1.0 / capped_fps
        self._next_frame_ts = 0.0
        return True, self.name

    def _pace(self) -> None:
        now = time.perf_counter()
        if self._next_frame_ts > now:
            time.sleep(min(0.25, self._next_frame_ts - now))
            now = time.perf_counter()
        self._next_frame_ts = now + self._frame_interval_sec

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if not self._opened:
            return False, None
        self._pace()
        if self._is_image:
            if self._static_frame is None:
                return False, None
            return True, self._static_frame.copy()

        if self._cap is None or not self._cap.isOpened():
            return False, None
        ret, frame = self._cap.read()
        if not ret or frame is None or frame.size == 0:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self._cap.read()
            if not ret or frame is None or frame.size == 0:
                return False, None
        return True, frame

    def release(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None
        self._static_frame = None
        self._opened = False

    def is_opened(self) -> bool:
        return self._opened

    @property
    def name(self) -> str:
        fname = Path(self.media_path).name if self.media_path else "Media"
        w, h = self._dims
        kind = "Gambar" if self._is_image else "Video"
        return f"{kind}: {fname} ({w}x{h})" if w > 0 else f"{kind}: {fname}"


def create_camera_source(
    backend: str = "usb",
    device_index: int = 0,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    media_path: str = "",
) -> CameraSource:
    """Factory pembuat sumber kamera; otomatis fallback ke USB jika dijalankan di Windows."""
    mode = backend.strip().lower()
    if mode == "file":
        return MediaFileCameraSource(media_path=media_path)
    if mode == "picamera2" and platform.system() == "Linux":
        return PiCamera2Source(width=width, height=height)
    return USBCameraSource(
        device_index=device_index, width=width, height=height, fps=fps
    )


class CameraWorker(QThread):
    """
    Worker QThread untuk membaca frame kamera secara kontinu tanpa memblokir GUI.
    Menyediakan get_latest_frame() yang thread-safe untuk Trigger Mode.
    """

    frame_ready = Signal(np.ndarray, float)
    camera_status = Signal(bool, str)
    camera_error = Signal(str)

    def __init__(self, source: CameraSource, parent=None) -> None:
        super().__init__(parent)
        self._source = source
        self._running = False
        self._stop_event = threading.Event()
        self._frame_lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._fps_timestamps: deque[float] = deque(maxlen=30)

    def start(self, priority=QThread.InheritPriority) -> None:
        self._stop_event.clear()
        super().start(priority)

    def _sleep_while_running(self, duration_sec: float) -> bool:
        """Tidur dengan pengecekan flag _running & _stop_event agar thread berhenti instan."""
        deadline = time.perf_counter() + duration_sec
        while time.perf_counter() < deadline:
            if not self._running or self._stop_event.is_set():
                return False
            time.sleep(0.04)
        return True

    def run(self) -> None:
        if self._stop_event.is_set():
            return
        self._running = True
        opened, info_or_err = self._source.open()
        if not self._running or self._stop_event.is_set():
            self._source.release()
            self._running = False
            return
        if not opened:
            self.camera_status.emit(False, "Kamera tidak tersedia")
            self.camera_error.emit(info_or_err)
            self._running = False
            return

        self.camera_status.emit(True, info_or_err)
        consecutive_failures = 0

        try:
            while self._running and not self._stop_event.is_set():
                ok, frame = self._source.read()
                if not self._running or self._stop_event.is_set():
                    break
                if not ok or frame is None:
                    consecutive_failures += 1
                    if consecutive_failures >= 30:
                        self.camera_status.emit(
                            False, "Koneksi kamera terputus — mencoba ulang..."
                        )
                        self.camera_error.emit(
                            "Stream webcam terputus atau diambil alih oleh aplikasi lain. "
                            "Mencoba menyambungkan ulang..."
                        )
                        self._source.release()
                        if not self._sleep_while_running(1.0):
                            break
                        reopened, reopen_msg = self._source.open()
                        if not self._running or self._stop_event.is_set():
                            self._source.release()
                            break
                        if reopened:
                            consecutive_failures = 0
                            self.camera_status.emit(True, reopen_msg)
                        else:
                            self.camera_error.emit(reopen_msg)
                            if not self._sleep_while_running(1.5):
                                break
                    else:
                        time.sleep(0.015)
                    continue

                consecutive_failures = 0
                now = time.perf_counter()
                self._fps_timestamps.append(now)
                fps = 0.0
                if len(self._fps_timestamps) >= 2:
                    elapsed = self._fps_timestamps[-1] - self._fps_timestamps[0]
                    if elapsed > 0:
                        fps = (len(self._fps_timestamps) - 1) / elapsed

                with self._frame_lock:
                    self._latest_frame = frame

                self.frame_ready.emit(frame.copy(), fps)
        finally:
            self._running = False
            self._source.release()
            self.camera_status.emit(False, "Kamera berhenti")

    def get_latest_frame(self) -> Optional[np.ndarray]:
        """Mengambil salinan frame terbaru secara aman untuk inspeksi Trigger."""
        with self._frame_lock:
            if self._latest_frame is None:
                return None
            return self._latest_frame.copy()

    def stop(self, timeout_ms: int = 3000) -> bool:
        """Menghentikan loop pembacaan kamera secara bersih."""
        self._stop_event.set()
        self._running = False
        return bool(self.wait(timeout_ms))
