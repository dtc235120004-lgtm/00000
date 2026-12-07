from __future__ import annotations

import json
import logging
from logging.handlers import RotatingFileHandler
import socket
import struct
import threading
import time
import zlib
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import serial
import serial.tools.list_ports
from flask import Flask, Response, jsonify, render_template, request, send_file, abort
from custom_assets import find_custom_image
from vision_ai import VisionController, ai_worker, MAX_AI_GAP_SECONDS, assign_person_to_zone
from chat_commands import (
    ChatCommandError, ZONE_NAMES, help_text, parse_command,
    percent_to_pwm, pwm_to_percent,
)
from voice_recognition import SAMPLE_RATE as VOICE_SAMPLE_RATE
from voice_recognition import (
    VoiceModelUnavailable, transcribe_pcm16_candidates, voice_status,
)

LOG_DIR = Path(__file__).resolve().parent / 'logs'
LOG_DIR.mkdir(exist_ok=True)
logger = logging.getLogger('smartlight')
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    log_format = logging.Formatter('%(asctime)s %(levelname)s %(name)s: %(message)s')
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(log_format)
    file_handler = RotatingFileHandler(
        LOG_DIR / 'smartlight.log', maxBytes=2_000_000, backupCount=3, encoding='utf-8'
    )
    file_handler.setFormatter(log_format)
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)


def get_machine_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 80))
            return probe.getsockname()[0]
    except OSError:
        try:
            addresses = socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)
        except OSError as exc:
            logger.warning("Could not determine computer IP address: %s", exc)
            return "Không xác định"
        for address in addresses:
            ip = address[4][0]
            if not ip.startswith("127."):
                return ip
        return "Không xác định"


MACHINE_IP = get_machine_ip()

# ============================================================
# Smart Light - complete USB UART web application
# Arduino-ESP32 core 3.3.12 firmware protocol:
#   PC -> P                   ESP32 -> S3PONG,...\n
#   PC -> F                   ESP32 -> 24-byte S3JF header + JPEG
#   PC -> LED,id,pwm\n        ESP32 -> S3ACK,LED,id,pwm\n
#   PC -> BATCH,p0,...,p5\n ESP32 -> S3ACK,BATCH,OK\n
# ============================================================
SERIAL_BAUD = 921600
DEFAULT_SERIAL_PORT = "COM3"
NUM_LED = 6
UART_MAGIC = b"S3JF"
MAX_JPEG_SIZE = 2_000_000
MAX_CAPTURE_SIZE = (2048, 1536)
FRAME_SIZE = (640, 480)  # ROI/AI coordinates span the complete camera frame
PREVIEW_SIZE = (1280, 720)

# ROI locations on the 640x480 processing canvas, spanning the complete camera frame.
# Coordinates and LED mappings supplied by the user.
ROIS = [
    {"name": "V1 · Cuối lớp", "x": 131, "y": 411, "w": 350, "h": 68, "led": 0},
    {"name": "V2 · Dãy bàn trái", "x": 85, "y": 127, "w": 113, "h": 267, "led": 1},
    {"name": "V3 · Dãy bàn giữa", "x": 248, "y": 128, "w": 128, "h": 268, "led": 2},
    {"name": "V4 · Dãy bàn phải", "x": 427, "y": 128, "w": 128, "h": 263, "led": 3},
    {"name": "V5 · Máy chiếu", "x": 148, "y": 0, "w": 182, "h": 65, "led": 4},
    {"name": "V6 · Bục giảng", "x": 130, "y": 36, "w": 356, "h": 74, "led": 5},
]
ROI_DEFAULTS = [dict(roi) for roi in ROIS]
ROI_CONFIG_PATH = Path(__file__).resolve().with_name("roi_config.json")
ROI_CONFIG_VERSION = 2


def normalize_roi_specs(raw_rois: object) -> list[dict]:
    if not isinstance(raw_rois, list) or len(raw_rois) != NUM_LED:
        raise ValueError(f"Cần đúng {NUM_LED} vùng ROI")
    normalized = []
    for index, roi in enumerate(raw_rois):
        if not isinstance(roi, dict):
            raise ValueError(f"ROI {index + 1} không hợp lệ")
        try:
            name = roi.get("name", ROI_DEFAULTS[index]["name"])
            x, y = int(roi["x"]), int(roi["y"])
            width, height = int(roi["w"]), int(roi["h"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Tọa độ ROI {index + 1} phải là số nguyên") from exc
        if not isinstance(name, str):
            raise ValueError(f"Tên ROI {index + 1} phải là văn bản")
        name = name.strip()
        if not name or len(name) > 48 or any(ord(char) < 32 for char in name):
            raise ValueError(f"Tên ROI {index + 1} phải có từ 1 đến 48 ký tự hợp lệ")
        if x < 0 or y < 0 or width < 12 or height < 12:
            raise ValueError(f"ROI {index + 1} phải rộng/cao ít nhất 12 px và nằm trong ảnh")
        if x + width > FRAME_SIZE[0] or y + height > FRAME_SIZE[1]:
            raise ValueError(f"ROI {index + 1} vượt khỏi khung 640 x 480")
        normalized.append({
            **ROI_DEFAULTS[index],
            "name": name,
            "x": x,
            "y": y,
            "w": width,
            "h": height,
        })
    return normalized


def migrate_legacy_roi_specs(raw_rois: object) -> list[dict]:
    """Map old centered 4:3 ROI coordinates onto the full 16:9 camera frame."""
    legacy_rois = normalize_roi_specs(raw_rois)
    full_frame_rois = [
        {
            **roi,
            "x": round(80 + roi["x"] * 0.75),
            "w": round(roi["w"] * 0.75),
        }
        for roi in legacy_rois
    ]
    return normalize_roi_specs(full_frame_rois)


try:
    _saved_roi_data = json.loads(ROI_CONFIG_PATH.read_text(encoding="utf-8"))
    _saved_roi_version = _saved_roi_data.get("coordinate_version", 1)
    if _saved_roi_version == 1:
        ROIS = migrate_legacy_roi_specs(_saved_roi_data.get("rois"))
        logger.info("Migrated legacy ROI configuration from %s", ROI_CONFIG_PATH)
    elif _saved_roi_version == ROI_CONFIG_VERSION:
        ROIS = normalize_roi_specs(_saved_roi_data.get("rois"))
        logger.info("Loaded ROI configuration from %s", ROI_CONFIG_PATH)
    else:
        raise ValueError(f"Unsupported ROI coordinate version: {_saved_roi_version}")
except FileNotFoundError:
    pass
except (OSError, ValueError, json.JSONDecodeError) as exc:
    logger.warning("Ignoring invalid ROI configuration %s: %s", ROI_CONFIG_PATH, exc)

# x1/y1 inclusive, x2/y2 exclusive: suits NumPy slicing.
ROI_GRID = [(r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"]) for r in ROIS]
vision = VisionController(ROI_GRID, NUM_LED)

SCENARIO_PERCENTAGES = {
    "STANDARD_STUDY": [70, 85, 85, 85, 65, 80],
    "SLIDE_PRESENTATION": [35, 30, 30, 30, 10, 45],
    "LECTURING": [55, 60, 60, 60, 50, 90],
    "EXAM": [100, 100, 100, 100, 100, 100],
}
SCENARIO_LABELS = {
    "STANDARD_STUDY": "Học bình thường",
    "SLIDE_PRESENTATION": "Trình chiếu slide",
    "LECTURING": "Thuyết trình",
    "EXAM": "Thi kiểm tra",
}
LIGHTING_MODE_SCENARIOS = {
    "FULL": "EXAM",
    "FRONT": "STANDARD_STUDY",
    "BACK": "SLIDE_PRESENTATION",
    "NIGHT": "LECTURING",
    "STANDARD_STUDY": "STANDARD_STUDY",
    "SLIDE_PRESENTATION": "SLIDE_PRESENTATION",
    "LECTURING": "LECTURING",
    "EXAM": "EXAM",
}
LIGHTING_MODES = {
    mode: {
        "label": SCENARIO_LABELS[scenario],
        "pwms": [percent_to_pwm(level) for level in SCENARIO_PERCENTAGES[scenario]],
    }
    for mode, scenario in LIGHTING_MODE_SCENARIOS.items()
}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1_000_000

state_lock = threading.RLock()
frame_lock = threading.RLock()
# A single ordering lock for mode transitions and all PWM writes.
# Prevents an in-flight AUTO frame from overwriting chat/manual commands.
control_lock = threading.RLock()

MODE = "MANUAL"
LIGHTING_MODE = "STANDARD_STUDY"
LIGHTING_MODE_ENABLED = False
last_led_pwm = [0] * NUM_LED
roi_motion = [0.0] * NUM_LED
roi_active = [False] * NUM_LED
last_analysis_signature = None
background_images: list[np.ndarray] = []
background_feature: np.ndarray | None = None
background_building = False
background_progress = 0
background_status_text = "Chưa lấy background"
background_requested = False
latest_jpeg: bytes | None = None
latest_frame: np.ndarray | None = None
latest_frame_id = 0
latest_fps = 0.0
latest_frame_times: deque[float] = deque(maxlen=40)
last_image_error = "Chưa có ảnh"
shutdown_event = threading.Event()


SUPPLY_VOLTAGE_V = 12.0
ENERGY_STATE_PATH = Path(__file__).resolve().with_name("energy_usage.json")


class EnergyMeter:
    def __init__(self, state_path: Path, voltage_v: float = SUPPLY_VOLTAGE_V) -> None:
        self.state_path = state_path
        self.voltage_v = voltage_v
        self.lock = threading.Lock()
        self.energy_wh = 0.0
        self.last_sample: tuple[float, float] | None = None
        try:
            saved = json.loads(state_path.read_text(encoding="utf-8"))
            energy_wh = saved["energy_wh"]
            if not isinstance(energy_wh, (int, float)) or not np.isfinite(energy_wh) or energy_wh < 0:
                raise ValueError("Điện năng đã lưu không hợp lệ")
            self.energy_wh = float(energy_wh)
        except FileNotFoundError:
            pass
        except (OSError, TypeError, ValueError, KeyError) as exc:
            logger.warning("Không thể đọc dữ liệu điện năng %s: %s", state_path, exc)

    def _save(self) -> None:
        temporary_path = self.state_path.with_name(self.state_path.name + ".tmp")
        try:
            temporary_path.write_text(
                json.dumps({"energy_wh": self.energy_wh}), encoding="utf-8"
            )
            temporary_path.replace(self.state_path)
        except OSError:
            logger.exception("Không thể lưu dữ liệu điện năng vào %s", self.state_path)

    def update(self, current_a: float | None, now: float | None = None) -> dict:
        timestamp = time.monotonic() if now is None else now
        with self.lock:
            valid_current = (
                isinstance(current_a, (int, float))
                and np.isfinite(current_a)
                and current_a >= 0
            )
            power_w = self.voltage_v * current_a if valid_current else None
            if valid_current:
                if self.last_sample is not None:
                    previous_time, previous_current = self.last_sample
                    elapsed = timestamp - previous_time
                    if 0 < elapsed <= 10:
                        self.energy_wh += (
                            self.voltage_v * (previous_current + current_a) / 2
                            * elapsed / 3600
                        )
                        self._save()
                self.last_sample = (timestamp, current_a)
            else:
                self.last_sample = None
            return {
                "voltage_v": self.voltage_v,
                "power_w": power_w,
                "energy_wh": self.energy_wh,
            }


energy_meter = EnergyMeter(ENERGY_STATE_PATH)


class SerialUARTTransport:
    """Serial owner: all reads/writes are synchronized to prevent JPEG corruption."""

    def __init__(self) -> None:
        self.device: serial.Serial | None = None
        self.port: str | None = None
        self.baudrate = SERIAL_BAUD
        self.lock = threading.RLock()
        self.camera_ready = False
        self.lcd_ready = False
        self.ping_text = "Chưa PING"
        self.last_error = "Chưa kết nối USB UART"
        self.frames_received = 0
        self.last_sequence = 0
        self.last_capture_wait_us = 0
        self.connected_at = 0.0
        self.frame_failures = 0
        self.last_recovery_at = 0.0
        self.bh1750_ready = False
        self.lux = None
        self.acs712_supported = False

    def connected(self) -> bool:
        return bool(self.device is not None and self.device.is_open)

    @staticmethod
    def available_ports() -> list[dict[str, str]]:
        return [
            {"device": p.device, "description": p.description}
            for p in serial.tools.list_ports.comports()
        ]

    def _close_locked(self) -> None:
        if self.device is not None:
            try:
                self.device.close()
            except Exception:
                pass
        self.device = None
        self.port = None
        self.camera_ready = False
        self.lcd_ready = False
        self.bh1750_ready = False
        self.lux = None
        self.acs712_supported = False

    def disconnect(self) -> None:
        with self.lock:
            if self.device is not None and self.device.is_open:
                try:
                    # Best effort safety: turn all lights off before closing COM.
                    self._led_batch_locked([0] * NUM_LED, timeout=1.0)
                except Exception:
                    pass
            self._close_locked()
            self.last_error = "Đã ngắt USB UART"
            self.ping_text = "Chưa PING"

    def _readline_locked(self, deadline: float) -> bytes:
        buf = bytearray()
        while time.monotonic() < deadline:
            if self.device is None or not self.device.is_open:
                raise ConnectionError("Cổng COM đã đóng")
            b = self.device.read(1)
            if not b:
                continue
            if b == b"\n":
                return bytes(buf).rstrip(b"\r")
            if len(buf) < 512:
                buf.extend(b)
        return bytes(buf).rstrip(b"\r")

    def _ping_locked(self, timeout: float = 4.0) -> str:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            assert self.device is not None
            self.device.write(b"P")
            self.device.flush()
            line = self._readline_locked(min(deadline, time.monotonic() + 0.8))
            if line.startswith(b"S3PONG,"):
                self.ping_text = line.decode("ascii", "replace")
                self.camera_ready = b"CAMERA=1" in line
                self.lcd_ready = b"LCD=1" in line
                self.bh1750_ready = b"BH1750=1" in line
                self.acs712_supported = b"ACS712=1" in line.split(b",")
                self.last_error = "" if self.camera_ready else "UART OK; camera chưa sẵn sàng"
                return self.ping_text
        raise TimeoutError("Không nhận được S3PONG. Kiểm tra firmware, COM và baud 921600.")

    def connect(self, port: str, baudrate: int = SERIAL_BAUD) -> str:
        port = str(port).strip()
        baudrate = int(baudrate)
        if not port:
            raise ValueError("Chưa chọn cổng COM")
        if baudrate != SERIAL_BAUD:
            raise ValueError("Firmware này đang dùng 921600 baud; hãy chọn 921600 trên giao diện")
        with self.lock:
            self._close_locked()
            self.last_error = "Đang kết nối..."
            try:
                self.device = serial.Serial(
                    port=port, baudrate=baudrate, timeout=0.05, write_timeout=2.0
                )
                self.port = port
                self.baudrate = baudrate
                # CH340/CP210x may reset ESP32 when COM opens.
                time.sleep(1.6)
                self.device.reset_input_buffer()
                pong = self._ping_locked(timeout=5.0)
                self.connected_at = time.time()
                # Establish a known LED state, without failing camera/COM connection
                # if any single LED GPIO cannot attach.
                try:
                    self._led_batch_locked([0] * NUM_LED, timeout=2.0)
                except Exception as exc:
                    self.last_error = f"PING OK nhưng chưa tắt được toàn bộ LED: {exc}"
                return pong
            except Exception as exc:
                self.last_error = str(exc)
                self._close_locked()
                raise

    def _read_exact_locked(self, count: int, deadline: float) -> bytes:
        out = bytearray()
        while len(out) < count:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"UART timeout: {len(out)}/{count} bytes")
            if self.device is None or not self.device.is_open:
                raise ConnectionError("Cổng COM đã đóng")
            part = self.device.read(count - len(out))
            if part:
                out.extend(part)
        return bytes(out)

    def _read_frame_locked(self, timeout: float = 6.0) -> tuple[bytes, dict]:
        deadline = time.monotonic() + timeout
        window = bytearray()
        text_line = bytearray()
        while time.monotonic() < deadline:
            assert self.device is not None
            b = self.device.read(1)
            if not b:
                continue
            if b == b"\n":
                line = bytes(text_line).rstrip(b"\r")
                if line.startswith(b"S3ERR,"):
                    raise RuntimeError(line.decode("ascii", "replace"))
                text_line.clear()
            elif b != b"\r" and len(text_line) < 160:
                text_line.extend(b)
            window.extend(b)
            if len(window) > 4:
                del window[:-4]
            if window == UART_MAGIC:
                break
        else:
            hint = bytes(text_line).decode("ascii", "replace")
            raise TimeoutError("Không tìm thấy header S3JF trên UART" + (f"; dữ liệu: {hint}" if hint else ""))

        rest = self._read_exact_locked(20, deadline)
        size, sequence, capture_wait_us, width, height, checksum = struct.unpack("<IIIHHI", rest)
        if not (4 <= size <= MAX_JPEG_SIZE):
            raise ValueError(f"Kích thước JPEG không hợp lệ: {size}")
        if not (64 <= width <= 2048 and 64 <= height <= 2048):
            raise ValueError(f"Độ phân giải không hợp lệ: {width}x{height}")
        jpeg = self._read_exact_locked(size, deadline)
        if jpeg[:2] != b"\xff\xd8" or jpeg[-2:] != b"\xff\xd9":
            raise ValueError("JPEG thiếu marker SOI/EOI; có thể mất byte UART")
        if (zlib.adler32(jpeg) & 0xFFFFFFFF) != checksum:
            raise ValueError("Adler32 không khớp; kiểm tra baud, cáp hoặc nguồn")
        self.frames_received += 1
        self.last_sequence = sequence
        self.last_capture_wait_us = capture_wait_us
        return jpeg, {"sequence": sequence, "width": width, "height": height,
                      "capture_wait_us": capture_wait_us, "jpeg_bytes": size}

    def frame(self) -> tuple[bytes, dict]:
        with self.lock:
            if not self.connected():
                raise ConnectionError("Chưa kết nối COM")
            if not self.camera_ready:
                raise RuntimeError("UART đã kết nối nhưng camera chưa sẵn sàng; kiểm tra PSRAM/cảm biến")
            try:
                assert self.device is not None
                self.device.write(b"F")
                self.device.flush()
                result = self._read_frame_locked(timeout=18.0)
                self.last_error = ""
                self.frame_failures = 0
                return result
            except Exception as exc:
                error_text = str(exc)
                self.frame_failures += 1
                # On framebuffer failure, ask status from firmware. The firmware
                # sets CAMERA=0 if HD/QVGA/QQVGA recovery also failed; the worker
                # then stops hammering capture and the web recovery button can retry.
                if "FRAME_BUFFER_NULL" in error_text or "CAMERA_NOT_READY" in error_text:
                    try:
                        self._ping_locked(timeout=2.5)
                    except Exception:
                        pass
                    time.sleep(0.25)
                self.last_error = error_text
                raise

    def capture_max_resolution(self) -> tuple[bytes, dict]:
        with self.lock:
            if not self.connected():
                raise ConnectionError("Chưa kết nối COM")
            if not self.camera_ready:
                raise RuntimeError("Camera chưa sẵn sàng")
            try:
                assert self.device is not None
                capabilities = self._ping_locked(timeout=3.0)
                if "CAPTURE=QXGA" not in capabilities:
                    raise RuntimeError(
                        "Firmware ESP32 chưa hỗ trợ chụp QXGA; hãy nạp firmware mới trong firmware/SmartLight_ESP32"
                    )
                self.device.write(b"C")
                self.device.flush()
                jpeg, meta = self._read_frame_locked(timeout=60.0)
                if (meta["width"], meta["height"]) != MAX_CAPTURE_SIZE:
                    raise ValueError(
                        f"Camera trả về {meta['width']}x{meta['height']}; "
                        f"cần {MAX_CAPTURE_SIZE[0]}x{MAX_CAPTURE_SIZE[1]}"
                    )
                self.last_error = ""
                self.frame_failures = 0
                return jpeg, meta
            except Exception as exc:
                self.last_error = str(exc)
                raise

    def _read_ack_locked(self, expected: bytes, timeout: float = 2.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            line = self._readline_locked(deadline)
            if line.startswith(b"S3ERR,"):
                raise RuntimeError(line.decode("ascii", "replace"))
            if line == expected:
                return True
        raise TimeoutError("Không nhận được ACK từ ESP32: " + expected.decode("ascii", "replace"))

    def led(self, led_id: int, pwm: int) -> bool:
        led_id, pwm = int(led_id), max(0, min(255, int(pwm)))
        if not 0 <= led_id < NUM_LED:
            raise ValueError("LED ID phải nằm trong khoảng 0 đến 5")
        with self.lock:
            if not self.connected():
                raise ConnectionError("Chưa kết nối COM")
            assert self.device is not None
            self.device.write(f"LED,{led_id},{pwm}\n".encode("ascii"))
            self.device.flush()
            self._read_ack_locked(f"S3ACK,LED,{led_id},{pwm}".encode("ascii"))
            logger.info('LED ACK id=%d pwm=%d', led_id, pwm)
        with state_lock:
            last_led_pwm[led_id] = pwm
            snapshot = list(last_led_pwm)
        vision.notify_pwm(snapshot)
        return True

    def _led_batch_locked(self, values: list[int], timeout: float = 2.0) -> bool:
        if not self.connected():
            raise ConnectionError("Chưa kết nối COM")
        assert self.device is not None
        values = [max(0, min(255, int(v))) for v in values]
        if len(values) != NUM_LED:
            raise ValueError("Cần đúng 6 giá trị PWM")
        self.device.write(("BATCH," + ",".join(map(str, values)) + "\n").encode("ascii"))
        self.device.flush()
        self._read_ack_locked(b"S3ACK,BATCH,OK", timeout)
        with state_lock:
            last_led_pwm[:] = values
        logger.info('LED BATCH ACK pwm=%s', values)
        vision.notify_pwm(values)
        return True

    def led_batch(self, values: list[int]) -> bool:
        with self.lock:
            return self._led_batch_locked(values)

    def lcd_telemetry(self, mode: str, roi_count: int, fps: int) -> None:
        """Best-effort LCD telemetry command; does not alter LED PWM values."""
        mode = "AUTO" if mode == "AUTO" else "MANUAL"
        roi_count = max(0, min(6, int(roi_count)))
        fps = max(0, min(255, int(fps)))
        with self.lock:
            if not self.connected():
                return
            assert self.device is not None
            self.device.write(f"INFO,{mode},{roi_count},{fps}\n".encode("ascii"))
            self.device.flush()
            self._read_ack_locked(b"S3ACK,INFO,OK", timeout=2.5)

    def lcd_event(self, mask: int) -> None:
        """Show selected LED setpoints after a successful PWM ACK."""
        if not (1 <= mask <= 63):
            raise ValueError("LCD mask must be in 1..63")
        with self.lock:
            if not self.connected():
                return
            assert self.device is not None
            self.device.write(f"EVT,{mask}\n".encode("ascii"))
            self.device.flush()
            self._read_ack_locked(b"S3ACK,EVT,OK", timeout=2.5)

    def read_lux(self) -> dict[str, object]:
        """Read BH1750 lux from ESP32; sensor failures do not affect LED controls."""
        with self.lock:
            if not self.connected():
                self.lux = None
                return {"ready": False, "lux": None, "error": "Chưa kết nối USB UART"}
            if not self.bh1750_ready:
                self.lux = None
                return {
                    "ready": False,
                    "lux": None,
                    "error": "Firmware chưa xác nhận BH1750 (I2C 0x23)",
                }
            try:
                assert self.device is not None
                self.device.write(b"LUX\n")
                self.device.flush()
                line = self._readline_locked(time.monotonic() + 3.0)
                if line.startswith(b"S3ERR,"):
                    self.lux = None
                    return {"ready": False, "lux": None, "error": line.decode("ascii", "replace")}
                if not line.startswith(b"S3ACK,LUX,"):
                    self.lux = None
                    detail = line.decode("ascii", "replace") or "không có phản hồi"
                    return {
                        "ready": True,
                        "lux": None,
                        "error": f"Phản hồi BH1750 không hợp lệ: {detail}",
                    }
                lux = float(line.split(b",", 2)[2])
                if not np.isfinite(lux):
                    raise ValueError("Giá trị lux không hữu hạn")
                lux = max(0.0, round(lux, 2))
                self.lux = lux
                return {"ready": True, "lux": lux, "error": ""}
            except (ConnectionError, TimeoutError, ValueError, IndexError, RuntimeError,
                    serial.SerialException) as exc:
                self.lux = None
                return {"ready": False, "lux": None, "error": str(exc)}

    def read_current(self) -> dict:
        """One request/response under the SAME UART lock as JPEG and PWM."""
        def unavailable(message):
            return {"ready": False, "current_a": None, "adc_mv": None,
                    "range_a": None, "error": message}

        with self.lock:
            if not self.connected():
                return unavailable("Chưa kết nối USB UART")
            if not self.acs712_supported:
                return unavailable("Firmware chưa hỗ trợ ACS712 · hãy nạp bản mới")
            try:
                assert self.device is not None
                self.device.write(b"AMP\n")
                self.device.flush()
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    line = self._readline_locked(deadline)
                    if line == b"S3ERR,ACS712_ADC_OR_RANGE":
                        return unavailable("ADC ngoài giới hạn · kiểm tra GPIO14, nguồn và thang đo")
                    if line == b"S3ERR,UNKNOWN_COMMAND":
                        return unavailable("Firmware không nhận lệnh AMP")
                    if not line.startswith(b"S3ACK,AMP,"):
                        continue
                    parts = line.split(b",")
                    if len(parts) != 5:
                        raise ValueError("Phản hồi ACS712 sai cấu trúc")
                    amps, adc_mv = float(parts[2]), float(parts[3])
                    range_a = int(parts[4])
                    if (not np.isfinite(amps) or not np.isfinite(adc_mv)
                            or range_a not in (5, 20, 30)
                            or not 0 <= amps <= range_a * 1.05 + 0.001
                            or not 150 <= adc_mv <= 3000):
                        raise ValueError("Giá trị ACS712 không hợp lệ")
                    return {"ready": True, "current_a": amps, "adc_mv": adc_mv,
                            "range_a": range_a, "error": ""}
                return unavailable("ESP32 không phản hồi lệnh AMP")
            except (ConnectionError, TimeoutError, ValueError, RuntimeError,
                    OSError, serial.SerialException) as exc:
                return unavailable(str(exc))

    def ping(self) -> str:
        with self.lock:
            if not self.connected():
                raise ConnectionError("Chưa kết nối COM")
            return self._ping_locked()

    def recover_camera(self) -> str:
        """Explicitly reinitialise camera profiles and verify a frame on ESP32."""
        with self.lock:
            if not self.connected():
                raise ConnectionError("Chưa kết nối COM")
            assert self.device is not None
            self.device.write(b"R")
            self.device.flush()
            line = self._readline_locked(time.monotonic() + 12.0)
            if not line.startswith(b"S3RECOVER,"):
                raise RuntimeError("Phản hồi phục hồi camera không hợp lệ: " + line.decode("ascii", "replace"))
            text = line.decode("ascii", "replace")
            self.camera_ready = b"CAMERA=1" in line
            self.ping_text = text
            self.last_error = "" if self.camera_ready else text
            self.frame_failures = 0
            self.last_recovery_at = time.time()
            return text

    def status(self) -> dict:
        return {"connected": self.connected(), "port": self.port,
                "baudrate": self.baudrate, "camera_ready": self.camera_ready, "lcd_ready": self.lcd_ready,
                "bh1750_ready": self.bh1750_ready, "lux": self.lux,
                "ping": self.ping_text, "error": self.last_error,
                "frames_received": self.frames_received,
                "sequence": self.last_sequence,
                "capture_wait_us": self.last_capture_wait_us,
                "frame_failures": self.frame_failures,
                "last_recovery_at": self.last_recovery_at}


serial_transport = SerialUARTTransport()


def notify_lcd_event(mask: int) -> None:
    """LCD is informational: a display failure never reverses a confirmed LED command."""
    if not hasattr(serial_transport, "lcd_event"):
        return  # keeps old mocks and existing integrations compatible
    try:
        serial_transport.lcd_event(mask)
    except Exception as exc:
        print("[LCD EVENT]", exc, flush=True)


def lcd_status_worker() -> None:
    """Send AUTO/MANUAL + ROI count + FPS regularly, even if camera stopped."""
    while not shutdown_event.is_set():
        if serial_transport.connected() and hasattr(serial_transport, "lcd_telemetry"):
            with state_lock:
                mode = MODE
                count = sum(bool(x) for x in roi_active)
                fps = max(0, min(255, round(latest_fps))) if serial_transport.camera_ready else 0
            try:
                serial_transport.lcd_telemetry(mode, count, fps)
            except Exception as exc:
                # UART failure to update the LCD does not claim LED control failed.
                print("[LCD INFO]", exc, flush=True)
        shutdown_event.wait(4.0)


def queue_background_build() -> None:
    global background_requested, background_building, background_progress, background_status_text
    with state_lock:
        background_images.clear()
        background_requested = True
        background_building = True
        background_progress = 0
        background_status_text = "Đang lấy background: 0/20"


def grayscale_feature(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (5, 5), 0)


def enhance_camera_preview(frame: np.ndarray) -> np.ndarray:
    """Reduce sensor noise while sharpening detail for display only."""
    denoised = cv2.bilateralFilter(frame, 7, 40, 40)
    softened = cv2.GaussianBlur(denoised, (0, 0), 1.1)
    return cv2.addWeighted(denoised, 2.1, softened, -1.1, 0)


def prepare_camera_frames(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """Map the complete camera frame onto the AI canvas and 16:9 preview."""
    # Keep natural left/right so named zones match their physical room locations.
    height, width = image.shape[:2]
    processing = cv2.resize(image, FRAME_SIZE, interpolation=cv2.INTER_LINEAR)

    preview_width, preview_height = PREVIEW_SIZE
    scale = min(preview_width / width, preview_height / height)
    display_width = round(width * scale)
    display_height = round(height * scale)
    display_x = (preview_width - display_width) // 2
    display_y = (preview_height - display_height) // 2
    preview = np.zeros((preview_height, preview_width, 3), dtype=image.dtype)
    preview[display_y:display_y + display_height, display_x:display_x + display_width] = cv2.resize(
        image, (display_width, display_height), interpolation=cv2.INTER_LINEAR)
    preview = enhance_camera_preview(preview)

    return processing, preview, (display_x, display_y, display_width, display_height)


def analyze_rois(
    frame: np.ndarray,
    preview_frame: np.ndarray | None = None,
    preview_region: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Person-only occupancy; PWM-scene background is diagnostic, NOT a trigger.

    YOLO runs in a separate CPU worker; frames can keep streaming over UART
    without waiting for inference. A scene change never turns on another ROI.
    """
    global roi_motion, roi_active, MODE, last_analysis_signature
    with state_lock:
        roi_grid = list(ROI_GRID)
    gray = grayscale_feature(frame)
    state = vision.evaluate(gray)
    active = list(state['active'])
    motions = [0.0] * NUM_LED  # AI confidence per zone (legacy key is roi_motion)
    for person in state['boxes']:
        zone = assign_person_to_zone(person, roi_grid)
        if zone is not None:
            motions[zone] = max(motions[zone], float(person[4]) * 100.0)

    with state_lock:
        roi_motion[:] = motions
        roi_active[:] = active
        current_mode = MODE
    analysis_signature = (current_mode, state['ready'], state['fresh'], state['settling'],
                          tuple(state['zones']), tuple(active))
    if analysis_signature != last_analysis_signature:
        logger.info('AI state mode=%s ready=%s fresh=%s settling=%s people=%d detected_zones=%s active_zones=%s',
                    current_mode, state['ready'], state['fresh'], state['settling'],
                    state['people'], [i for i, found in enumerate(state['zones']) if found],
                    [i for i, found in enumerate(active) if found])
        last_analysis_signature = analysis_signature

    # All automatic LED switching is strictly gated on fresh valid AI results.
    # During lamp PWM settling, KEEP the previous state; never infer occupancy
    # from large illumination differences, and never use a missing model as 0 people.
    if not state['ready'] or (not state['can_auto'] and not state['settling']):
        with control_lock:
            with state_lock:
                if MODE == 'AUTO':
                    MODE = 'MANUAL'
                    serial_transport.last_error = ('AUTO đã tạm dừng: AI chưa sẵn sàng hoặc dữ liệu AI quá cũ. '
                                                   'Đèn giữ mức PWM đã xác nhận; hãy kiểm tra model/camera.')
    elif state['fresh'] and not state['settling']:
        try:
            with control_lock:
                with state_lock:
                    if MODE != 'AUTO':
                        target = None
                    else:
                        selected = (LIGHTING_MODES.get(LIGHTING_MODE, LIGHTING_MODES['FULL'])
                                    if LIGHTING_MODE_ENABLED else LIGHTING_MODES['FULL'])
                        preset = selected['pwms']
                        if LIGHTING_MODE_ENABLED and LIGHTING_MODE == 'EXAM':
                            target = list(preset)
                        else:
                            target = [int(preset[i]) if active[i] else 0 for i in range(NUM_LED)]
                    current = list(last_led_pwm)
                if target is not None and target != current:
                    serial_transport.led_batch(target)
        except Exception as exc:
            serial_transport.last_error = f'AUTO PWM: {exc}'
            logger.exception('AUTO PWM failed: %s', exc)

    out = frame.copy() if preview_frame is None else preview_frame.copy()
    if preview_frame is not None:
        if preview_region is None:
            raise ValueError("Thiếu vùng ánh xạ preview")
        offset_x, offset_y, region_width, region_height = preview_region
        scale_x = region_width / FRAME_SIZE[0]
        scale_y = region_height / FRAME_SIZE[1]
    else:
        offset_x = offset_y = 0
        scale_x = scale_y = 1.0

    for px1, py1, px2, py2, conf in state['boxes']:
        p1 = (offset_x + round(px1 * scale_x), offset_y + round(py1 * scale_y))
        p2 = (offset_x + round(px2 * scale_x), offset_y + round(py2 * scale_y))
        cv2.rectangle(out, p1, p2, (52, 226, 74), max(1, round(2 * scale_x)))
        cv2.putText(out, f'PERSON {conf*100:.0f}%',
                    (p1[0], max(12, p1[1] - round(5 * scale_y))),
                    cv2.FONT_HERSHEY_SIMPLEX, .47 * scale_x,
                    (40, 244, 60), max(1, round(2 * scale_x)), cv2.LINE_AA)

    if not state['ready']:
        status_text, status_color = 'AI MODEL NOT READY - AUTO BLOCKED', (0, 50, 255)
    elif state['settling']:
        status_text, status_color = 'PWM SETTLING - HOLD', (0, 220, 255)
    elif not state['fresh']:
        status_text, status_color = 'WAITING FOR PERSON AI...', (0, 220, 255)
    else:
        status_text = ''
    if status_text:
        cv2.putText(out, status_text,
                    (offset_x + round(140 * scale_x),
                     offset_y + round(440 * scale_y)),
                    cv2.FONT_HERSHEY_SIMPLEX, .54 * scale_x,
                    status_color, max(1, round(2 * scale_x)), cv2.LINE_AA)

    return out


def camera_worker() -> None:
    global latest_jpeg, latest_frame, latest_frame_id, latest_fps
    global background_feature, background_requested, background_building
    global background_progress, background_status_text, last_image_error
    times: deque[float] = deque(maxlen=30)
    while not shutdown_event.is_set():
        if not serial_transport.connected() or not serial_transport.camera_ready:
            time.sleep(0.15)
            continue
        try:
            jpeg, meta = serial_transport.frame()
            img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("Không giải mã được JPEG từ ESP32")
            processing_frame, preview_frame, preview_region = prepare_camera_frames(img)

            with state_lock:
                do_bg = background_requested
                if do_bg:
                    background_images.append(grayscale_feature(processing_frame))
                    background_progress = min(100, int(len(background_images) * 100 / 20))
                    background_status_text = f"Đang lấy background: {len(background_images)}/20"
                    if len(background_images) >= 20:
                        background_feature = np.median(np.stack(background_images[:20], axis=0), axis=0).astype(np.uint8)
                        background_requested = False
                        background_building = False
                        background_progress = 100
                        background_status_text = "Background sẵn sàng"
                        background_images.clear()
                mode = MODE
            # AI receives the RAW image, never an image with ROI overlay.
            vision.submit_frame(processing_frame)
            # Show six ROI rectangles in both AUTO and MANUAL. analyze_rois
            # only sends LED PWM commands while MODE == AUTO.
            processed = analyze_rois(processing_frame, preview_frame, preview_region)
            now = time.monotonic()
            times.append(now)
            if len(times) >= 2 and times[-1] > times[0]:
                fps = (len(times) - 1) / (times[-1] - times[0])
            else:
                fps = 0.0
            status = serial_transport.status()
            cv2.putText(processed, f"UART {status['port']} | {fps:.1f} FPS | {meta['width']}x{meta['height']}",
                        (10, PREVIEW_SIZE[1] - 12), cv2.FONT_HERSHEY_SIMPLEX,
                        0.58, (0, 255, 255), 2, cv2.LINE_AA)
            ok, encoded = cv2.imencode(".jpg", processed, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if not ok:
                raise ValueError("Không mã hóa được frame cho giao diện")
            with frame_lock:
                latest_frame = processed
                latest_jpeg = encoded.tobytes()
                latest_frame_id = meta["sequence"]
                latest_fps = fps
            last_image_error = ""
        except Exception as exc:
            error_text = str(exc)
            if error_text != last_image_error:
                logger.exception('Camera/UART frame failed: %s', exc)
            last_image_error = error_text
            serial_transport.last_error = error_text
            # On a framebuffer failure, don't keep a stale video as if it were live.
            if "FRAME_BUFFER_NULL" in str(exc) or "CAMERA_NOT_READY" in str(exc):
                with frame_lock:
                    latest_jpeg = None
            time.sleep(0.30 if "FRAME_BUFFER_NULL" in str(exc) else 0.12)


@app.route("/")
def index():
    return render_template("index.html", roi_defaults=ROI_DEFAULTS)


@app.route("/custom-image/<slot>")
def custom_image(slot: str):
    """Serve logo/student/student-ID PNG or JPEG with any filename in its own folder.

    No uploads or remote paths accepted; images are read locally, only from
    the three whitelisted custom slots. Cache is disabled so replacements
    appear as soon as the dashboard is reloaded.
    """
    image_path = find_custom_image(slot)
    if image_path is None:
        abort(404, description="Chưa đặt ảnh PNG/JPG/JPEG vào thư mục tương ứng")
    mime = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
    response = send_file(image_path, mimetype=mime, conditional=False)
    response.headers["Cache-Control"] = "no-store, max-age=0"
    return response


@app.route("/video_feed")
@app.route("/video")
def video_feed():
    def generate():
        last_sent = None
        while not shutdown_event.is_set():
            with frame_lock:
                data = latest_jpeg
                frame_id = latest_frame_id
            if data is None or frame_id == last_sent:
                time.sleep(0.02)
                continue
            last_sent = frame_id
            yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                   + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/voice/transcribe", methods=["POST"])
def voice_transcribe():
    """Transcribe browser-captured mono PCM16 audio locally; no cloud speech service."""
    audio = request.get_data(cache=False)
    max_audio_bytes = VOICE_SAMPLE_RATE * 2 * 20
    if len(audio) < VOICE_SAMPLE_RATE or len(audio) > max_audio_bytes or len(audio) % 2:
        return jsonify({"ok": False, "error": "Bản ghi micro không hợp lệ hoặc quá dài."}), 400
    try:
        candidates = transcribe_pcm16_candidates(audio)
    except VoiceModelUnavailable as exc:
        return jsonify({"ok": False, "error": str(exc)}), 503
    except Exception as exc:
        logger.exception("Offline speech recognition failed: %s", exc)
        return jsonify({"ok": False, "error": "Không nhận dạng được âm thanh. Hãy thử nói lại."}), 500
    text = candidates[0] if candidates else ""
    for candidate in candidates:
        try:
            parse_command(candidate)
        except ChatCommandError:
            continue
        text = candidate
        break
    if not text:
        return jsonify({"ok": False, "error": "Chưa nhận ra lời nói. Hãy nói rõ hơn và thử lại."}), 422
    return jsonify({"ok": True, "text": text})


@app.route("/voice/status")
def voice_status_endpoint():
    return jsonify({"ok": True, **voice_status()})


@app.route("/serial/ports")
def list_ports():
    return jsonify({"ok": True, "ports": serial_transport.available_ports(),
                    "default_port": DEFAULT_SERIAL_PORT, "baudrate": SERIAL_BAUD})


@app.route("/serial/connect", methods=["POST"])
def connect_serial():
    data = request.get_json(silent=True) or {}
    port = str(data.get("port") or DEFAULT_SERIAL_PORT)
    baud = int(data.get("baudrate", SERIAL_BAUD))
    try:
        with frame_lock:
            global latest_jpeg
            latest_jpeg = None
        with control_lock:
            pong = serial_transport.connect(port, baud)
            with state_lock:
                global MODE, background_feature, background_requested, background_building
                global background_progress, background_status_text
                MODE = "MANUAL"
                background_feature = None
                background_requested = False
                background_building = False
                background_images.clear()
                background_progress = 0
                background_status_text = "Chưa lấy background"
                last_led_pwm[:] = [0] * NUM_LED
            vision.reset_scene()
            vision.notify_pwm([0] * NUM_LED)
        return jsonify({"ok": True, "port": port, "baudrate": baud,
                        "ping": pong, "camera_ready": serial_transport.camera_ready,
                        "message": "USB UART connected"})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 503


@app.route("/serial/recover-camera", methods=["POST"])
def recover_serial_camera():
    global latest_jpeg, last_image_error
    try:
        result = serial_transport.recover_camera()
        with frame_lock:
            latest_jpeg = None
        last_image_error = "" if serial_transport.camera_ready else result
        return jsonify({"ok": serial_transport.camera_ready,
                        "camera_ready": serial_transport.camera_ready,
                        "result": result,
                        "message": "Camera đã phục hồi" if serial_transport.camera_ready else "Không lấy được frame; xem README"}), (200 if serial_transport.camera_ready else 503)
    except Exception as exc:
        last_image_error = str(exc)
        return jsonify({"ok": False, "error": str(exc), "camera_ready": False}), 503


@app.route("/camera/capture", methods=["POST"])
def capture_camera_image():
    try:
        jpeg, meta = serial_transport.capture_max_resolution()
        logger.info("Captured OV3660 still image: %sx%s, %s bytes",
                    meta["width"], meta["height"], meta["jpeg_bytes"])
        response = Response(jpeg, mimetype="image/jpeg")
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Camera-Width"] = str(meta["width"])
        response.headers["X-Camera-Height"] = str(meta["height"])
        return response
    except Exception as exc:
        logger.warning("OV3660 max-resolution capture failed: %s", exc)
        return jsonify({"ok": False, "error": str(exc)}), 503


@app.route("/serial/disconnect", methods=["POST"])
def disconnect_serial():
    with control_lock:
        serial_transport.disconnect()
        with state_lock:
            global MODE
            MODE = "MANUAL"
            last_led_pwm[:] = [0] * NUM_LED
    return jsonify({"ok": True})


@app.route("/test_esp")
def test_esp():
    try:
        ping = serial_transport.ping()
        return jsonify({"ok": True, "port": serial_transport.port, "ping": ping,
                        "camera_ready": serial_transport.camera_ready})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 503


@app.route("/status")
def get_status():
    hw = serial_transport.status()
    if hasattr(serial_transport, "read_lux"):
        lux_info = serial_transport.read_lux()
    else:
        lux_info = {
            "ready": hw.get("bh1750_ready", False),
            "lux": hw.get("lux"),
            "error": "",
        }
    hw["lux"] = lux_info["lux"]
    hw["bh1750_ready"] = lux_info["ready"]
    hw["bh1750_error"] = lux_info.get("error", "")
    current_info = (serial_transport.read_current()
                    if hasattr(serial_transport, "read_current") else
                    {"ready": False, "current_a": None, "adc_mv": None,
                     "range_a": None, "error": "ACS712 chưa được hỗ trợ"})
    electrical_info = energy_meter.update(
        current_info["current_a"] if current_info["ready"] else None
    )
    with state_lock:
        body = {
            "mode": MODE, "lighting_mode": LIGHTING_MODE,
            "machine_ip": MACHINE_IP,
            "machine_url": f"http://{MACHINE_IP}:5000" if MACHINE_IP != "Không xác định" else "",
            "lighting_mode_enabled": LIGHTING_MODE_ENABLED,
            "lighting_modes": {k: v["label"] for k, v in LIGHTING_MODES.items()},
            "lighting_mode_percentages": SCENARIO_PERCENTAGES[
                LIGHTING_MODE_SCENARIOS[LIGHTING_MODE]
            ],
            "led_percent": [pwm_to_percent(p) for p in last_led_pwm],
            "zone_names": [roi["name"] for roi in ROIS],
            "esp32_online": hw["connected"],
            "display_status": ("OFFLINE" if not hw["camera_ready"]
                               else "AI OFFLINE" if not vision.status()["ai_ready"]
                               else "PERSON" if any(roi_active) else "NORMAL"),
            "led_pwm": list(last_led_pwm), "roi_motion": list(roi_motion),
            "roi_active": list(roi_active),
            "rois": [
                {**spec, "detected": bool(roi_active[i]),
                 "pixels": round(float(roi_motion[i]), 1), "metric": "AI confidence %"}
                for i, spec in enumerate(ROIS)
            ],
            "background_progress": background_progress,
            "background_building": background_building,
            "background_status": background_status_text,
            "camera_error": last_image_error,
            "fps": round(latest_fps, 2), "frame_id": latest_frame_id,
            "serial_port": hw["port"], "serial_baud": hw["baudrate"],
            "serial_connected": hw["connected"], "camera_ready": hw["camera_ready"],
            "lcd_ready": hw.get("lcd_ready", False),
            "bh1750_ready": hw.get("bh1750_ready", False),
            "bh1750_error": hw.get("bh1750_error", ""),
            "lux": hw.get("lux"),
            "acs712_ready": current_info["ready"],
            "current_a": current_info["current_a"],
            "acs712_adc_mv": current_info["adc_mv"],
            "acs712_range_a": current_info["range_a"],
            "acs712_error": current_info["error"],
            "supply_voltage_v": electrical_info["voltage_v"],
            "power_w": electrical_info["power_w"],
            "energy_wh": electrical_info["energy_wh"],
            "serial_error": hw["error"], "ping": hw["ping"],
            "serial_frames": hw["frames_received"],
            "camera_frame_failures": hw["frame_failures"],
            **vision.status(),
        }
    return jsonify(body)


@app.route("/roi-config", methods=["POST"])
def save_roi_config():
    global ROIS, ROI_GRID
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"ok": False, "error": "Cần JSON có danh sách rois"}), 400
    try:
        normalized = normalize_roi_specs(data.get("rois"))
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400

    with control_lock:
        temp_path = ROI_CONFIG_PATH.with_suffix(".json.tmp")
        try:
            temp_path.write_text(json.dumps({
                "coordinate_version": ROI_CONFIG_VERSION,
                "rois": normalized,
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            temp_path.replace(ROI_CONFIG_PATH)
        except OSError as exc:
            temp_path.unlink(missing_ok=True)
            logger.exception("Could not save ROI configuration: %s", exc)
            return jsonify({"ok": False, "error": f"Không lưu được cấu hình ROI: {exc}"}), 500
        with state_lock:
            ROIS = normalized
            ROI_GRID = [(roi["x"], roi["y"], roi["x"] + roi["w"], roi["y"] + roi["h"])
                        for roi in normalized]
            vision.set_rois(ROI_GRID)
    logger.info("Saved ROI configuration: %s", ROI_CONFIG_PATH)
    return jsonify({"ok": True, "rois": normalized})


@app.route("/mode", methods=["POST"])
def set_mode():
    global MODE
    data = request.get_json(silent=True) or request.form.to_dict()
    new_mode = str(data.get("mode", "MANUAL")).upper()
    if new_mode not in ("AUTO", "MANUAL"):
        return jsonify({"ok": False, "error": "Mode phải là AUTO hoặc MANUAL"}), 400
    if not serial_transport.connected():
        logger.warning('AUTO mode rejected: USB UART is disconnected')
        return jsonify({"ok": False, "error": "Hãy kết nối USB UART trước"}), 503
    with control_lock:
        if new_mode == "AUTO":
            if not serial_transport.camera_ready:
                logger.warning('AUTO mode rejected: camera is not ready')
                return jsonify({"ok": False, "error": "Camera chưa sẵn sàng; LED MANUAL vẫn hoạt động"}), 503
            info = vision.status()
            if not info['ai_ready']:
                logger.warning('AUTO mode rejected: AI not ready (%s)', info['ai_error'])
                return jsonify({"ok": False, "error": "AI chưa sẵn sàng: " + info['ai_error'] + ". Chạy cai_ai_model_windows.bat"}), 503
            if info['ai_age'] is None or info['ai_age'] > MAX_AI_GAP_SECONDS:
                logger.warning('AUTO mode rejected: YOLO result stale (age=%s)', info['ai_age'])
                return jsonify({"ok": False, "error": "Chưa có kết quả YOLO mới từ camera; kiểm tra luồng ảnh và AI"}), 503
        with state_lock:
            MODE = new_mode
        logger.info('Control mode changed to %s', new_mode)
    return jsonify({"ok": True, "mode": new_mode})


@app.route("/lighting_mode", methods=["POST"])
def set_lighting_mode():
    global LIGHTING_MODE, LIGHTING_MODE_ENABLED
    data = request.get_json(silent=True) or request.form.to_dict()
    name = str(data.get("mode", data.get("lighting_mode", "STANDARD_STUDY"))).upper()
    if name not in LIGHTING_MODES:
        return jsonify({"ok": False, "error": "Chế độ không hợp lệ", "modes": list(LIGHTING_MODES)}), 400
    # Preserve old /lighting_mode API: when 'enabled' is omitted, selecting a
    # preset enables it, including callers written for the supplied Python.
    enabled = data.get("enabled", True)
    if isinstance(enabled, str):
        enabled = enabled.strip().lower() in ("true", "1", "yes", "on")
    enabled = bool(enabled)
    with control_lock:
        with state_lock:
            current_mode = MODE
            active_zones = list(roi_active)
            previous_pwms = list(last_led_pwm)
        target = None
        if enabled:
            preset = LIGHTING_MODES[name]["pwms"]
            if current_mode == "AUTO" and name != "EXAM":
                target = [int(preset[index]) if active_zones[index] else 0
                          for index in range(NUM_LED)]
            else:
                target = list(preset)
        if target is not None and target != previous_pwms:
            try:
                serial_transport.led_batch(target)
                changed_mask = sum(
                    1 << index for index in range(NUM_LED)
                    if previous_pwms[index] != target[index]
                )
                notify_lcd_event(changed_mask or 63)
            except Exception as exc:
                return jsonify({"ok": False, "error": str(exc)}), 503
        with state_lock:
            LIGHTING_MODE = name
            LIGHTING_MODE_ENABLED = enabled
    return jsonify({"ok": True, "mode": name, "name": LIGHTING_MODES[name]["label"],
                    "enabled": enabled, "lighting_mode": name,
                    "pwms": LIGHTING_MODES[name]["pwms"],
                    "percentages": SCENARIO_PERCENTAGES[LIGHTING_MODE_SCENARIOS[name]]})


@app.route("/manual", methods=["POST"])
def manual_batch():
    data = request.get_json(silent=True) or request.form.to_dict()
    values = data.get("pwms", data.get("values"))
    if values is None:
        try:
            values = [data[f"led{i}"] for i in range(NUM_LED)]
        except KeyError:
            return jsonify({"ok": False, "error": "Cần danh sách pwms gồm 6 giá trị"}), 400
    if isinstance(values, str):
        try:
            values = json.loads(values)
        except json.JSONDecodeError:
            values = [x.strip() for x in values.split(",")]
    if len(values) != NUM_LED:
        return jsonify({"ok": False, "error": "Cần 6 giá trị PWM"}), 400
    try:
        values = [max(0, min(255, int(x))) for x in values]
        with control_lock:
            with state_lock:
                previous = list(last_led_pwm)
            serial_transport.led_batch(values)
            changed_mask = sum(1 << i for i in range(NUM_LED) if previous[i] != values[i])
            notify_lcd_event(changed_mask or 63)
            with state_lock:
                global MODE
                MODE = "MANUAL"
        return jsonify({"ok": True, "pwms": values, "mode": "MANUAL"})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 503


@app.route("/manual_led", methods=["POST"])
def manual_led():
    data = request.get_json(silent=True) or request.form.to_dict()
    led_id = data.get("id", data.get("led_id", 0))
    pwm = data.get("pwm", 0)
    try:
        with control_lock:
            serial_transport.led(int(led_id), int(pwm))
            if 0 <= int(led_id) < NUM_LED:
                notify_lcd_event(1 << int(led_id))
            with state_lock:
                global MODE
                MODE = "MANUAL"
        return jsonify({"ok": True, "id": int(led_id), "pwm": int(pwm), "mode": "MANUAL"})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 503


@app.route("/all_off", methods=["POST", "GET"])
def all_off():
    try:
        with control_lock:
            serial_transport.led_batch([0] * NUM_LED)
            notify_lcd_event(63)
            with state_lock:
                last_led_pwm[:] = [0] * NUM_LED
                global MODE
                MODE = "MANUAL"
        return jsonify({"ok": True, "pwms": [0] * NUM_LED, "mode": "MANUAL"})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 503


@app.route("/reset", methods=["POST", "GET"])
def reset_background():
    if not serial_transport.connected() or not serial_transport.camera_ready:
        return jsonify({"ok": False, "error": "Camera/USB UART chưa sẵn sàng"}), 503
    vision.clear_background()
    queue_background_build()
    return jsonify({"ok": True, "message": "Đã xóa nền thích nghi; đang lấy 20 frame tham chiếu. AI vẫn nhận diện người."})


def _completed_spoken_reply(command, values: list[int]) -> str:
    """Produce one natural reply ONLY after a successful UART ACK."""
    all_zones = len(command.zones) == NUM_LED
    names = "tất cả các đèn" if all_zones else "đèn " + " và ".join(
        "vùng " + ZONE_NAMES[i].lower() for i in command.zones
    )
    if command.kind == "relative":
        levels = " và ".join(
            f"{ZONE_NAMES[i].lower()} {pwm_to_percent(values[i])} phần trăm"
            for i in command.zones
        )
        # Clamping at 0%/100% may prevent a requested increase/decrease;
        # report the resulting setpoint instead of claiming a change that did not occur.
        return f"Được rồi, đã điều chỉnh độ sáng {names}. Mức hiện tại: {levels}."
    if command.percent == 0:
        return f"Được rồi, đã tắt {names}."
    return f"Được rồi, đã bật {names} ở mức {command.percent} phần trăm."


@app.route("/chat/preview", methods=["POST"])
def chat_preview():
    """Legacy validation endpoint; no PWM output and no pre-action spoken reply."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("message"), str):
        return jsonify({"ok": False, "error": "Cần JSON có trường 'message' là văn bản."}), 400
    try:
        command = parse_command(data["message"])
    except ChatCommandError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    if command.kind in ("help", "status"):
        return jsonify({"ok": True, "action": command.kind, "speak_before": ""})
    if not serial_transport.connected():
        return jsonify({"ok": False, "error": "ESP32 chưa kết nối. Hãy kết nối COM trước khi ra lệnh."}), 503
    # Retain read-only endpoint for older clients, but it never requests pre-action speech.
    return jsonify({"ok": True, "action": command.kind, "speak_before": "",
                    "zones": list(command.zones), "deprecated": True})


@app.route("/chat", methods=["POST"])
def chat_control():
    """Parse Vietnamese commands locally, then commit only on ESP32 ACK."""
    global MODE
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("message"), str):
        return jsonify({"ok": False, "error": "Cần JSON có trường 'message' là văn bản."}), 400
    try:
        command = parse_command(data["message"])
    except ChatCommandError as exc:
        return jsonify({"ok": False, "error": str(exc), "reply": str(exc)}), 400
    if command.kind == "help":
        return jsonify({"ok": True, "reply": help_text(), "action": "help"})
    if command.kind == "status":
        if not serial_transport.connected():
            return jsonify({"ok": True, "reply": "ESP32 chưa kết nối. Không thể xác minh mức sáng hiện tại của các đèn.",
                            "action": "status", "connected": False})
        with state_lock:
            values = list(last_led_pwm)
            mode = MODE
        summary = "; ".join(f"{ZONE_NAMES[i]} {pwm_to_percent(p)}%" for i, p in enumerate(values))
        return jsonify({"ok": True, "reply": f"Chế độ {mode}. Mức PWM đã xác nhận gần nhất: {summary}.",
                        "action": "status", "pwms": values, "mode": mode,
                        "connected": serial_transport.connected()})
    if not serial_transport.connected():
        return jsonify({"ok": False, "error": "Chưa kết nối ESP32. Hãy chọn COM và bấm Kết nối USB-UART trước.",
                        "reply": "Chưa kết nối ESP32. Hãy kết nối cổng COM trước khi điều khiển đèn."}), 503

    try:
        with control_lock:
            # Hold the command lock across read-modify-write and mode change.
            with state_lock:
                values = list(last_led_pwm)
            for i in command.zones:
                if command.kind == "relative":
                    percent = max(0, min(100, pwm_to_percent(values[i]) + command.delta))
                else:
                    percent = command.percent
                values[i] = percent_to_pwm(percent)
            serial_transport.led_batch(values)  # updates state only after S3ACK
            notify_lcd_event(sum(1 << i for i in command.zones))
            with state_lock:
                MODE = "MANUAL"
        # Only build the success reply AFTER led_batch returned the required UART ACK.
        reply = _completed_spoken_reply(command, values)
        return jsonify({"ok": True, "reply": reply, "speak_after": reply, "action": command.kind,
                        "zones": list(command.zones), "pwms": values,
                        "percent": command.percent, "mode": "MANUAL"})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc),
                        "reply": "ESP32 chưa xác nhận lệnh. Không thể bảo đảm đèn đã đổi trạng thái: " + str(exc)}), 503


@app.route("/lighting_modes")
def lighting_modes():
    return jsonify({
        mode: {
            "label": preset["label"],
            "pwms": preset["pwms"],
            "percentages": SCENARIO_PERCENTAGES[LIGHTING_MODE_SCENARIOS[mode]],
        }
        for mode, preset in LIGHTING_MODES.items()
    })


def main() -> None:
    print("=" * 60)
    print("SMART LIGHT - USB UART | ESP32 Arduino core 3.3.12")
    print("Open http://127.0.0.1:5000 then select COM and 921600 baud")
    print("Close Arduino Serial Monitor before connecting from this app")
    threading.Thread(target=ai_worker, args=(vision, shutdown_event), name="person-ai-worker", daemon=True).start()
    threading.Thread(target=camera_worker, name="uart-camera-worker", daemon=True).start()
    threading.Thread(target=lcd_status_worker, name="lcd-status-worker", daemon=True).start()
    try:
        app.run(host="0.0.0.0", port=5000, threaded=True, debug=False, use_reloader=False)
    finally:
        shutdown_event.set()
        serial_transport.disconnect()


if __name__ == "__main__":
    main()
