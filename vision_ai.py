"""Smart Light vision: YOLOv8n person-only + PWM-aware adaptive backgrounds.

AI alone decides occupancy: illumination/background residuals are diagnostics only.
No false motion fallback is used when the AI model is unavailable.
The inference worker is separate from camera/UART so video retains its FPS.
"""
from __future__ import annotations

import hashlib
import logging
import threading
import time
import urllib.request
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent / 'models'
MODEL_PATH = MODEL_DIR / 'yolov8n.onnx'
MODEL_URL = 'https://huggingface.co/webml/yolov8n/resolve/main/onnx/yolov8n.onnx'
MODEL_SHA256 = '190ba5f1e61411a001683e349d6b2cdb0804c0dc67a5e34cd8ff6fd00ee54b4d'
MODEL_INPUT_SIZE = 640
MIN_CONFIDENCE = 0.40
ZONE_CONFIDENCE_THRESHOLDS = (0.0001, 0.01, 0.10, 0.01, 0.01, 0.02)
SETTLE_SECONDS = 1.25
DETECTION_FRESH_SECONDS = 2.7
MAX_AI_GAP_SECONDS = 5.5
OFF_HOLD_SECONDS = 4.5
MIN_INFER_INTERVAL = 0.30
logger = logging.getLogger('smartlight.vision')


def model_installed() -> bool:
    return MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1_000_000


def download_model() -> Path:
    """Explicit setup action; never downloads in a camera or web request thread."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if MODEL_PATH.exists() and _sha256(MODEL_PATH) == MODEL_SHA256:
        return MODEL_PATH
    temp = MODEL_PATH.with_suffix('.onnx.partial')
    try:
        req = urllib.request.Request(MODEL_URL, headers={'User-Agent': 'SmartLightICTU/1.0'})
        with urllib.request.urlopen(req, timeout=45) as response, temp.open('wb') as fout:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                fout.write(block)
        if _sha256(temp) != MODEL_SHA256:
            raise ValueError('SHA256 model không khớp; không sử dụng file tải về')
        temp.replace(MODEL_PATH)
        return MODEL_PATH
    finally:
        temp.unlink(missing_ok=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for piece in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(piece)
    return digest.hexdigest()


class PersonDetector:
    """YOLOv8n detection using only opencv-python, no torch/ultralytics needed."""
    def __init__(self, model_path: Path = MODEL_PATH, confidence: float = MIN_CONFIDENCE):
        if not model_path.exists():
            raise FileNotFoundError('Thiếu models/yolov8n.onnx; chạy cai_ai_model_windows.bat')
        self.net = cv2.dnn.readNetFromONNX(str(model_path))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.confidence = confidence

    def detect(self, frame: np.ndarray) -> list[tuple[int, int, int, int, float]]:
        height, width = frame.shape[:2]
        side = MODEL_INPUT_SIZE
        factor = min(side / width, side / height)
        resized_w, resized_h = round(width * factor), round(height * factor)
        left, top = (side - resized_w) // 2, (side - resized_h) // 2
        canvas = np.full((side, side, 3), 114, dtype=np.uint8)
        canvas[top:top + resized_h, left:left + resized_w] = cv2.resize(
            frame, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 255.0, (side, side), swapRB=True, crop=False)
        self.net.setInput(blob)
        raw = self.net.forward()
        pred = np.asarray(raw)
        if pred.ndim == 3:
            pred = pred[0]
        if pred.ndim != 2:
            raise ValueError(f'Định dạng đầu ra ONNX không hỗ trợ: {pred.shape}')
        # YOLOv8 can expose either [8400,84] or [84,8400]. Accept both
        # layouts instead of treating a valid transposed tensor as an unsupported format.
        if pred.shape[0] == 84 and pred.shape[1] != 84:
            pred = pred.T
        elif pred.shape[1] == 84:
            pass
        elif pred.shape[0] == 85 or pred.shape[1] == 85:
            raise ValueError('Model có đầu ra 85 thuộc định dạng khác YOLOv8; cần YOLOv8n ONNX không có objectness')
        else:
            raise ValueError(f'Model không phải YOLOv8 COCO: {pred.shape}')
        if pred.shape[1] != 84:
            raise ValueError(f'Model không phải YOLOv8 COCO 84 cột: {pred.shape}')
        # COCO class 0 = person. Layout: [cx,cy,w,h, 80 class scores].
        # COCO index 0 is the person class, stored at column 4.
        scores = pred[:, 4].astype(np.float32)
        candidates = np.where(scores >= self.confidence)[0]
        rects: list[list[int]] = []
        confs: list[float] = []
        for i in candidates:
            cx, cy, w, h = (float(v) for v in pred[i, :4])
            x1 = int(max(0, min(width - 1, (cx - w / 2 - left) / factor)))
            y1 = int(max(0, min(height - 1, (cy - h / 2 - top) / factor)))
            x2 = int(max(0, min(width, (cx + w / 2 - left) / factor)))
            y2 = int(max(0, min(height, (cy + h / 2 - top) / factor)))
            if x2 - x1 < 12 or y2 - y1 < 18:
                continue
            rects.append([x1, y1, x2 - x1, y2 - y1])
            confs.append(float(scores[i]))
        if not rects:
            return []
        keep = cv2.dnn.NMSBoxes(rects, confs, self.confidence, 0.45)
        result = []
        for idx in np.asarray(keep).reshape(-1):
            x, y, w, h = rects[int(idx)]
            result.append((x, y, x + w, y + h, confs[int(idx)]))
        return result


def assign_person_to_zone(box: tuple, rois: list[tuple[int,int,int,int]]) -> int | None:
    """One person -> ONE best zone, preventing adjacent LED activations.

    Primarily use a point near the feet (bottom-centre, 92% body height).
    If it lies in the gap between ROI columns, score the lower body overlap
    instead of assigning arbitrary nearby zones. Don't use the whole bounding box.
    """
    x1, y1, x2, y2 = box[:4]
    x = (x1 + x2) / 2
    y = y1 + (y2 - y1) * 0.92
    hits = []
    for i, (a, b, c, d) in enumerate(rois):
        if a <= x < c and b <= y < d:
            # Overlapping upper ROIs: choose the smallest normalized distance.
            distance = ((x - (a + c) / 2) / max(1, c - a)) ** 2 + ((y - (b + d) / 2) / max(1, d - b)) ** 2
            hits.append((distance, i))
    if hits:
        return min(hits)[1]
    # If footpoint falls in gaps, evaluate only bottom 30% of the person box.
    body_top = y1 + (y2 - y1) * 0.70
    area = max(1.0, (x2 - x1) * (y2 - body_top))
    overlaps = []
    for i, (a, b, c, d) in enumerate(rois):
        w = max(0.0, min(x2, c) - max(x1, a))
        h = max(0.0, min(y2, d) - max(body_top, b))
        overlaps.append((w * h / area, i))
    score, index = max(overlaps)
    return index if score >= 0.20 else None


def person_box_matches_zone(box: tuple, zone: int, rois: list[tuple[int, int, int, int]]) -> bool:
    x1, y1, x2, y2 = box[:4]
    width, height = x2 - x1, y2 - y1
    roi_x1, roi_y1, roi_x2, roi_y2 = rois[zone]
    if zone == 0:
        center_x = (x1 + x2) / 2
        roi_width = roi_x2 - roi_x1
        return (32 <= width <= roi_width * 0.35 and 25 <= height <= 72
                and y2 >= roi_y2 - 25
                and roi_x1 + roi_width * 0.20 <= center_x <= roi_x2 - roi_width * 0.20)
    if zone == 1:
        aspect_ratio = height / max(1, width)
        return 35 <= width <= 100 and 18 <= height <= 160 and 0.8 <= aspect_ratio <= 4.0
    return True


def pwm_signature(values: list[int] | tuple[int, ...]) -> tuple[int, ...]:
    """Coarse PWM bins prevent unbounded background cache on slider changes."""
    return tuple(0 if v <= 0 else 1 + min(3, (int(v) - 1) // 64) for v in values)


class AdaptiveBackground:
    """Per-illumination-scene reference; diagnostics not occupancy trigger."""
    def __init__(self, max_scenes: int = 8):
        self.cache: OrderedDict[tuple[int, ...], np.ndarray] = OrderedDict()
        self.max_scenes = max_scenes
        self.frames = 0
        self.last_signature: tuple[int,...] | None = None

    def reset(self) -> None:
        self.cache.clear()
        self.frames = 0
        self.last_signature = None

    def update(self, gray: np.ndarray, signature: tuple[int, ...], safe: bool) -> float:
        """Never learn a person/transition. Background is brightness diagnostic only."""
        if not safe:
            return 0.0
        src = gray.astype(np.float32)
        old = self.cache.get(signature)
        if old is None:
            self.cache[signature] = src.copy()
            if len(self.cache) > self.max_scenes:
                self.cache.popitem(last=False)
            self.frames = 1
            self.last_signature = signature
            return 0.0
        residual = float(np.mean(cv2.absdiff(gray, old.astype(np.uint8))))
        cv2.accumulateWeighted(src, old, 0.015)
        self.cache.move_to_end(signature)
        self.last_signature = signature
        self.frames += 1
        return residual


class VisionController:
    """Thread-safe AI result and scene state. AI is the sole source of occupancy."""
    def __init__(self, rois: list[tuple[int,int,int,int]], num_led: int = 6):
        self.lock = threading.RLock()
        self.rois = rois
        self.num_led = num_led
        self.model_ready = False
        self.model_status = 'Chưa nạp mô hình AI'
        self.model_error = ''
        self.last_inference_at = 0.0
        self.inference_ms = 0.0
        self.ai_fps = 0.0
        self.boxes: list[tuple] = []
        self.people_count = 0
        self.detected_zones: list[bool] = [False] * num_led
        self.active: list[bool] = [False] * num_led
        self.seen_at: list[float] = [0.0] * num_led
        self.hits: list[int] = [0] * num_led
        self.last_detection_id = 0
        self.last_evaluated_id = -1
        self.signature = pwm_signature([0] * num_led)
        self.epoch = 0
        self.stable_at = 0.0
        self.background = AdaptiveBackground()
        self.residual = 0.0
        self.last_bg_update = 0.0
        self._last_ai_t = 0.0
        self.pending_frame: np.ndarray | None = None
        self.pending_epoch = 0
        self.pending_time = 0.0
        self.new_frame = threading.Event()

    def mark_model_ready(self) -> None:
        with self.lock:
            self.model_ready = True
            self.model_error = ''
            self.model_status = 'YOLOv8n: đang nhận diện người'

    def mark_model_error(self, error: str) -> None:
        with self.lock:
            self.model_ready = False
            self.model_error = str(error)
            self.model_status = 'AI không sẵn sàng'
            self.boxes = []
            self.detected_zones[:] = [False] * self.num_led

    def notify_pwm(self, values: list[int]) -> None:
        with self.lock:
            sign = pwm_signature(values)
            # Even changes within same PWM bin need a fresh settle interval.
            self.signature = sign
            self.epoch += 1
            self.stable_at = time.monotonic() + SETTLE_SECONDS
            self.hits[:] = [0] * self.num_led
            # A person box from an old brightness scene must not be shown as new.
            self.boxes = []
            self.people_count = 0
            self.detected_zones[:] = [False] * self.num_led

    def set_rois(self, rois: list[tuple[int, int, int, int]]) -> None:
        with self.lock:
            self.rois = list(rois)
            self.active[:] = [False] * self.num_led
            self.detected_zones[:] = [False] * self.num_led
            self.hits[:] = [0] * self.num_led
            self.seen_at[:] = [0.0] * self.num_led
            self.boxes = []
            self.people_count = 0
            self.last_inference_at = 0.0
            self.last_detection_id += 1
            self.last_evaluated_id = self.last_detection_id
            self.pending_frame = None
            self.epoch += 1
            self.stable_at = time.monotonic() + SETTLE_SECONDS

    def clear_background(self) -> None:
        with self.lock:
            self.background.reset()
            self.residual = 0.0
            self.last_bg_update = 0.0

    def reset_scene(self) -> None:
        with self.lock:
            self.background.reset()
            self.residual = 0.0
            self.last_bg_update = 0.0
            self.active[:] = [False] * self.num_led
            self.hits[:] = [0] * self.num_led
            self.seen_at[:] = [0.0] * self.num_led
            self.last_inference_at = 0.0
            self.boxes = []
            self.last_detection_id += 1
            self.last_evaluated_id = self.last_detection_id
            self.stable_at = time.monotonic() + SETTLE_SECONDS
            self.epoch += 1

    def submit_frame(self, frame: np.ndarray) -> None:
        with self.lock:
            self.pending_frame = frame  # raw 640 x 480; only latest is retained
            self.pending_time = time.monotonic()
            self.pending_epoch = self.epoch
        self.new_frame.set()

    def pop_frame(self) -> tuple[np.ndarray, float, int] | None:
        with self.lock:
            if self.pending_frame is None:
                self.new_frame.clear()
                return None
            data = self.pending_frame, self.pending_time, self.pending_epoch
            self.pending_frame = None
            self.new_frame.clear()
            return data

    def record_detections(self, boxes: list[tuple], started: float, epoch: int, elapsed: float) -> None:
        with self.lock:
            if epoch != self.epoch or started < self.stable_at or not self.model_ready:
                return  # Old frame cannot overwrite state after a brightness change.
            if self.last_inference_at > 0:
                delta = time.monotonic() - self.last_inference_at
                self.ai_fps = 1.0 / delta if delta > 0 else 0.0
            self.last_inference_at = time.monotonic()
            self.inference_ms = elapsed * 1000
            self.people_count = len(boxes)
            self.boxes = boxes
            raw_zones = [False] * self.num_led
            for box in boxes:
                zone = assign_person_to_zone(box, self.rois)
                if zone is not None:
                    raw_zones[zone] = True
            self.detected_zones = raw_zones
            self.last_detection_id += 1

    def evaluate(self, gray: np.ndarray, now: float | None = None) -> dict:
        now = time.monotonic() if now is None else now
        with self.lock:
            settle = now < self.stable_at
            fresh = self.model_ready and self.last_inference_at > 0 and now - self.last_inference_at < DETECTION_FRESH_SECONDS
            if not settle and fresh and self.last_detection_id != self.last_evaluated_id:
                self.last_evaluated_id = self.last_detection_id
                for i, person in enumerate(self.detected_zones):
                    if person:
                        self.hits[i] += 1
                        self.seen_at[i] = now
                        if self.hits[i] >= 2:
                            self.active[i] = True
                    else:
                        self.hits[i] = 0
            if not settle and fresh:
                for i in range(self.num_led):
                    if self.active[i] and not self.detected_zones[i] and now - self.seen_at[i] >= OFF_HOLD_SECONDS:
                        self.active[i] = False
            # An inference freeze does not turn on false zones; AUTO must stop if AI fails.
            good_auto = (self.model_ready and self.last_inference_at > 0
                         and now - self.last_inference_at <= MAX_AI_GAP_SECONDS)
            # Per-scene adaptive background only when no AI person anywhere and stable.
            safe = bool(fresh and not settle and self.last_inference_at >= self.stable_at
                        and not any(self.detected_zones) and not any(self.active)
                        and now - self.stable_at >= 1.4)
            if safe:
                self.residual = self.background.update(gray, self.signature, safe=True)
                self.last_bg_update = now
            return {
                'active': list(self.active), 'boxes': list(self.boxes) if fresh else [],
                'people': self.people_count if fresh else 0, 'zones': list(self.detected_zones) if fresh else [False]*self.num_led,
                'ready': bool(self.model_ready), 'fresh': bool(fresh), 'can_auto': good_auto,
                'settling': settle, 'model_status': self.model_status,
                'model_error': self.model_error, 'ai_fps': self.ai_fps,
                'ai_ms': self.inference_ms, 'background_scenes': len(self.background.cache),
                'light_residual': round(self.residual, 2),
                'age': round(now - self.last_inference_at, 2) if self.last_inference_at else None,
            }

    def status(self) -> dict:
        with self.lock:
            now = time.monotonic()
            return {
                'ai_ready': self.model_ready,
                'ai_status': self.model_status,
                'ai_error': self.model_error,
                'ai_people': self.people_count if (now - self.last_inference_at < DETECTION_FRESH_SECONDS) else 0,
                'ai_fps': round(self.ai_fps, 2),
                'ai_ms': round(self.inference_ms, 1),
                'ai_age': round(now - self.last_inference_at, 1) if self.last_inference_at else None,
                'ai_settling': now < self.stable_at,
                'adaptive_scenes': len(self.background.cache),
                'light_residual': round(self.residual, 2),
                'ai_model_path': str(MODEL_PATH),
            }


def ai_worker(controller: VisionController, stop: threading.Event) -> None:
    last_report_at = 0.0
    last_report_signature = None
    try:
        detector = PersonDetector(confidence=min(ZONE_CONFIDENCE_THRESHOLDS))
        controller.mark_model_ready()
        logger.info('YOLO model ready: %s', MODEL_PATH)
    except Exception as exc:
        controller.mark_model_error(str(exc))
        logger.exception('YOLO model initialization failed: %s', exc)
        return
    while not stop.is_set():
        if not controller.new_frame.wait(timeout=0.2):
            continue
        item = controller.pop_frame()
        if item is None:
            continue
        frame, capture_time, epoch = item
        with controller.lock:
            if capture_time < controller.stable_at or epoch != controller.epoch:
                continue
        began = time.monotonic()
        try:
            candidates = detector.detect(frame)
            boxes = []
            for box in candidates:
                zone = assign_person_to_zone(box, controller.rois)
                if (zone is not None
                        and float(box[4]) >= ZONE_CONFIDENCE_THRESHOLDS[zone]
                        and person_box_matches_zone(box, zone, controller.rois)):
                    boxes.append(box)
            controller.record_detections(boxes, capture_time, epoch, time.monotonic() - began)
            zones = sorted({zone for box in boxes
                            if (zone := assign_person_to_zone(box, controller.rois)) is not None})
            signature = (len(boxes), tuple(zones), tuple(
                (int(box[0]), int(box[1]), int(box[2]), int(box[3]), round(float(box[4]), 2))
                for box in boxes
            ))
            now = time.monotonic()
            if boxes and (signature != last_report_signature or now - last_report_at >= 2.0):
                logger.info('YOLO people=%d zones=%s boxes=%s infer_ms=%.1f',
                            len(boxes), zones, signature[2], (now - began) * 1000)
                last_report_at = now
                last_report_signature = signature
            elif not boxes and last_report_signature is not None:
                logger.info('YOLO no person detected')
                last_report_at = now
                last_report_signature = None
        except Exception as exc:
            controller.mark_model_error('Lỗi suy luận AI: ' + str(exc))
            logger.exception('YOLO inference failed: %s', exc)
            return
        remaining = MIN_INFER_INTERVAL - (time.monotonic() - began)
        if remaining > 0:
            stop.wait(remaining)
