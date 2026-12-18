"""Control the mouse with webcam hand gestures."""

from __future__ import annotations

import sys
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pyautogui
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"

# =============================================================================
# CONFIG — tweak these without touching the rest of the file
# =============================================================================

CAMERA_INDEX = 0
FRAME_WIDTH = 960
FRAME_HEIGHT = 540

# Unused border of the camera frame. The inner box maps to the full screen
# so you do not need to stretch to the edges of the image.
CONTROL_MARGIN = 0.22

# Exponential smoothing: 0 = raw (jittery), closer to 1 = slower / smoother.
SMOOTHING = 0.72

# Pinch distances in MediaPipe normalized coordinates (0–1 of the frame).
PINCH_ON = 0.048
PINCH_OFF = 0.068

# Seconds a pinch must last before it becomes click-and-drag instead of a click.
DRAG_HOLD_S = 0.28
CLICK_COOLDOWN_S = 0.40
RIGHT_CLICK_COOLDOWN_S = 0.55

# Scroll: pixels of camera motion (0–1) multiplied by this amount.
SCROLL_SENSITIVITY = 1800
SCROLL_DEADZONE = 0.004

# Fist must be held this many frames before pause toggles.
FIST_HOLD_FRAMES = 10
FIST_COOLDOWN_S = 0.9

FINGER_EXTEND_RATIO = 1.18

# =============================================================================

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0

TIP = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}
PIP = {"index": 6, "middle": 10, "ring": 14, "pinky": 18}
MCP = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}


def _pt(landmarks, idx: int) -> np.ndarray:
    lm = landmarks[idx]
    return np.array([lm.x, lm.y], dtype=np.float64)


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def finger_extended(landmarks, name: str) -> bool:
    wrist = _pt(landmarks, 0)
    tip = _pt(landmarks, TIP[name])
    mcp = _pt(landmarks, MCP[name])
    pip = _pt(landmarks, PIP[name])
    return _dist(tip, wrist) > _dist(mcp, wrist) * FINGER_EXTEND_RATIO and _dist(
        tip, wrist
    ) > _dist(pip, wrist)


def thumb_extended(landmarks) -> bool:
    wrist = _pt(landmarks, 0)
    tip = _pt(landmarks, 4)
    ip = _pt(landmarks, 3)
    mcp = _pt(landmarks, 2)
    return _dist(tip, wrist) > _dist(ip, wrist) and _dist(tip, mcp) > 0.04


def is_fist(landmarks) -> bool:
    folded = all(not finger_extended(landmarks, n) for n in ("index", "middle", "ring", "pinky"))
    return folded and not thumb_extended(landmarks)


def two_fingers_scroll(landmarks) -> bool:
    return (
        finger_extended(landmarks, "index")
        and finger_extended(landmarks, "middle")
        and not finger_extended(landmarks, "ring")
        and not finger_extended(landmarks, "pinky")
    )


def map_to_screen(nx: float, ny: float, screen_w: int, screen_h: int) -> tuple[int, int]:
    usable = 1.0 - 2.0 * CONTROL_MARGIN
    sx = (nx - CONTROL_MARGIN) / usable
    sy = (ny - CONTROL_MARGIN) / usable
    sx = float(np.clip(sx, 0.0, 1.0))
    sy = float(np.clip(sy, 0.0, 1.0))
    return int(sx * (screen_w - 1)), int(sy * (screen_h - 1))


class GestureMouse:
    def __init__(self) -> None:
        self.screen_w, self.screen_h = pyautogui.size()
        self.smooth_x: float | None = None
        self.smooth_y: float | None = None
        self.paused = False
        self.fist_frames = 0
        self.last_fist_toggle = 0.0
        self.index_pinching = False
        self.pinch_started_at = 0.0
        self.dragging = False
        self.last_left_click = 0.0
        self.last_right_click = 0.0
        self.middle_pinching = False
        self.scroll_y: float | None = None
        self.gesture_name = "none"

    def update_cursor(self, nx: float, ny: float) -> tuple[int, int]:
        tx, ty = map_to_screen(nx, ny, self.screen_w, self.screen_h)
        if self.smooth_x is None:
            self.smooth_x, self.smooth_y = float(tx), float(ty)
        else:
            a = SMOOTHING
            self.smooth_x = a * self.smooth_x + (1.0 - a) * tx
            self.smooth_y = a * self.smooth_y + (1.0 - a) * ty
        x, y = int(self.smooth_x), int(self.smooth_y)
        pyautogui.moveTo(x, y, duration=0)
        return x, y

    def end_drag(self) -> None:
        if self.dragging:
            pyautogui.mouseUp(button="left")
            self.dragging = False

    def handle(self, landmarks) -> None:
        now = time.monotonic()
        index_tip = _pt(landmarks, 8)
        thumb_tip = _pt(landmarks, 4)
        middle_tip = _pt(landmarks, 12)

        pinch_index = _dist(thumb_tip, index_tip)
        pinch_middle = _dist(thumb_tip, middle_tip)

        if is_fist(landmarks):
            self.fist_frames += 1
            self.gesture_name = "fist"
            if (
                self.fist_frames >= FIST_HOLD_FRAMES
                and now - self.last_fist_toggle > FIST_COOLDOWN_S
            ):
                self.paused = not self.paused
                self.last_fist_toggle = now
                self.fist_frames = 0
                self.end_drag()
                self.index_pinching = False
                self.middle_pinching = False
                self.scroll_y = None
            return
        self.fist_frames = 0

        if self.paused:
            self.gesture_name = "paused"
            return

        index_on = pinch_index < PINCH_ON if not self.index_pinching else pinch_index < PINCH_OFF
        middle_on = (
            pinch_middle < PINCH_ON if not self.middle_pinching else pinch_middle < PINCH_OFF
        )
        # Prefer index pinch when both are close.
        if index_on and middle_on and pinch_index <= pinch_middle:
            middle_on = False

        if two_fingers_scroll(landmarks) and not index_on and not middle_on:
            self.end_drag()
            self.index_pinching = False
            self.gesture_name = "scroll"
            y = (index_tip[1] + middle_tip[1]) / 2.0
            if self.scroll_y is None:
                self.scroll_y = y
            else:
                dy = y - self.scroll_y
                if abs(dy) > SCROLL_DEADZONE:
                    # Camera y grows downward; moving fingers up should scroll up.
                    pyautogui.scroll(int(-dy * SCROLL_SENSITIVITY))
                self.scroll_y = y
            return
        self.scroll_y = None

        if middle_on:
            self.end_drag()
            self.index_pinching = False
            self.gesture_name = "right click"
            if not self.middle_pinching and now - self.last_right_click > RIGHT_CLICK_COOLDOWN_S:
                pyautogui.click(button="right")
                self.last_right_click = now
            self.middle_pinching = True
            self.update_cursor(index_tip[0], index_tip[1])
            return
        self.middle_pinching = False

        if index_on:
            self.gesture_name = "drag" if self.dragging else "pinch"
            self.update_cursor(index_tip[0], index_tip[1])
            if not self.index_pinching:
                self.index_pinching = True
                self.pinch_started_at = now
            elif not self.dragging and now - self.pinch_started_at >= DRAG_HOLD_S:
                pyautogui.mouseDown(button="left")
                self.dragging = True
                self.gesture_name = "drag"
            return

        if self.index_pinching and not self.dragging:
            if now - self.last_left_click > CLICK_COOLDOWN_S:
                pyautogui.click(button="left")
                self.last_left_click = now
                self.gesture_name = "left click"
        else:
            self.gesture_name = "move"

        self.end_drag()
        self.index_pinching = False
        self.update_cursor(index_tip[0], index_tip[1])


def ensure_model() -> Path:
    if MODEL_PATH.exists():
        return MODEL_PATH
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading MediaPipe hand landmarker model (first run)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


def draw_hand(frame, landmarks) -> None:
    h, w = frame.shape[:2]
    pts = []
    for lm in landmarks:
        x = int(np.clip(lm.x, 0.0, 1.0) * (w - 1))
        y = int(np.clip(lm.y, 0.0, 1.0) * (h - 1))
        pts.append((x, y))
    for conn in vision.HandLandmarksConnections.HAND_CONNECTIONS:
        cv2.line(frame, pts[conn.start], pts[conn.end], (80, 220, 80), 2)
    for x, y in pts:
        cv2.circle(frame, (x, y), 4, (0, 255, 255), -1)


def open_camera() -> cv2.VideoCapture:
    backends = []
    if sys.platform == "win32":
        backends.append(cv2.CAP_DSHOW)
    backends.append(cv2.CAP_ANY)
    for backend in backends:
        cap = cv2.VideoCapture(CAMERA_INDEX, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
            return cap
        cap.release()
    raise RuntimeError(
        f"Could not open camera {CAMERA_INDEX}. Close other apps using the webcam and try again."
    )


def draw_hud(frame, controller: GestureMouse, have_hand: bool) -> None:
    h, w = frame.shape[:2]
    x1 = int(CONTROL_MARGIN * w)
    y1 = int(CONTROL_MARGIN * h)
    x2 = int((1 - CONTROL_MARGIN) * w)
    y2 = int((1 - CONTROL_MARGIN) * h)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 80, 80), 1)

    status = controller.gesture_name
    if controller.paused:
        status = "PAUSED (fist to resume)"
    elif not have_hand:
        status = "no hand"

    cv2.rectangle(frame, (8, 8), (420, 78), (0, 0, 0), -1)
    cv2.putText(
        frame,
        f"gesture: {status}",
        (18, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 180) if not controller.paused else (0, 200, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "Q / Esc quit   fist pause",
        (18, 64),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )


def main() -> int:
    controller = GestureMouse()
    cap = open_camera()
    model_path = ensure_model()
    print("Webcam gesture mouse running. Focus the preview window and press Q to quit.")
    print(f"Screen: {controller.screen_w}x{controller.screen_h}")

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    started = time.monotonic()
    last_ts = -1
    with vision.HandLandmarker.create_from_options(options) as landmarker:
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Lost camera frame.")
                    break

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = int((time.monotonic() - started) * 1000)
                if timestamp_ms <= last_ts:
                    timestamp_ms = last_ts + 1
                last_ts = timestamp_ms
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                have_hand = False
                if result.hand_landmarks:
                    hand = result.hand_landmarks[0]
                    have_hand = True
                    draw_hand(frame, hand)
                    controller.handle(hand)
                else:
                    controller.end_drag()
                    controller.index_pinching = False
                    controller.middle_pinching = False
                    controller.scroll_y = None
                    controller.fist_frames = 0
                    if not controller.paused:
                        controller.gesture_name = "no hand"

                draw_hud(frame, controller, have_hand)
                cv2.imshow("Gesture mouse", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
        except pyautogui.FailSafeException:
            print("PyAutoGUI fail-safe: mouse hit a screen corner. Exiting.")
        finally:
            controller.end_drag()
            cap.release()
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
