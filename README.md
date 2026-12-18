# Webcam gesture mouse

![Webcam Gesture Mouse logo](assets/logo.svg)

Control the mouse with your hand through the webcam. This is a Windows port of a macOS-style gesture prompt: Python, OpenCV, MediaPipe Hands, and pyautogui.

## Gestures

| Gesture | Action |
| --- | --- |
| Move index finger | Move cursor |
| Quick pinch (thumb + index) | Left click |
| Pinch and hold | Click and drag; release to drop |
| Pinch thumb + middle finger | Right click |
| Index + middle up, move up/down | Scroll |
| Closed fist | Pause / resume tracking |

Press **Q** or **Esc** in the preview window to quit.

## Setup (Windows)

You need **Python 3.10–3.13**. MediaPipe often does not install on 3.14 yet.

In PowerShell, from this folder:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

The first run downloads a small MediaPipe hand model into `models/`.

If `py -3.13` is missing, try `py -3.12` or install Python 3.12 from https://www.python.org/downloads/. Do **not** use Python 3.14 for this project.

Allow camera access if Windows asks. Keep the preview window focused so **Q** is received.

## Tweaking

Open the **CONFIG** block at the top of `main.py` for pinch distance, smoothing, click cooldown, and the camera-to-screen mapping region.

If the cursor feels jittery, raise `SMOOTHING`. If clicks fire twice, raise `CLICK_COOLDOWN_S`. If pinches are hard to trigger, raise `PINCH_ON`.

