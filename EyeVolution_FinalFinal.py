"""
EYEVolution – Eye-Blink Based Assistive Communication System
Windows desktop version | OpenCV + MediaPipe + NumPy + Matplotlib

Controls:
    N / Short blink       Next option
    S / Long blink        Select option
    B / Double-short      Back
    Q                     Quit

Emergency alerts are local on-screen and voice notifications only.
Voice announcements use Windows PowerShell System.Speech.
No SMS/Twilio integration is included.
"""

import base64
import difflib
import math
import queue
import subprocess
import threading
import time
from collections import deque

import cv2
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np


# ============================================================================
# CONFIGURATION
# ============================================================================

WINDOW_NAME = "EYEVolution | Assistive Communication"
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
MAX_EAR_POINTS = 250

SHORT_MAX = 0.35
LONG_MIN = 0.50
DOUBLE_WINDOW = 0.60
LETTER_GAP = 1.2
WORD_GAP = 2.2
FEEDBACK_SECONDS = 2.2
EMERGENCY_COOLDOWN_SECONDS = 3.0

# OpenCV uses BGR colour ordering.
NAVY = (35, 22, 15)
PANEL = (48, 38, 29)
PANEL_LIGHT = (65, 54, 43)
TEAL = (190, 190, 20)
TEAL_BRIGHT = (220, 220, 35)
WHITE = (245, 247, 248)
MUTED = (175, 185, 190)
GREEN = (90, 210, 145)
RED = (70, 75, 235)
GOLD = (40, 190, 245)

MAIN_MENUS = [
    "Basic Needs",
    "Medical Help",
    "Social / Communication",
    "Custom (Morse)",
]

SUB_MENUS = {
    "Basic Needs": [
        "Water", "Food", "Washroom", "Rest", "Adjust Bed", "I'm Cold/Hot"
    ],
    "Medical Help": [
        "I am in pain", "Give medicine", "Call doctor",
        "Call nurse", "Check me", "Emergency!"
    ],
    "Social / Communication": [
        "Yes", "No", "Thank you", "I'm okay", "Not okay", "Call family"
    ],
}

MORSE = {
    "A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".",
    "F": "..-.", "G": "--.", "H": "....", "I": "..", "J": ".---",
    "K": "-.-", "L": ".-..", "M": "--", "N": "-.", "O": "---",
    "P": ".--.", "Q": "--.-", "R": ".-.", "S": "...", "T": "-",
    "U": "..-", "V": "...-", "W": ".--", "X": "-..-", "Y": "-.--",
    "Z": "--..", "0": "-----", "1": ".----", "2": "..---",
    "3": "...--", "4": "....-", "5": ".....", "6": "-....",
    "7": "--...", "8": "---..", "9": "----.",
}
MORSE_REV = {value: key for key, value in MORSE.items()}
COMMON_WORDS = [
    "HELLO", "HELP", "WATER", "FOOD", "REST", "WASHROOM", "PAIN",
    "COLD", "HOT", "THANKS", "YES", "NO", "PLEASE", "SORRY", "EMERGENCY",
]

mp_face = mp.solutions.face_mesh
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]


# ============================================================================
# WINDOWS POWERSHELL TEXT-TO-SPEECH
# ============================================================================

_speech_queue = queue.Queue()
_speech_thread = None
_speech_shutdown = False


def _speech_worker():
    """Speak queued messages sequentially without blocking the camera loop."""
    while True:
        message = _speech_queue.get()
        try:
            if message is None:
                return

            encoded = base64.b64encode(message.encode("utf-8")).decode("ascii")
            script = (
                "$text = [System.Text.Encoding]::UTF8.GetString("
                "[System.Convert]::FromBase64String('" + encoded + "'));"
                "Add-Type -AssemblyName System.Speech;"
                "$speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
                "$speaker.Rate = 0; $speaker.Volume = 100;"
                "try { $speaker.Speak($text) } finally { $speaker.Dispose() }"
            )
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            result = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive",
                 "-ExecutionPolicy", "Bypass", "-Command", script],
                capture_output=True, text=True, check=False,
                creationflags=flags,
            )
            if result.returncode:
                print("Windows TTS error:", result.stderr.strip())
        except FileNotFoundError:
            print("PowerShell was not found; voice announcements are unavailable.")
        except Exception as exc:
            print("TTS error:", exc)
        finally:
            _speech_queue.task_done()


def start_speech():
    global _speech_thread, _speech_shutdown
    if _speech_thread is None:
        _speech_shutdown = False
        _speech_thread = threading.Thread(
            target=_speech_worker, name="EYEVolution-TTS", daemon=True
        )
        _speech_thread.start()


def speak(message):
    if isinstance(message, str) and message.strip():
        if _speech_shutdown:
            print("[VOICE]", message)
            return
        start_speech()
        _speech_queue.put(message.strip())


def stop_speech():
    global _speech_thread, _speech_shutdown
    if _speech_thread is not None:
        _speech_queue.join()
        _speech_queue.put(None)
        _speech_thread.join(timeout=10)
        _speech_thread = None
    _speech_shutdown = True


# ============================================================================
# EAR CALCULATION AND BLINK DETECTION
# ============================================================================

def _distance(p1, p2, width, height):
    return math.hypot(
        (p1.x - p2.x) * width,
        (p1.y - p2.y) * height,
    )


def eye_aspect_ratio(landmarks, width, height, indices):
    p1, p2, p3, p4, p5, p6 = [landmarks[i] for i in indices]
    horizontal = _distance(p1, p4, width, height)
    if horizontal <= 1e-8:
        return 0.0
    vertical_1 = _distance(p2, p6, width, height)
    vertical_2 = _distance(p3, p5, width, height)
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def calculate_ear(face_landmarks, width, height):
    left = eye_aspect_ratio(face_landmarks, width, height, LEFT_EYE)
    right = eye_aspect_ratio(face_landmarks, width, height, RIGHT_EYE)
    return (left + right) / 2.0


class BlinkDetector:
    """Classifies short, long and double-short blinks without double-counting.

    A completed short blink is held for DOUBLE_WINDOW seconds. If another
    short blink arrives in that window, the pair becomes one double-short
    event. Otherwise the first blink is released as a normal short event.
    """

    def __init__(self, threshold):
        self.threshold = threshold
        self.closed = False
        self.closed_start = None
        self.pending_short_time = None
        self.ready_events = deque()

    def update(self, ear, now):
        # Release a pending single short after the double-blink window expires.
        if (self.pending_short_time is not None
                and now - self.pending_short_time > DOUBLE_WINDOW):
            self.ready_events.append("short")
            self.pending_short_time = None

        # ear=None is a polling call used when no face is visible. It allows
        # pending events to resolve without inventing an EAR sample.
        if ear is not None:
            if not self.closed and ear < self.threshold:
                self.closed = True
                self.closed_start = now
            elif self.closed and ear >= self.threshold:
                self.closed = False
                start = self.closed_start if self.closed_start is not None else now
                duration = now - start
                self.closed_start = None

                if duration <= SHORT_MAX:
                    if (self.pending_short_time is not None
                            and now - self.pending_short_time <= DOUBLE_WINDOW):
                        self.ready_events.append("double_short")
                        self.pending_short_time = None
                    else:
                        if self.pending_short_time is not None:
                            self.ready_events.append("short")
                        self.pending_short_time = now
                elif duration >= LONG_MIN:
                    if self.pending_short_time is not None:
                        self.ready_events.append("short")
                        self.pending_short_time = None
                    self.ready_events.append("long")

        return self.ready_events.popleft() if self.ready_events else None


def calibrate_threshold(camera, seconds=3.0):
    """Calibrate from open-eye samples while keeping the live face visible."""
    print("Calibration: look at the camera and keep your eyes OPEN.")
    samples = []
    start = time.time()

    with mp_face.FaceMesh(
        static_image_mode=False, max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.5, min_tracking_confidence=0.5,
    ) as mesh:
        while time.time() - start < seconds:
            ok, camera_frame = camera.read()
            if not ok:
                continue
            camera_frame = cv2.flip(camera_frame, 1)
            rgb = cv2.cvtColor(camera_frame, cv2.COLOR_BGR2RGB)
            result = mesh.process(rgb)
            face_found = bool(result.multi_face_landmarks)
            if face_found:
                h, w = camera_frame.shape[:2]
                landmarks = result.multi_face_landmarks[0].landmark
                samples.append(calculate_ear(landmarks, w, h))

            canvas = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), NAVY, dtype=np.uint8)
            draw_header(canvas, "CAMERA CALIBRATION")
            draw_camera_panel(canvas, camera_frame, face_found)
            draw_panel(canvas, 875, 88, 1255, 620)
            draw_text(canvas, "CALIBRATION", (900, 130), 0.72, TEAL_BRIGHT, 2)
            draw_text(canvas, "Look at the camera", (900, 190), 0.58, WHITE, 1)
            draw_text(canvas, "Keep both eyes OPEN", (900, 230), 0.58, WHITE, 1)
            draw_text(canvas, f"Face: {'DETECTED' if face_found else 'NOT DETECTED'}",
                      (900, 300), 0.55, GREEN if face_found else RED, 1)
            draw_text(canvas, f"Samples: {len(samples)}", (900, 345), 0.55, WHITE, 1)
            draw_text(canvas, "Press Q to cancel", (900, 410), 0.5, MUTED, 1)
            draw_footer(canvas, "Calibration: keep your face centred and look naturally at the camera.")
            cv2.imshow(WINDOW_NAME, canvas)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                raise KeyboardInterrupt("Calibration cancelled by user.")

    if len(samples) < 10:
        raise RuntimeError(
            "Calibration failed: not enough face/eye samples were collected. "
            "Improve lighting and camera position, then run again."
        )
    open_eye_ear = float(np.median(samples))
    threshold = open_eye_ear * 0.75
    print(f"Calibration complete | Open EAR: {open_eye_ear:.3f} | Threshold: {threshold:.3f}")
    return threshold


# ============================================================================
# CAMERA INTERFACE — LIVE VIDEO IS THE MAIN VISUAL ELEMENT
# ============================================================================

def draw_text(image, text, position, scale=0.6, colour=WHITE, thickness=1):
    cv2.putText(image, str(text), position, cv2.FONT_HERSHEY_SIMPLEX,
                scale, colour, thickness, cv2.LINE_AA)


def draw_header(frame, subtitle="LIVE ASSISTIVE COMMUNICATION"):
    cv2.rectangle(frame, (0, 0), (FRAME_WIDTH, 70), NAVY, -1)
    cv2.rectangle(frame, (0, 67), (FRAME_WIDTH, 71), TEAL, -1)
    draw_text(frame, "EYEVolution", (25, 47), 1.05, WHITE, 2)
    draw_text(frame, subtitle, (350, 43), 0.62, TEAL_BRIGHT, 1)
    draw_text(frame, "ASSISTIVE AAC", (1080, 43), 0.55, MUTED, 1)


def draw_panel(frame, x1, y1, x2, y2, fill=PANEL):
    cv2.rectangle(frame, (x1, y1), (x2, y2), fill, -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), TEAL, 2)


def draw_camera_panel(canvas, camera_frame, face_found):
    """Place a large, aspect-preserving live webcam image in the left panel."""
    x1, y1, x2, y2 = 24, 92, 850, 620
    draw_panel(canvas, x1, y1, x2, y2)
    draw_text(canvas, "LIVE CAMERA", (x1 + 18, y1 + 30), 0.52, TEAL_BRIGHT, 2)
    area_x, area_y = x1 + 14, y1 + 45
    area_w, area_h = (x2 - x1) - 28, (y2 - y1) - 60
    h, w = camera_frame.shape[:2]
    scale = min(area_w / w, area_h / h)
    resized = cv2.resize(camera_frame, (int(w * scale), int(h * scale)))
    rh, rw = resized.shape[:2]
    px = area_x + (area_w - rw) // 2
    py = area_y + (area_h - rh) // 2
    canvas[py:py + rh, px:px + rw] = resized
    cv2.rectangle(canvas, (px, py), (px + rw, py + rh), GREEN if face_found else RED, 2)
    badge = "FACE DETECTED" if face_found else "FACE NOT DETECTED"
    draw_text(canvas, badge, (px + 12, py + 28), 0.55, GREEN if face_found else RED, 2)


def draw_menu(frame, title, items, selected_index):
    draw_panel(frame, 875, 92, 1255, 380)
    draw_text(frame, title.upper(), (900, 130), 0.62, TEAL_BRIGHT, 2)
    for index, item in enumerate(items):
        y = 166 + index * 34
        selected = index == selected_index
        if selected:
            cv2.rectangle(frame, (892, y - 27), (1238, y + 8), TEAL, -1)
        draw_text(frame, ("> " if selected else "  ") + item,
                  (905, y), 0.52, NAVY if selected else WHITE,
                  2 if selected else 1)


def draw_navigation_guide(frame):
    draw_panel(frame, 875, 390, 1255, 500)
    draw_text(frame, "HOW TO NAVIGATE", (900, 423), 0.55, TEAL_BRIGHT, 2)
    guide = [("N / Short blink", "Next"), ("S / Long blink", "Select"),
             ("B / Double-short", "Back"), ("Q", "Quit")]
    y = 450
    for control, action in guide:
        draw_text(frame, control, (900, y), 0.43, WHITE, 1)
        draw_text(frame, action, (1120, y), 0.43, MUTED, 1)
        y += 18


def draw_status_panel(frame, face_found, ear, threshold, blink_status, mode):
    draw_panel(frame, 875, 510, 1255, 620)
    draw_text(frame, "LIVE STATUS", (900, 540), 0.55, TEAL_BRIGHT, 2)
    draw_text(frame, f"Mode: {mode}", (900, 566), 0.43, WHITE, 1)
    draw_text(frame, f"Face: {'DETECTED' if face_found else 'NOT DETECTED'}",
              (900, 588), 0.43, GREEN if face_found else RED, 1)
    ear_label = f"{ear:.3f}" if ear is not None else "--"
    draw_text(frame, f"EAR: {ear_label}  TH: {threshold:.3f}  Blink: {blink_status}",
              (900, 610), 0.36, GOLD, 1)


def draw_footer(frame, message="Ready. Use a blink or keyboard control."):
    cv2.rectangle(frame, (0, 640), (FRAME_WIDTH, FRAME_HEIGHT), NAVY, -1)
    cv2.rectangle(frame, (0, 640), (FRAME_WIDTH, 644), TEAL, -1)
    draw_text(frame, message[:115], (24, 676), 0.55, WHITE, 1)
    draw_text(frame, "N: Next     S: Select     B: Back     Q: Quit",
              (24, 710), 0.48, TEAL_BRIGHT, 1)


def draw_morse_panel(frame, code, word):
    draw_panel(frame, 875, 92, 1255, 380)
    draw_text(frame, "CUSTOM MORSE", (900, 130), 0.62, TEAL_BRIGHT, 2)
    draw_text(frame, "Short blink = dot (.)", (900, 185), 0.48, WHITE, 1)
    draw_text(frame, "Long blink = dash (-)", (900, 225), 0.48, WHITE, 1)
    draw_text(frame, f"Code: {code or '—'}", (900, 270), 0.58, GOLD, 2)
    draw_text(frame, f"Word: {word or '—'}", (900, 300), 0.48, WHITE, 1)


def draw_feedback(frame, message, emergency=False):
    colour = RED if emergency else TEAL
    cv2.rectangle(frame, (24, 590), (850, 620), colour, -1)
    draw_text(frame, message[:90], (38, 612), 0.48, WHITE, 1)


# ============================================================================
# ANALYTICS GRAPHS
# ============================================================================

def create_graphs(threshold):
    plt.ion()
    fig, axes = plt.subplots(3, 1, figsize=(10, 8))
    fig.canvas.manager.set_window_title("EYEVolution | Live Analytics")

    ax_ear, ax_counts, ax_intervals = axes
    ear_line, = ax_ear.plot([], [], linewidth=1.6, label="EAR")
    threshold_line = ax_ear.axhline(
        threshold, linestyle="--", linewidth=1.2, label="Threshold"
    )
    ax_ear.set_title("Real-Time EAR Signal")
    ax_ear.set_ylabel("EAR")
    ax_ear.set_ylim(0, 0.65)
    ax_ear.set_xlim(0, MAX_EAR_POINTS)
    ax_ear.grid(True, alpha=0.25)
    ax_ear.legend(loc="upper right")
    ear_wait = ax_ear.text(
        0.5, 0.5, "Waiting for face detection...",
        transform=ax_ear.transAxes, ha="center", va="center"
    )

    bars = ax_counts.bar(["Short", "Long", "Double-short"], [0, 0, 0])
    ax_counts.set_title("Blink Type Count")
    ax_counts.set_ylabel("Detected events")
    ax_counts.set_ylim(0, 5)
    ax_counts.grid(axis="y", alpha=0.25)
    count_wait = ax_counts.text(
        0.5, 0.5, "Waiting for blink events...",
        transform=ax_counts.transAxes, ha="center", va="center"
    )

    interval_line, = ax_intervals.plot([], [], marker="o", linewidth=1.4)
    ax_intervals.set_title("Blink Interval Analysis")
    ax_intervals.set_xlabel("Event interval number")
    ax_intervals.set_ylabel("Seconds")
    ax_intervals.set_xlim(0, 10)
    ax_intervals.set_ylim(0, 2)
    ax_intervals.grid(True, alpha=0.25)
    interval_wait = ax_intervals.text(
        0.5, 0.5, "Waiting for at least two blink events...",
        transform=ax_intervals.transAxes, ha="center", va="center"
    )

    fig.tight_layout()
    plt.show(block=False)
    return (fig, ax_ear, ax_counts, ax_intervals, ear_line,
            threshold_line, bars, interval_line, ear_wait,
            count_wait, interval_wait)


def update_graphs(graphs, ear_history, counts, intervals, threshold):
    (fig, ax_ear, ax_counts, ax_intervals, ear_line, threshold_line,
     bars, interval_line, ear_wait, count_wait, interval_wait) = graphs

    values = list(ear_history)
    ear_line.set_data(range(len(values)), values)
    threshold_line.set_ydata([threshold, threshold])
    ear_wait.set_visible(not bool(values))
    if values:
        ax_ear.set_xlim(0, max(50, len(values)))
        low = min(min(values), threshold) - 0.05
        high = max(max(values), threshold) + 0.05
        ax_ear.set_ylim(max(0, low), max(0.25, high))

    names = ["short", "long", "double_short"]
    heights = [counts[name] for name in names]
    for bar, height in zip(bars, heights):
        bar.set_height(height)
    ax_counts.set_ylim(0, max(5, max(heights, default=0) + 2))
    count_wait.set_visible(sum(heights) == 0)

    interval_values = list(intervals)
    interval_line.set_data(range(1, len(interval_values) + 1), interval_values)
    interval_wait.set_visible(not bool(interval_values))
    if interval_values:
        ax_intervals.set_xlim(0, max(10, len(interval_values) + 1))
        ax_intervals.set_ylim(0, max(1.0, max(interval_values) * 1.2))
    fig.canvas.draw_idle()
    fig.canvas.flush_events()
    plt.pause(0.001)


# ============================================================================
# SESSION SUMMARY
# ============================================================================

def show_session_summary(counts, total_events, intervals, started_at):
    duration = max(0.0, time.time() - started_at)
    average = float(np.mean(intervals)) if intervals else None

    print("\n" + "=" * 48)
    print("EYEVolution — SESSION SUMMARY")
    print("=" * 48)
    print("Short blinks:             ", counts["short"])
    print("Long blinks:              ", counts["long"])
    print("Double-short blinks:      ", counts["double_short"])
    print("Total detected events:    ", total_events)
    print("Average blink interval:   ",
          f"{average:.2f} seconds" if average is not None
          else "Not enough events")
    print(f"Session duration:          {duration:.1f} seconds")
    print("Detection accuracy: not calculated (no independent labelled data).")
    print("=" * 48)


# ============================================================================
# MAIN APPLICATION
# ============================================================================

def main():
    camera = cv2.VideoCapture(0)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            "Cannot access the webcam. Connect a camera and close other "
            "applications that may be using it."
        )

    graphs = None
    started_at = time.time()
    start_speech()

    try:
        threshold = calibrate_threshold(camera, seconds=3.0)
        detector = BlinkDetector(threshold)

        state = "main"
        main_index = 0
        sub_index = 0
        current_menu = None

        morse_code = ""
        morse_word = ""
        last_morse_input = time.time()
        last_morse_letter = time.time()

        ear_history = deque(maxlen=MAX_EAR_POINTS)
        blink_counts = {"short": 0, "long": 0, "double_short": 0}
        blink_times = []
        intervals = deque(maxlen=MAX_EAR_POINTS)
        total_events = 0

        feedback_message = "Calibration complete. Welcome to EYEVolution."
        feedback_time = time.time()
        blink_status = "READY"
        last_emergency_alert_time = float("-inf")

        graphs = create_graphs(threshold)
        speak("EYEVolution is ready. Use a short blink to move and a long blink to select.")

        with mp_face.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as mesh:
            while True:
                ok, frame = camera.read()
                if not ok:
                    print("Warning: unable to read a camera frame.")
                    time.sleep(0.05)
                    continue

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = mesh.process(rgb)
                face_found = bool(result.multi_face_landmarks)
                ear = None
                event = None
                now = time.time()

                # Never send a fabricated EAR value to the detector or graph.
                if face_found:
                    landmarks = result.multi_face_landmarks[0].landmark
                    camera_h, camera_w = frame.shape[:2]
                    ear = calculate_ear(landmarks, camera_w, camera_h)
                    ear_history.append(ear)
                else:
                    blink_status = "FACE NOT DETECTED"
                # Poll every frame so a pending single blink can resolve even
                # during brief face-tracking loss; None is not an EAR sample.
                event = detector.update(ear, now)

                # Keyboard controls provide a convenient testing alternative.
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("n"):
                    event = "short"
                elif key == ord("s"):
                    event = "long"
                elif key == ord("b"):
                    event = "double_short"

                if event:
                    blink_status = event.replace("_", " ").upper()
                    total_events += 1
                    blink_counts[event] += 1
                    blink_times.append(now)
                    if len(blink_times) >= 2:
                        intervals.append(blink_times[-1] - blink_times[-2])
                    print("Blink event:", event)

                # --------------------------- MAIN MENU -----------------------
                if state == "main":
                    if event == "short":
                        main_index = (main_index + 1) % len(MAIN_MENUS)
                        speak(MAIN_MENUS[main_index])
                    elif event == "long":
                        choice = MAIN_MENUS[main_index]
                        if choice == "Custom (Morse)":
                            state = "morse"
                            morse_code = ""
                            morse_word = ""
                            last_morse_input = now
                            last_morse_letter = now
                            speak("Custom Morse mode selected.")
                        else:
                            state = "sub"
                            current_menu = choice
                            sub_index = 0
                            speak(choice + " selected.")


                # --------------------------- SUB MENU ------------------------
                elif state == "sub":
                    items = SUB_MENUS[current_menu]
                    if event == "short":
                        sub_index = (sub_index + 1) % len(items)
                        speak(items[sub_index])
                    elif event == "double_short":
                        state = "main"
                        speak("Back to main menu.")
                    elif event == "long":
                        phrase = items[sub_index]
                        feedback_message = phrase
                        feedback_time = now
                        print("Selected:", phrase)
                        if phrase == "Emergency!":
                            if now - last_emergency_alert_time >= EMERGENCY_COOLDOWN_SECONDS:
                                feedback_message = "EMERGENCY ALERT — PLEASE HELP"
                                feedback_time = now
                                last_emergency_alert_time = now
                                print("LOCAL EMERGENCY ALERT TRIGGERED!")
                                speak("Emergency alert. Please help immediately.")
                            else:
                                feedback_message = "Emergency alert was just triggered. Please wait briefly."
                                feedback_time = now
                                print("Emergency alert suppressed by short cooldown.")
                        else:
                            speak(phrase)


                # --------------------------- MORSE MODE -----------------------
                elif state == "morse":
                    if event == "short":
                        morse_code += "."
                        last_morse_input = now
                        last_morse_letter = now
                    elif event == "long":
                        morse_code += "-"
                        last_morse_input = now
                        last_morse_letter = now
                    elif event == "double_short":
                        if morse_code:
                            morse_word += MORSE_REV.get(morse_code, "")
                            morse_code = ""
                        if morse_word:
                            corrected = difflib.get_close_matches(
                                morse_word, COMMON_WORDS, n=1, cutoff=0.60
                            )
                            final_word = corrected[0] if corrected else morse_word
                            feedback_message = "Morse word: " + final_word
                            feedback_time = now
                            print("Morse word:", final_word)
                            speak(final_word)
                        morse_word = ""
                        state = "main"
                        speak("Back to main menu.")

                    if (state == "morse" and morse_code
                            and now - last_morse_letter >= LETTER_GAP):
                        letter = MORSE_REV.get(morse_code, "")
                        if letter:
                            morse_word += letter
                            print("Morse letter:", letter)
                        morse_code = ""
                        last_morse_letter = now

                    if (state == "morse" and morse_word
                            and now - last_morse_input >= WORD_GAP):
                        corrected = difflib.get_close_matches(
                            morse_word, COMMON_WORDS, n=1, cutoff=0.60
                        )
                        final_word = corrected[0] if corrected else morse_word
                        feedback_message = "Morse word: " + final_word
                        feedback_time = now
                        print("Morse word:", final_word)
                        speak(final_word)
                        morse_word = ""


                # --------------------------- SHARED DISPLAY -------------------
                mode_label = (
                    "MAIN MENU" if state == "main"
                    else current_menu if state == "sub"
                    else "CUSTOM MORSE"
                )
                # Build a separate interface canvas so the webcam image remains
                # clearly visible instead of being covered by menu graphics.
                canvas = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), NAVY, dtype=np.uint8)
                draw_header(canvas, "EYE-BLINK BASED COMMUNICATION")
                draw_camera_panel(canvas, frame, face_found)
                if state == "main":
                    draw_menu(canvas, "Main Menu", MAIN_MENUS, main_index)
                elif state == "sub":
                    draw_menu(canvas, current_menu, SUB_MENUS[current_menu], sub_index)
                else:
                    draw_morse_panel(canvas, morse_code, morse_word)
                draw_navigation_guide(canvas)
                draw_status_panel(canvas, face_found, ear, threshold,
                                  blink_status, mode_label)

                if feedback_message and now - feedback_time < FEEDBACK_SECONDS:
                    draw_feedback(canvas, feedback_message,
                                  emergency=("EMERGENCY" in feedback_message.upper()))

                footer_message = (
                    "Face detected. Select with a long blink or S."
                    if face_found else "Face not detected — adjust position and lighting."
                )
                draw_footer(canvas, footer_message)
                cv2.imshow(WINDOW_NAME, canvas)

                update_graphs(graphs, ear_history, blink_counts, intervals, threshold)

        show_session_summary(
            blink_counts, total_events, intervals, started_at
        )

    except KeyboardInterrupt as exc:
        print(str(exc))
    finally:
        camera.release()
        cv2.destroyAllWindows()
        if graphs is not None:
            plt.close(graphs[0])
        stop_speech()
        print("Camera released. EYEVolution exited cleanly.")


if __name__ == "__main__":
    main()
