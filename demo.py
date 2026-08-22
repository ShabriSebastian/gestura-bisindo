"""Real-time BISINDO recognition demo.

Usage:
    python demo.py
    python demo.py --static-model mlp --dynamic-model lstm
    python demo.py --motion-threshold 0.05 --no-landmarks

All camera and cv2.imshow work happens on the main thread (macOS requirement).
"""

import argparse
import sys
import time
from dataclasses import dataclass

import cv2

import config
from hands import HandDetector
from src.inference import GesturaEngine
from src.inference.engine import MISSING_MODELS_MSG, MODELS_DIR
from src.models import MODE_MODELS, model_filename
from src.tts_nlp import NullTTSBackend, TextProcessor

WINDOW_NAME = "Gestura Demo"
FLASH_FRAMES = 8

GREY = (160, 160, 160)
GREEN = (80, 220, 80)
BLUE = (255, 160, 60)
WHITE = (255, 255, 255)
RED = (60, 60, 230)
YELLOW = (60, 200, 255)
DARK = (30, 30, 30)
NLP_FLASH_FRAMES = 60

MODE_COLORS = {"idle": GREY, "static": GREEN, "dynamic": BLUE}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time BISINDO recognition demo")
    parser.add_argument("--static-model", choices=MODE_MODELS["static"], default="rf")
    parser.add_argument("--dynamic-model", choices=MODE_MODELS["dynamic"], default="tcn")
    parser.add_argument("--motion-threshold", type=float, default=0.03)
    parser.add_argument("--confirm-frames", type=int, default=8)
    parser.add_argument(
        "--no-landmarks", action="store_true", help="Hide MediaPipe landmark drawing"
    )
    parser.add_argument(
        "--tts-delay", type=float, default=3.0,
        help="Seconds of silence before auto-speak (default: 3.0)",
    )
    parser.add_argument(
        "--no-tts", action="store_true",
        help="Disable speech output (text correction still runs)",
    )
    parser.add_argument(
        "--no-nlp", action="store_true", help="Disable spell correction"
    )
    return parser.parse_args()


def check_models(args: argparse.Namespace) -> bool:
    required = [
        MODELS_DIR / model_filename(args.static_model, "static"),
        MODELS_DIR / model_filename(args.dynamic_model, "dynamic"),
        MODELS_DIR / "label_encoder_static.pkl",
        MODELS_DIR / "label_encoder_dynamic.pkl",
    ]
    missing = [p for p in required if not p.exists()]
    if missing:
        print(MISSING_MODELS_MSG, file=sys.stderr)
        for p in missing:
            print(f"  missing: {p}", file=sys.stderr)
        return False
    return True


@dataclass
class TTSState:
    last_letter_time: float = float("-inf")
    nlp_flash_text: str = ""
    nlp_flash_frames: int = 0


def update_tts(engine, output, processor, state, tts_delay, use_nlp, now=None) -> float:
    """Timer logic: arm on confirmed letters, auto-speak after tts_delay.

    Returns the remaining countdown in seconds (for the overlay).
    """
    now = time.monotonic() if now is None else now
    if output.confirmed:
        state.last_letter_time = now

    elapsed = now - state.last_letter_time
    countdown = max(0.0, tts_delay - elapsed)
    tts_ready = (
        countdown == 0.0
        and len(output.text_buffer.replace(" ", "")) >= 2
        and not processor.is_speaking
        and state.last_letter_time != float("-inf")
    )
    if tts_ready:
        original = output.text_buffer.strip()
        corrected = processor.correct(original) if use_nlp else original
        processor.speak(corrected)
        engine.clear_text()
        # Restart the timer; the empty buffer blocks re-firing (< 2 chars)
        # until the next confirmed letter arrives.
        state.last_letter_time = now
        countdown = tts_delay
        if corrected != original:
            state.nlp_flash_text = f"NLP: {original} -> {corrected}"
            state.nlp_flash_frames = NLP_FLASH_FRAMES
    return countdown


def _countdown_color(progress: float) -> tuple:
    """BGR gradient white -> yellow -> orange as progress goes 0 -> 1."""
    if progress < 0.5:
        t = progress / 0.5
        return (int(255 * (1 - t)), 255, 255)  # white -> yellow
    t = (progress - 0.5) / 0.5
    return (0, int(255 - 90 * t), 255)  # yellow -> orange


def draw_tts_overlay(frame, output, state, countdown, tts_delay, is_speaking) -> None:
    """TTS additions: countdown bar above the bottom strip, NLP flash below TEXT."""
    h, w = frame.shape[:2]
    row_y = h - 78  # empty band just above the dark bottom strip (h-60)

    if is_speaking:
        cv2.putText(frame, "SPEAKING...", (20, row_y + 10), FONT, 0.7, GREEN, 2)
    elif (
        state.last_letter_time != float("-inf")
        and len(output.text_buffer.strip()) >= 2
    ):
        cv2.putText(frame, "SPEAK IN", (20, row_y + 10), FONT, 0.55, WHITE, 1)
        bar_w, bar_h = 200, 12
        bx = 130
        progress = 1.0 - countdown / tts_delay
        cv2.rectangle(frame, (bx, row_y), (bx + bar_w, row_y + bar_h), WHITE, 1)
        fill = int(bar_w * progress)
        if fill:
            cv2.rectangle(
                frame, (bx, row_y), (bx + fill, row_y + bar_h),
                _countdown_color(progress), -1,
            )

    if state.nlp_flash_frames > 0:
        cv2.putText(frame, state.nlp_flash_text, (20, h - 6), FONT, 0.5, YELLOW, 1)
        state.nlp_flash_frames -= 1


def draw_overlay(frame, output) -> None:
    h, w = frame.shape[:2]

    # top-left: mode + motion
    cv2.putText(frame, f"MODE: {output.mode.upper()}", (20, 35), FONT, 0.8,
                MODE_COLORS[output.mode], 2)
    cv2.putText(frame, f"MOTION: {output.motion_score:.3f}", (20, 65), FONT, 0.6,
                WHITE, 2)

    # top-center: big predicted label + confidence bar
    if output.predicted_label:
        size, _ = cv2.getTextSize(output.predicted_label, FONT, 4.0, 8)
        x = (w - size[0]) // 2
        cv2.putText(frame, output.predicted_label, (x, 110), FONT, 4.0, WHITE, 8)
        bar_w, bar_h = 200, 14
        bx, by = (w - bar_w) // 2, 125
        cv2.rectangle(frame, (bx, by), (bx + bar_w, by + bar_h), WHITE, 1)
        fill = int(bar_w * min(1.0, output.display_confidence))
        if fill:
            cv2.rectangle(frame, (bx, by), (bx + fill, by + bar_h), GREEN, -1)

    # top-right: dynamic buffer fill
    if output.mode == "dynamic":
        filled = round(output.dynamic_buffer_fill * 10)
        bar = "#" * filled + "-" * (10 - filled)
        text = f"BUFFER [{bar}] {output.dynamic_buffer_fill:.0%}"
        size, _ = cv2.getTextSize(text, FONT, 0.6, 2)
        cv2.putText(frame, text, (w - size[0] - 20, 35), FONT, 0.6, BLUE, 2)

    # bottom-left: text buffer (tail-truncated to fit the width)
    text = f"TEXT: {output.text_buffer}"
    max_chars = max(10, (w - 280) // 14)
    if len(text) > max_chars:
        text = "TEXT: ..." + output.text_buffer[-(max_chars - 9):]
    cv2.rectangle(frame, (0, h - 60), (w, h), DARK, -1)
    cv2.putText(frame, text, (20, h - 22), FONT, 0.8, WHITE, 2)

    # bottom-right: controls
    controls = "Q=quit  BKSP=delete  C=clear"
    size, _ = cv2.getTextSize(controls, FONT, 0.5, 1)
    cv2.putText(frame, controls, (w - size[0] - 20, h - 22), FONT, 0.5, GREY, 1)


def main() -> int:
    args = parse_args()
    if not check_models(args):
        return 1

    engine = GesturaEngine(
        static_model=args.static_model,
        dynamic_model=args.dynamic_model,
        motion_threshold=args.motion_threshold,
        confirm_frames=args.confirm_frames,
    )
    processor = TextProcessor(
        tts_backend=NullTTSBackend() if args.no_tts else None
    )
    tts_state = TTSState()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: could not open camera 0", file=sys.stderr)
        return 1

    detector = HandDetector()
    flash_remaining = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("ERROR: camera read failed", file=sys.stderr)
                return 1
            frame = cv2.flip(frame, 1)

            result = detector.process(frame)
            landmarks = result.sample if result.hand_count > 0 else None
            output = engine.process_frame(landmarks)

            countdown = update_tts(
                engine, output, processor, tts_state,
                args.tts_delay, use_nlp=not args.no_nlp,
            )

            if not args.no_landmarks:
                detector.draw(frame, result)
            draw_overlay(frame, output)
            draw_tts_overlay(
                frame, output, tts_state, countdown,
                args.tts_delay, processor.is_speaking,
            )

            if output.confirmed:
                flash_remaining = FLASH_FRAMES
            if flash_remaining > 0:
                h, w = frame.shape[:2]
                cv2.rectangle(frame, (0, 0), (w - 1, h - 1), GREEN, 12)
                flash_remaining -= 1

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # q or ESC
                processor.stop()
                print(f"[exit] text buffer: {output.text_buffer!r}")
                return 0
            if key in (8, 127):  # backspace (macOS sends 127)
                engine.backspace()
            if key == ord("c"):
                engine.clear_text()
    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())
