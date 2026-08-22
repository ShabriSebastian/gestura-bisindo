"""BISINDO landmark collector.

Usage:
    python collector.py --label A --mode static --contributor <id>
    python collector.py --label J --mode dynamic --contributor <id>

All camera and cv2.imshow work happens on the main thread (macOS requirement).
"""

import argparse
import sys
import time

import cv2
import numpy as np

import config
import storage
from hands import FrameResult, HandDetector

WINDOW_NAME = "BISINDO Collector"

GREEN = (80, 220, 80)
RED = (60, 60, 230)
WHITE = (255, 255, 255)
YELLOW = (60, 200, 255)
DARK = (30, 30, 30)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BISINDO sign language data collector")
    parser.add_argument("--label", required=True, help="Letter A-Z")
    parser.add_argument("--mode", choices=["static", "dynamic"], default="static")
    parser.add_argument("--contributor", required=True, help="Contributor ID")
    args = parser.parse_args()

    args.contributor = args.contributor.strip()
    if not args.contributor:
        parser.error("--contributor must be a non-empty ID")

    args.label = args.label.strip().upper()
    if args.label not in config.ALL_LABELS:
        parser.error(f"--label must be a single letter A-Z, got {args.label!r}")

    correct_mode = config.mode_for_label(args.label)
    if args.mode != correct_mode:
        parser.error(
            f"Letter {args.label} is a {correct_mode} gesture "
            f"({config.expected_hand_count(args.label)}-hand). "
            f"Run with --mode {correct_mode}."
        )
    return args


# --- HUD drawing ---------------------------------------------------------------


def draw_text(frame, text, org, scale=0.7, color=WHITE, thickness=2):
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)


def draw_hud(frame, args, target, count, confidence, expected_hands):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 110), DARK, -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    draw_text(frame, args.label, (20, 80), scale=2.8, thickness=6, color=YELLOW)

    unit = "sequences" if args.mode == "dynamic" else "samples"
    x = 130
    draw_text(frame, f"Mode: {args.mode.upper()} ({expected_hands}-hand)", (x, 30), 0.6)
    draw_text(frame, f"Contributor: {args.contributor}", (x, 55), 0.6)
    draw_text(frame, f"Progress: {count} / {target} {unit}", (x, 80), 0.6, GREEN)
    conf_color = GREEN if confidence > config.CONF_THRESHOLD else RED
    draw_text(frame, f"Confidence: {confidence:.2f}", (x, 105), 0.6, conf_color)


def draw_countdown(frame, seconds_left):
    h, w = frame.shape[:2]
    digit = str(int(np.ceil(seconds_left)))
    size, _ = cv2.getTextSize(digit, cv2.FONT_HERSHEY_SIMPLEX, 6, 12)
    org = ((w - size[0]) // 2, (h + size[1]) // 2)
    cv2.putText(frame, digit, org, cv2.FONT_HERSHEY_SIMPLEX, 6, YELLOW, 12)
    draw_text(frame, "Get ready...", (w // 2 - 80, h // 2 + 100), 0.9, WHITE)


def draw_paused(frame):
    h, w = frame.shape[:2]
    text = "PAUSED - waiting for hand"
    size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3)
    org = ((w - size[0]) // 2, h - 40)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, 1.1, RED, 3)


def draw_captured_flash(frame):
    h, w = frame.shape[:2]
    text = "CAPTURED"
    size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.6, 4)
    org = ((w - size[0]) // 2, h - 40)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, 1.6, GREEN, 4)


def draw_buffer_bar(frame, filled, total=config.SEQ_LEN):
    h, w = frame.shape[:2]
    bar_w, bar_h = w - 80, 26
    x0, y0 = 40, h - 60
    cv2.rectangle(frame, (x0, y0), (x0 + bar_w, y0 + bar_h), WHITE, 2)
    fill_w = int(bar_w * filled / total)
    if fill_w:
        cv2.rectangle(frame, (x0, y0), (x0 + fill_w, y0 + bar_h), GREEN, -1)
    draw_text(frame, f"Buffer: {filled}/{total}", (x0, y0 - 10), 0.6)


def show_completion(frame_shape, args, target):
    h, w = frame_shape[:2]
    screen = np.zeros((h, w, 3), dtype=np.uint8)
    screen[:] = (40, 80, 40)
    unit = "sequences" if args.mode == "dynamic" else "samples"
    draw_text(screen, "TARGET REACHED!", (w // 2 - 220, h // 2 - 40), 1.5, GREEN, 4)
    draw_text(screen, f"{args.label}: {target} {unit} collected", (w // 2 - 180, h // 2 + 20), 0.9)
    draw_text(screen, "Press any key to exit", (w // 2 - 140, h // 2 + 70), 0.8, YELLOW)
    cv2.imshow(WINDOW_NAME, screen)
    cv2.waitKey(0)


# --- Main loop -----------------------------------------------------------------


def main() -> int:
    args = parse_args()
    target = config.target_for_mode(args.mode)
    expected_hands = config.expected_hand_count(args.label)

    manifest = storage.load_manifest()
    count = storage.manifest_total(manifest, args.label)
    index = storage.next_index(args.label, args.mode)
    contrib_count = (
        manifest.get(args.label, {})
        .get("contributors", {})
        .get(args.contributor, {})
        .get("count", 0)
    )
    print(
        f"[resume] {args.label}: {count}/{target} total "
        f"({contrib_count} by {args.contributor}), next file index {index:04d}"
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: could not open camera 0", file=sys.stderr)
        return 1

    detector = HandDetector()
    countdown_end = time.monotonic() + config.COUNTDOWN_S
    last_capture_t = 0.0  # static cooldown / dynamic inter-sequence gap
    flash_until = 0.0
    buffer: list[np.ndarray] = []
    buffer_hands = 0

    try:
        if count >= target:
            ok, frame = cap.read()
            shape = frame.shape if ok else (720, 1280, 3)
            show_completion(shape, args, target)
            return 0

        while True:
            ok, frame = cap.read()
            if not ok:
                print("ERROR: camera read failed", file=sys.stderr)
                return 1
            frame = cv2.flip(frame, 1)  # selfie view; handedness assumes mirrored input
            now = time.monotonic()

            result: FrameResult = detector.process(frame)
            detector.draw(frame, result)
            draw_hud(frame, args, target, count, result.confidence, expected_hands)

            in_countdown = now < countdown_end
            valid = (
                result.hand_count == expected_hands
                and result.confidence > config.CONF_THRESHOLD
            )

            if in_countdown:
                draw_countdown(frame, countdown_end - now)
            elif args.mode == "static":
                if valid:
                    if now - last_capture_t >= config.STATIC_COOLDOWN_S:
                        storage.save_sample(
                            args.label, args.mode, index, result.sample,
                            args.contributor, result.hand_count,
                        )
                        storage.record_capture(manifest, args.label, args.mode, args.contributor)
                        count += 1
                        index += 1
                        last_capture_t = now
                        flash_until = now + config.CAPTURE_FLASH_S
                else:
                    draw_paused(frame)
                if now < flash_until:
                    draw_captured_flash(frame)
            else:  # dynamic
                in_gap = now - last_capture_t < config.SEQUENCE_GAP_S and last_capture_t > 0
                if valid and not in_gap:
                    buffer.append(result.sample)
                    buffer_hands = max(buffer_hands, result.hand_count)
                    if len(buffer) == config.SEQ_LEN:
                        sequence = np.stack(buffer)
                        storage.save_sample(
                            args.label, args.mode, index, sequence,
                            args.contributor, buffer_hands,
                        )
                        storage.record_capture(manifest, args.label, args.mode, args.contributor)
                        count += 1
                        index += 1
                        buffer.clear()
                        buffer_hands = 0
                        last_capture_t = now
                elif not valid:
                    # Any low-confidence frame invalidates the whole sequence.
                    buffer.clear()
                    buffer_hands = 0
                    draw_paused(frame)
                draw_buffer_bar(frame, len(buffer))

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # q or ESC
                print(f"[exit] saved {count}/{target} for {args.label}")
                return 0
            if count >= target:
                show_completion(frame.shape, args, target)
                return 0
    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())
