# Gestura — BISINDO Sign Language Recognition

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16.2-FF6F00?logo=tensorflow&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.14-00A67E?logo=google&logoColor=white)
![Android](https://img.shields.io/badge/Android-minSdk%2029-3DDC84?logo=android&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-blue)

---

## Overview

**Gestura** is a real-time recognition system for the BISINDO alphabet (*Bahasa
Isyarat Indonesia*, the sign language used natively by Indonesia's Deaf
community). A webcam or phone camera streams frames to MediaPipe, which returns
3-D hand landmarks; Gestura normalizes those landmarks, decides whether the hand
is *held still* or *moving*, and routes each frame to one of two classifier
branches. Confirmed letters accumulate into a text buffer, pass through
Indonesian spell correction, and are spoken aloud. It runs two ways: as a
desktop Python pipeline (data collection, training, live demo) and as an
offline, on-device Android app built from TensorFlow Lite exports of the same
models. It is built for Deaf and hard-of-hearing signers, for the hearing people
they need to communicate with, and for developers who want to extend the
vocabulary or port the pipeline elsewhere.

The problem it addresses is a communication gap, not a technical curiosity. The
World Health Organization projects that **over 700 million people** will live
with disabling hearing loss by **2050**. In Indonesia alone, the Kementerian
Sosial RI counts **more than 2.5 million Deaf and mute citizens**. Sign language
remains structurally under-supported: only **41 of 195 countries** grant it
official recognition, and professional interpreters are scarce almost
everywhere. Jakarta — a metropolitan area of over ten million people — has
roughly **15 certified interpreters serving an estimated 300 regular Deaf
users**, a ratio that makes on-demand interpretation impossible for everyday
interactions: a clinic visit, a bank queue, a school registration desk. Gestura
does not replace a human interpreter, and it is not meant to. It targets the
short, high-frequency exchanges where no interpreter will ever be available —
spelling a name, a street, a medication — and puts that capability on hardware
people already carry, working offline, at no per-use cost.

---

## Demo

> **Demo video / GIF coming soon.** Run the system locally with the
> instructions below to see it live.

---

## System Architecture

```
                        ┌──────────────┐
                        │    Camera    │  webcam (desktop) / CameraX (Android)
                        └──────┬───────┘
                               │ BGR frames
                        ┌──────▼─────────────────────┐
                        │  MediaPipe Hands           │  up to 2 hands
                        │  world landmarks (2,21,3)  │
                        └──────┬─────────────────────┘
                               │ normalize: wrist → origin,
                               │ scale by wrist→middle-MCP distance
                        ┌──────▼─────────────────────┐
                        │  Feature Extractor         │  raw + distances
                        │  static 162-D              │  + curl + spread
                        └──────┬─────────────────────┘
                               │
                        ┌──────▼─────────────────────┐
                        │  Motion Detector           │  5-frame smoothed
                        │  (threshold 0.03)          │  motion score
                        └──┬──────────────────────┬──┘
                           │                      │
              [low motion] │                      │ [high motion]
                           │                      │
        ┌──────────────────▼───────┐   ┌──────────▼────────────────────┐
        │  STATIC BRANCH           │   │  DYNAMIC BRANCH               │
        │  RF / MLP                │   │  LSTM / GRU / TCN             │
        │  162-D vector            │   │  20 frames × 324-D            │
        │          ↓               │   │          ↓                    │
        │  Rolling Vote            │   │  Confidence Check             │
        │  8 of 10 frames,         │   │  conf ≥ 0.80 over 20          │
        │  mean conf ≥ 0.70,       │   │  consecutive moving frames    │
        │  1.5 s cooldown          │   │                               │
        └──────────────┬───────────┘   └──────────┬────────────────────┘
                       │                          │
                       └──────────┬───────────────┘
                                  │ Confirmed Letter
                        ┌─────────▼──────────┐
                        │    Text Buffer     │  + auto-space after 2 s
                        └─────────┬──────────┘    with no hands visible
                        ┌─────────▼──────────────────┐
                        │  NLP Spell Correction      │  Indonesian 50k corpus,
                        │  (Levenshtein ≤ 2)         │  never changes when unsure
                        └─────────┬──────────────────┘
                        ┌─────────▼──────────────────┐
                        │  TTS                       │  gTTS (desktop, online)
                        │  fires after 3 s silence   │  Android TTS (offline)
                        └────────────────────────────┘
```

### Development phases

| Phase | Name | Description | Key files |
|---|---|---|---|
| **1** | Data Collection | Webcam capture of MediaPipe world landmarks, auto-capture on confidence, atomic `.npy` + CSV persistence, resume support, distribution reporting | `collector.py`, `hands.py`, `storage.py`, `config.py`, `validator.py` |
| **2** | Features & Training | Hand-crafted 162-D static / (20, 324) dynamic feature extraction, dataset loaders, five model wrappers, training CLI with metrics export | `src/features/`, `src/data/`, `src/models/`, `train.py` |
| **3** | Real-time Inference | UI-free stateful engine: motion routing, rolling-vote confirmation, dynamic sequence buffering, text-buffer editing | `src/inference/engine.py`, `src/inference/smoother.py`, `demo.py` |
| **4** | NLP & Speech | Indonesian spell correction over a 50k frequency corpus, pluggable TTS backend with silence-triggered auto-speak | `src/tts_nlp/nlp.py`, `src/tts_nlp/tts.py` |
| **5** | Mobile Export | Keras → TFLite conversion, config/label-encoder export, asset copying, Kotlin runtime with enforced feature parity | `export.py`, `src/export/`, `scripts/`, `android/` |

---

## Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| Hand Detection | MediaPipe Hands (world landmarks) | Real-time 2-hand tracking, pose-normalized coordinates |
| Static Classifier | Random Forest + MLP (Keras) | 23 BISINDO static letters, 162-dim feature vector |
| Dynamic Classifier | LSTM + GRU + TCN (Keras) | 3 dynamic gestures (J, R, Y), 20-frame × 324-dim sequences |
| Feature Engineering | NumPy (hand-crafted) | Raw landmarks + distances + curl + spread angles |
| NLP | pyspellchecker + Levenshtein | Indonesian spell correction, hermitdave 50k word corpus |
| TTS (desktop) | gTTS (Indonesian) | Text-to-speech, fires after 3 s silence |
| TTS (Android) | Android `TextToSpeech` API | Offline, Indonesian locale |
| Mobile Export | TensorFlow Lite | Dynamic-range quantized, mlp 86 KB / tcn 124 KB |
| Android Runtime | CameraX + MediaPipe Tasks + TFLite Java | On-device, offline inference |

---

## BISINDO Gesture Coverage

| Category | Letters | Count |
|---|---|---|
| Static, 1-hand | C, E, I, L, O, U, V, Z | 8 |
| Static, 2-hand | A, B, D, F, G, H, K, M, N, P, Q, S, T, W, X | 15 |
| Dynamic, 1-hand | J, R | 2 |
| Dynamic, 2-hand | Y | 1 |
| **Total** | **A–Z** | **26** |

These four sets are declared once, in `config.py` (`STATIC_1H`, `STATIC_2H`,
`DYNAMIC_1H`, `DYNAMIC_2H`). Collection mode, expected hand count, sample
targets, and CSV schemas are all derived from them — adding a gesture means
editing that table, not hunting through the codebase.

---

## Project Structure

```
gestura/
├── collector.py                    # Phase 1: webcam landmark collection
├── hands.py                        # MediaPipe wrapper + landmark normalization
├── storage.py                      # Atomic .npy / CSV / manifest writes
├── validator.py                    # Dataset distribution report
├── config.py                       # Label categories, targets, paths, schemas
├── train.py                        # Phase 2: model training CLI
├── demo.py                         # Phase 3+4: real-time recognition + TTS demo
├── export.py                       # Phase 5: Keras → TFLite conversion
├── generate_dummy_data.py          # Synthetic dataset for pipeline testing
├── requirements.txt                # Pinned deps (macOS arm64)
├── manifest.json                   # Per-contributor sample counts
├── scripts/
│   ├── copy_assets.py              # models/tflite/ → Android assets
│   └── generate_test_vectors.py    # Python↔Kotlin parity fixtures
├── src/
│   ├── features/                   # Feature engineering (Python ↔ Kotlin parity)
│   ├── data/                       # Dataset loaders
│   ├── models/                     # RF, MLP, LSTM, GRU, TCN wrappers
│   ├── inference/                  # GesturaEngine, RollingPredictor
│   ├── tts_nlp/                    # NLP correction + TTS abstraction
│   ├── export/                     # TFLite converter + validator
│   └── utils/                      # Metrics helpers
├── android/                        # Kotlin scaffold (Phase 5)
├── notebooks/                      # analysis.ipynb — dataset/metric exploration
├── data/raw/                       # Collected landmarks (.npy), by mode/label
├── models/                         # Trained models + TFLite exports
└── results/                        # Training result JSONs
```

---

## Installation

### Prerequisites

- **Python 3.12** — MediaPipe publishes no wheels for 3.13+, so a newer system
  Python will not work. Python 3.11 is also acceptable.
- **macOS** for `demo.py` as shipped — speech playback uses `afplay`. On
  Linux/Windows, swap `player_cmd` in `src/tts_nlp/tts.py` (`aplay`, `ffplay`,
  or a platform TTS engine); everything else is cross-platform.
- **Android Studio Hedgehog (2023.1.1) or newer** — only needed for the Android
  scaffold.

### Setup

```bash
git clone <repo>
cd gestura
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Version pins are load-bearing.** `mediapipe 0.10.14` requires `numpy<2`,
> which in turn forces `tensorflow==2.16.2` — the only TensorFlow release with
> both Python 3.12 wheels and `numpy<2` support. Do not bump TensorFlow or
> NumPy independently.

---

## Quickstart (Desktop Demo)

### Option A — With dummy data (no camera data needed)

Verifies the full pipeline end to end in about a minute, without collecting a
single real gesture.

```bash
# 1. Generate a synthetic dataset (50 samples per class by default)
python generate_dummy_data.py --mode all --samples 50

# 2. Train every model on it
python train.py --mode all --model all

# 3. Launch the live demo
python demo.py
```

**What to expect:** the camera window opens, MediaPipe landmarks are drawn over
your hands, and the overlay shows the current mode (`IDLE` / `STATIC` /
`DYNAMIC`), a motion score, a large predicted letter with a confidence bar, and
the accumulated text buffer. **The predictions will be nonsense** — the models
were trained on random synthetic landmarks and have never seen a real BISINDO
sign. That is the point: it proves capture → features → inference → text → TTS
is wired correctly. Letters still confirm, the green border still flashes, and
TTS still fires 3 seconds after the last confirmed letter, so every stage is
observable.

> Dummy-trained runs report perfect accuracy in `results/`. Synthetic classes
> are trivially separable; treat those numbers as a smoke test, never as
> performance evidence.

### Option B — With real data (meaningful recognition)

```bash
# 1. Collect static gestures — repeat per letter
python collector.py --label A --mode static --contributor yourname

# 2. Collect dynamic gestures — repeat per letter (J, R, Y)
python collector.py --label J --mode dynamic --contributor yourname

# 3. Check coverage and per-contributor balance
python validator.py                 # static distribution
python validator.py --mode dynamic  # dynamic distribution

# 4. Train
python train.py --mode all --model all

# 5. Run the demo
python demo.py --static-model mlp --dynamic-model tcn
```

Collect *all* letters of a mode before training that mode — a class with no
samples cannot be learned, and the label encoder is built from what is on disk.

### Demo Controls

| Key | Action |
|---|---|
| `Q` / `ESC` | Quit (prints the final text buffer to stdout) |
| `BACKSPACE` | Delete last letter |
| `C` | Clear text buffer |
| *(automatic)* | TTS fires 3 s after the last confirmed letter |
| *(automatic)* | A space is appended after 2 s with no hands visible |

### Demo flags

| Flag | Default | Effect |
|---|---|---|
| `--static-model {rf,mlp}` | `rf` | Static classifier |
| `--dynamic-model {lstm,gru,tcn}` | `tcn` | Dynamic classifier |
| `--motion-threshold FLOAT` | `0.03` | Static/dynamic routing boundary |
| `--confirm-frames INT` | `8` | Votes needed out of a 10-frame window |
| `--tts-delay FLOAT` | `3.0` | Seconds of silence before auto-speak |
| `--no-tts` | off | Silence speech (correction still runs) |
| `--no-nlp` | off | Disable spell correction |
| `--no-landmarks` | off | Hide MediaPipe landmark drawing |

---

## Data Collection

The collector never stores images. Each sample is a MediaPipe **world landmark**
array saved as `.npy`, alongside a per-label CSV row and a `manifest.json`
entry. This keeps the dataset small, avoids storing anyone's face, and means
contributors are recorded as sample counts rather than footage.

- **Landmarks, not images** — `(2, 21, 3)` float32 per static sample;
  `(20, 2, 21, 3)` per dynamic sequence (20 frames).
- **Normalized on capture** — wrist translated to the origin, then scaled by the
  wrist→middle-MCP distance. The result is invariant to hand size and distance
  from the camera. Slot 0 is the right/first hand, slot 1 the left/second; a
  missing hand is all zeros.
- **Auto-capture** — a sample is saved whenever detection confidence exceeds
  `0.7`, with a 500 ms cooldown between static captures and a 1 s gap between
  dynamic sequences. A 3-second countdown precedes each dynamic take.
- **Resume support** — the collector scans the filesystem for the highest saved
  index and continues from there, so a session can be interrupted freely.
- **Recommended targets** — **1500 samples per static class**, **300 sequences
  per dynamic class** (`STATIC_TARGET` / `DYNAMIC_TARGET` in `config.py`).

```bash
# Static gesture
python collector.py --label A --mode static --contributor yourname

# Dynamic gesture
python collector.py --label J --mode dynamic --contributor yourname

# Check progress
python validator.py
```

`--label` and `--mode` must agree with the category table in `config.py` —
requesting `--label J --mode static` is rejected rather than silently written to
the wrong directory.

---

## Training

```bash
python train.py --mode static  --model rf     # Random Forest
python train.py --mode static  --model mlp    # MLP
python train.py --mode dynamic --model lstm   # LSTM  (needs flex ops on Android)
python train.py --mode dynamic --model gru    # GRU   (needs flex ops on Android)
python train.py --mode dynamic --model tcn    # TCN   (recommended for mobile)
python train.py --mode all     --model all    # Everything
```

`--model` must match `--mode`: `rf`/`mlp` are static, `lstm`/`gru`/`tcn` are
dynamic. The split is a stratified 80/20 with `random_state=42`, shared with
`export.py --validate` so TFLite is checked against genuinely held-out data.

Each run writes `results/<mode>_<model>_<timestamp>.json` containing accuracy,
per-class F1, macro/weighted F1, the confusion matrix, label names, train/test
sizes, feature count, and wall-clock training time. Trained artifacts land in
`models/` as `rf_static.pkl` and `{mlp,lstm,gru,tcn}_*.keras`, plus a label
encoder per mode.

**Reported accuracy: TBD (pending real dataset collection).** Every metric
currently in `results/` comes from synthetic data and is not indicative of
real-world performance.

---

## Android Deployment

### 1. Export models

```bash
python export.py --model all --validate
python scripts/copy_assets.py
python scripts/generate_test_vectors.py
```

`export.py` produces `models/tflite/`: four quantized `.tflite` models, two
label-encoder JSONs, and `feature_config.json`. `--validate` compares TFLite
predictions against the Keras originals on the held-out test split.
`copy_assets.py` copies all of it into
`android/app/src/main/assets/gestura/`.

> `feature_config.json` is the single source of truth for inference parameters
> on Android. Its values are introspected from `GesturaEngine.__init__`
> defaults — to change a threshold, edit the Python engine and re-export. No
> inference constant is hardcoded in Kotlin.

### 2. Hand landmarker

Download MediaPipe's hand landmarker model and place it at
`android/app/src/main/assets/hand_landmarker.task`:

```
https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

### 3. Build

1. Open the `android/` folder in Android Studio.
2. Let Gradle sync (pulls TFLite, MediaPipe Tasks, and CameraX).
3. **Run `FeatureExtractorTest` first** — right-click → Run. This JVM JUnit test
   asserts that Kotlin feature extraction is numerically identical to Python
   against the fixtures from `generate_test_vectors.py`. It is the project's one
   real automated test; re-generate the vectors whenever `src/features/`
   changes.
4. Run the `app` configuration on a connected device (**minSdk 29 / Android
   10+**, compileSdk/targetSdk 34, camera required). Grant camera permission.

### 4. Python ↔ Kotlin mapping

| Python | Kotlin |
|---|---|
| `src/inference/engine.py` `GesturaEngine` | `inference/GesturaEngine.kt` |
| `src/features/static_features.py` | `FeatureExtractor.extractStatic()` |
| `src/features/dynamic_features.py` | `FeatureExtractor.extractDynamic()` |
| `hands.py` `normalize_hand` | `FeatureExtractor.normalizeHand()` |
| `src/tts_nlp/tts.py` | `tts/TTSManager.kt` (Android `TextToSpeech`) |
| `EngineOutput` dataclass | `inference/EngineOutput.kt` |
| `models/*.keras` + encoders | `assets/gestura/*.tflite` + `label_encoder_*.json` |
| engine constructor defaults | `assets/gestura/feature_config.json` → `GesturaConfig` |

---

## System Requirements

Derived from the pinned toolchain and the Android manifest; treat the
recommended column as the target for a deployed unit, not a hard floor.

### Deployment tablet / phone (end-user device)

| | Minimum | Recommended |
|---|---|---|
| OS | Android 10 (API 29) | Android 13 (API 33) or newer |
| SoC | Quad-core ARM64, 2.0 GHz | Octa-core ARM64 with NPU/GPU delegate support |
| RAM | 3 GB | 6 GB |
| Storage (app + assets) | 150 MB free | 500 MB free |
| Camera | Front-facing, 720p @ 30 fps | Front-facing, 1080p @ 30 fps, autofocus |
| Display | 8" | 10" or larger (two-hand signs need framing room) |
| Network | None — inference and TTS are fully offline | None |

### Training / development machine

| | Minimum | Recommended |
|---|---|---|
| OS | macOS 12+, Ubuntu 20.04+, or Windows 10+ | macOS 14+ (Apple Silicon) |
| CPU | 4-core x86-64 or ARM64 | 8-core Apple Silicon / equivalent |
| RAM | 8 GB | 16 GB |
| Storage | 10 GB free (venv ≈ 3 GB, dataset, model artifacts) | 25 GB free |
| GPU | Not required — models are small enough to train on CPU | Apple Silicon GPU or CUDA GPU for faster dynamic-model runs |
| Python | 3.11 or 3.12 | 3.12 |
| Camera | Any UVC webcam, 720p @ 30 fps | 1080p @ 30 fps |
| Network | Required for `pip install`, the NLP dictionary download, and gTTS | Required |

### Kiosk mode (fixed installation — clinic, school, service desk)

| | Minimum | Recommended |
|---|---|---|
| Device | Android 10 tablet, 10" | Android 13 tablet, 12"+ |
| Mounting | Stable stand, camera at chest height | Adjustable stand, camera at chest height |
| Framing | 1.0–1.5 m clear space in front of the camera | 1.5–2.0 m, plain background |
| Lighting | 200 lux, front-lit, no strong backlight | 300–500 lux, diffuse, front-lit |
| Power | Continuous mains power (camera + inference are sustained load) | Mains power with UPS |
| Audio | Built-in speaker | External speaker, 2 W+ for noisy rooms |
| Lockdown | Android screen pinning | Device-owner kiosk policy, auto-launch on boot |

---

## Known Limitations

- **RF is not exported to TFLite.** scikit-learn Random Forests have no TFLite
  representation, so RF is desktop-only. Android uses MLP for static letters.
- **LSTM/GRU require the flex-ops delegate** (`tensorflow-lite-select-tf-ops`),
  which adds roughly 10 MB to the APK. TCN and MLP convert to builtins only —
  shipping those two alone lets you drop the dependency entirely.
- **Dynamic-range quantization only.** Full INT8 quantization needs a
  representative real dataset for calibration, which does not exist yet.
- **NLP spell correction is not yet ported to Android.** The Android app speaks
  the raw accumulated text; correction runs on desktop only.
- **Narrow contributor base.** Collected so far from 2 contributors aged 16–17
  with *sawo matang* skin tone. Generalization to different hand sizes, skin
  tones, ages, and signing styles is unverified and likely to degrade. More
  diverse data is the single highest-value improvement available.
- **Dynamic gestures need an uninterrupted run.** J, R, and Y require 20
  consecutive moving frames; brief occlusion or a dropped detection resets the
  buffer and the gesture must be repeated.
- **Accuracy is unmeasured on real data.** All current metrics come from
  synthetic samples — **TBD (pending real dataset collection)**.
- **gTTS needs network access at speak time.** Android's built-in TTS does not;
  the desktop demo degrades to silent operation without connectivity.

---

## Roadmap

1. **Collect a real dataset** — all 26 letters, 3+ contributors, varied lighting,
   backgrounds, and camera distances.
2. **Train and validate on real data** — tune `motion_threshold`,
   `confirm_frames`, and the confirmation confidences against genuine motion
   profiles rather than synthetic ones.
3. **Benchmark honestly** — RF vs MLP (static) and LSTM vs GRU vs TCN (dynamic)
   on the real test split, reporting per-class F1 and latency, not just accuracy.
4. **INT8 quantization** once a representative dataset exists for calibration.
5. **Port NLP spell correction to Android** — Kotlin Levenshtein plus a bundled
   word list, keeping the app fully offline.
6. **Expand beyond the alphabet** — common BISINDO words and phrases, so users
   are not restricted to fingerspelling.
7. **Multi-contributor diversity expansion** — broaden age, skin tone, hand size,
   and signing-style coverage to make generalization measurable.

---

## Contributing

### Reporting issues

Open an issue including: the command you ran, the full traceback or the
on-screen overlay state, your OS and Python version (`python -V`), and the
output of `pip freeze | grep -E 'mediapipe|tensorflow|numpy'`. Version drift in
those three packages is the most common cause of breakage — see the pin note in
[Installation](#installation).

### Adding vocabulary

1. Add the new label to the appropriate set in `config.py` (`STATIC_1H`,
   `STATIC_2H`, `DYNAMIC_1H`, or `DYNAMIC_2H`). Mode, expected hand count,
   targets, and CSV schemas follow automatically.
2. Collect samples:
   `python collector.py --label <NEW> --mode <static|dynamic> --contributor <id>`.
   Aim for the same targets as existing classes — 1500 static samples or 300
   dynamic sequences — so the set stays balanced.
3. Verify with `python validator.py [--mode dynamic]`.
4. Retrain: `python train.py --mode all --model all`. The label encoder is
   rebuilt from disk, so every model must be retrained together.
5. Re-export for Android: `python export.py --model all --validate` then
   `python scripts/copy_assets.py`.

### Porting to other platforms

- **TTS playback** is the main platform-specific seam. `src/tts_nlp/tts.py`
  defines `player_cmd = ["afplay"]` (macOS) on the gTTS backend; swap it for
  `aplay`, `ffplay`, or a native engine, or implement the backend interface
  directly. The code marks this spot in its module docstring. `NullTTSBackend`
  is available for headless runs, and `demo.py --no-tts` selects it.
- **Camera / display**: on macOS, anything touching `cv2.imshow` or the camera
  must run on the main thread — `collector.py` and `demo.py` already do. Other
  platforms are less strict, but keeping the constraint costs nothing.
- **Inference core**: `src/inference/engine.py` is deliberately UI-free (no
  OpenCV, no MediaPipe imports) and accepts an injectable timestamp, so it can
  be driven headlessly from any frame source or test harness. Port the I/O
  around it, not the engine itself — that is exactly what the Android app does.
- **New runtimes**: mirror `FeatureExtractor` and validate against
  `scripts/generate_test_vectors.py` output, as `FeatureExtractorTest` does for
  Kotlin. Feature parity is the contract; everything else is replaceable.

---

## Credits

- **Abravia Mouzahra Ramadhani** & **Shabri Sebastian Siregar** — SMK Telkom Malang
- **MediaPipe** by Google — hand landmark detection
- **[hermitdave/FrequencyWords](https://github.com/hermitdave/FrequencyWords)** —
  Indonesian word frequency corpus (50k) used for spell correction
- **WHO**, **World Bank**, and **Kementerian Sosial RI** — cited hearing-loss and
  Deaf-population statistics

---

## License

Released under the **MIT License**.
