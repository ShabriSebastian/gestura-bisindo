# DEVELOPMENT.md

Developer guide for this repository: environment, data contracts, and gotchas.

## Project

Gestura: real-time BISINDO (Indonesian sign language) alphabet recognition. Webcam → MediaPipe hand landmarks → static (held pose) or dynamic (20-frame motion) classifiers → accumulated text → Indonesian spell correction → TTS. Desktop Python pipeline plus a TFLite/Kotlin Android port under `android/`.

## Environment

- Use the project venv: `.venv/bin/python` (Python **3.12** — MediaPipe has no 3.13+ wheels; system python3 is 3.14 and will not work).
- Version pins are load-bearing: mediapipe 0.10.14 forces `numpy<2`, which forces `tensorflow==2.16.2` (the only TF with both Python-3.12 wheels and numpy<2 support). Don't bump TF or numpy independently.
- macOS: anything using `cv2.imshow`/camera must stay on the main thread (collector.py and demo.py already do this).

## Commands

```bash
.venv/bin/pip install -r requirements.txt          # all deps, pinned for macOS arm64

# Data collection (webcam) — label/mode must agree with the category table in config.py
.venv/bin/python collector.py --label A --mode static --contributor <id>
.venv/bin/python collector.py --label J --mode dynamic --contributor <id>
.venv/bin/python validator.py [--mode dynamic]     # dataset distribution report

# Pipeline testing without real data
.venv/bin/python generate_dummy_data.py --mode all --samples 50

# Training / export / Android assets
.venv/bin/python train.py --mode all --model all   # rf|mlp (static), lstm|gru|tcn (dynamic)
.venv/bin/python export.py --model all --validate  # Keras → TFLite + feature_config.json
.venv/bin/python scripts/copy_assets.py            # → android/app/src/main/assets/gestura/
.venv/bin/python scripts/generate_test_vectors.py  # parity fixtures for the Kotlin test

# Live desktop demo (needs trained models)
.venv/bin/python demo.py [--static-model mlp] [--no-tts] [--no-nlp]
```

There is no pytest suite; phases were verified with inline scripts. The one real test is Android-side: `FeatureExtractorTest` (JVM JUnit in Android Studio) asserts Kotlin feature extraction matches Python against `scripts/generate_test_vectors.py` output. Re-generate vectors whenever `src/features/` changes.

## Architecture

Data flows through contracts that span many files — keep them in sync:

1. **Landmark format**: everything downstream consumes `(2, 21, 3)` float32 **normalized** world landmarks — wrist at origin, scaled by wrist→middle-MCP distance (`hands.normalize_hand`, mirrored by `FeatureExtractor.normalizeHand` in Kotlin). Slot 0 = right/first hand, slot 1 = left/second; missing hand = all zeros. Raw MediaPipe world landmarks are NOT in this form — normalization must happen at capture/inference time. Dynamic samples are `(20, 2, 21, 3)`.
2. **Feature vectors**: `src/features/static_features.py` → 162-D (126 raw + 36 derived, fixed group order documented in its docstring); `dynamic_features.py` → `(20, 324)` (static + velocity). The Kotlin `FeatureExtractor.kt` must stay numerically identical — that's what the test vectors enforce.
3. **Label categories** live only in `config.py` (`STATIC_1H/2H`, `DYNAMIC_1H/2H`); mode, expected hand count, targets, and CSV schemas all derive from it. J/R are 1-hand: their second hand slot is zeroed everywhere, including dummy data — a 2-hand dynamic input legitimately classifies as Y.
4. **Engine state machine** (`src/inference/engine.py`, mirrored in `android/.../GesturaEngine.kt`): smoothed 5-frame motion routes each frame to idle / static (10-frame rolling vote, 8/10 + mean conf ≥ 0.70 + 1.5 s cooldown) / dynamic (20 consecutive moving frames, conf ≥ 0.80). Mode switches clear the opposing buffer. The engine is deliberately UI-free (no cv2/mediapipe imports) and takes an injectable timestamp for headless testing.
5. **`feature_config.json`** (produced by `src/export/tflite_converter.py`, consumed by Android `GesturaConfig`) is the single source of truth for inference parameters; its values are introspected from `GesturaEngine.__init__` defaults — change thresholds there, then re-export. Nothing inference-related is hardcoded in Kotlin.
6. **Persistence**: `.npy` per sample + per-label CSV + `manifest.json` (atomic writes via `storage.py`); resume scans the filesystem for the max index, the manifest tracks per-contributor counts.

## Gotchas

- **TFLite conversion**: never use `TFLiteConverter.from_keras_model` — under Keras 3 it aborts the whole process (uncatchable LLVM error) on BatchNorm models. Always go `model.export()` → `from_saved_model` (already done in `src/export/tflite_converter.py`). mlp/tcn convert to builtins only; lstm/gru need flex ops (`tensorflow-lite-select-tf-ops` on Android).
- TensorFlow transitively imports cv2, so "module X must not import cv2" constraints can only be checked by grepping the source, not via `sys.modules`.
- RF is desktop-only (no TFLite form); Android uses MLP for static.
- `src/tts_nlp/nlp.py` downloads its Indonesian dictionary (pyspellchecker ships none) to `models/id_frequency_50k.txt` on first use; offline/no-dictionary degrades to pass-through correction.
- Convention: dummy-data artifacts (`data/`, `manifest.json`, trained models, `models/tflite/`, Android asset copies, `results/*.json`) are test fixtures — regenerate freely, clean up after testing, never commit as real data. `models/id_frequency_50k.txt` and `feature_test_vectors.json` are keepers.
- gTTS needs network at speak time; Android TTS does not. The desktop TTS sets `is_speaking` synchronously inside `speak()` before its worker thread starts — callers poll it per frame, and moving that assignment into the thread reintroduces a double-fire race.
