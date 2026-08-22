# Gestura Android

Minimal Android scaffold for real-time BISINDO recognition, mirroring the
desktop Python pipeline (Phases 1–4).

## 1. Prerequisites

- Android Studio Hedgehog (2023.1.1) or newer
- Android SDK 34, a device/emulator with **minSdk 29** (Android 10+) and a camera
- Python venv from the main project (for exporting models)

## 2. Export models

From the project root (requires trained models — train on real data, or
`python generate_dummy_data.py --mode all && python train.py --mode all --model all`):

```
python export.py --model all --validate
```

Produces `models/tflite/`: 4 quantized `.tflite` models, 2 label-encoder
JSONs, and `feature_config.json`.

## 3. Copy assets

```
python scripts/copy_assets.py
python scripts/generate_test_vectors.py   # feature-parity test fixtures
```

Then download MediaPipe's hand landmarker model and place it at
`app/src/main/assets/hand_landmarker.task`:
<https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task>

## 4. Build + deploy

1. Open the `android/` folder in Android Studio.
2. Let Gradle sync (downloads TFLite + MediaPipe + CameraX dependencies).
3. **Run the parity test first**: right-click `FeatureExtractorTest` → Run.
   This proves the Kotlin feature pipeline is numerically identical to Python.
4. Run the `app` configuration on a connected device. Grant camera permission.

## 5. Python ↔ Kotlin class mapping

| Python | Kotlin |
|---|---|
| `src/inference/engine.py` `GesturaEngine` | `inference/GesturaEngine.kt` |
| `src/features/static_features.py` | `FeatureExtractor.extractStatic()` |
| `src/features/dynamic_features.py` | `FeatureExtractor.extractDynamic()` |
| `hands.py` `normalize_hand` | `FeatureExtractor.normalizeHand()` |
| `src/tts_nlp/tts.py` | `tts/TTSManager.kt` (Android TextToSpeech) |
| `EngineOutput` dataclass | `inference/EngineOutput.kt` |
| `models/*.keras` + encoders | `assets/gestura/*.tflite` + `label_encoder_*.json` |
| engine constructor defaults | `assets/gestura/feature_config.json` → `GesturaConfig` |

## 6. Known limitations

- **RF model is not exported** — Random Forests have no TFLite representation;
  desktop-only. Use MLP for static letters on Android (`default_static_model`).
- **LSTM/GRU require the flex-ops delegate** (`tensorflow-lite-select-tf-ops`),
  which adds ~10 MB to the APK. TCN (the default) uses builtins only — drop the
  select-tf-ops dependency if you ship MLP+TCN alone.
- **Dynamic-range quantization only.** Full INT8 quantization needs a
  representative real dataset for calibration.
- **gTTS is replaced by Android's built-in TTS** (Indonesian locale) — no
  internet required for speech. Spell correction (Phase 4 NLP) is not yet
  ported to Android.
- Confirmed-letter spell correction, countdown overlay, and landmark drawing
  from the desktop demo are not part of this minimal scaffold.

## 7. Tuning

All inference parameters (motion threshold, vote window, confidences,
cooldown) live in `assets/gestura/feature_config.json` — regenerate with
`python export.py` and re-copy; no Kotlin changes needed.
