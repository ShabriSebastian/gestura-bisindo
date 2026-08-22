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

## 8. Two-tablet setup (Phase 6)

Gestura ships one APK that runs on both tablets; the role is chosen at launch.

```
   ┌──────────────────────────┐                    ┌──────────────────────────┐
   │  TABLET A — PELANGGAN    │                    │  TABLET B — PETUGAS CS   │
   │                          │                    │                          │
   │  CameraX + MediaPipe     │   ws://…:8765      │  no camera, no models    │
   │  MLP + TCN inference     │ ◄────────────────► │  display + reply box     │
   │  WebSocket SERVER        │   letter,          │  WebSocket CLIENT        │
   │  no audio (Deaf user)    │   utterance,       │  Android TTS (offline)   │
   │                          │   response,        │                          │
   │  WiFi hotspot ───────────┼───ping/pong───────►│  joined to that hotspot  │
   └──────────────────────────┘                    └──────────────────────────┘
```

### 8.1 Network

Tablet A hosts the session, so it must own the network:

1. On **Tablet A**: Settings → Network & internet → Hotspot & tethering →
   **WiFi hotspot** → on. Note the network name and password.
2. On **Tablet B**: join that hotspot. Nothing else needs configuring.

A shared venue or office WiFi *usually* works too, but many guest networks
enable **AP client isolation**, which silently blocks tablet-to-tablet traffic
even though both devices show a valid IP. The hotspot setup avoids that entirely
and is the recommended configuration for a demo or a live counter.

### 8.2 Launch order

**Tablet A first** — the server has to be listening before anyone can connect.

1. **Tablet A**: open Gestura → **PELANGGAN**. It resolves its hotspot IP
   (typically `192.168.43.1`), starts the server on port 8765, and displays a QR
   code of the `ws://192.168.43.1:8765` URL with the URL printed underneath.
2. **Tablet B**: open Gestura → **PETUGAS CS** → **PINDAI QR** → point at
   Tablet A's screen.
3. Both status lines turn green (`CS TERHUBUNG 🟢` / `PELANGGAN TERHUBUNG 🟢`)
   and each tablet advances to its main screen automatically.

If the QR will not scan — glare, a cracked screen, a denied camera permission —
type the IP shown under the QR into the **manual entry** field on Tablet B and
press HUBUNGKAN. A bare IP is accepted; the `ws://` scheme and port are filled in.

### 8.3 Using it

- The customer signs. Each confirmed letter appears on both tablets at once.
- After **3 seconds** with no new letter, the buffer is sent as a complete
  utterance: Tablet B shows it under KALIMAT LENGKAP and **speaks it in
  Indonesian**, and Tablet A's buffer clears for the next phrase.
- The officer types a reply and presses KIRIM. It appears in large yellow text on
  Tablet A and clears itself after 30 seconds.
- `⌫` and `Hapus` on Tablet A fix a misrecognized letter before it is sent.

### 8.4 Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| "Tidak terhubung ke WiFi" on Tablet A | No non-loopback IPv4 | Turn the hotspot on *before* choosing PELANGGAN |
| QR shows a `10.x.x.x` address | Cellular interface picked | Disable mobile data; the app prefers `wlan`/`ap` interfaces but cannot if no WiFi is up |
| "Port 8765 sedang dipakai" | Previous instance still bound | Force-stop Gestura on Tablet A, then COBA LAGI (a fresh server is created — `start()` is one-shot) |
| Scan succeeds, connection times out | AP client isolation, or the tablets are on different networks | Use Tablet A's own hotspot |
| Connection drops mid-sentence | WiFi blip | The buffer is preserved on Tablet A and sending pauses; press HUBUNGKAN ULANG on Tablet B and it catches up |
| Tablet A shows "Model belum di-install" | `assets/gestura/` is empty | Run `python export.py --model all` then `python scripts/copy_assets.py` (sections 2–3) |

Pairing and the CS screen work even when the models are missing, so the network
layer can be exercised before the TFLite export step has been run.

### 8.5 Protocol

JSON over WebSocket, port 8765 (`GesturaProtocol.PORT`). No IP or port is
hardcoded anywhere — the IP comes from `NetworkUtils`.

| Direction | `type` | Fields |
|---|---|---|
| A → B | `letter` | `letter`, `textBuffer` |
| A → B | `utterance` | `text`, `textBuffer` |
| B → A | `response` | `text` |
| A → B | `ping` | — |
| B → A | `pong` | — |

`textBuffer` is **authoritative**: Tablet B renders it directly and never appends
`letter` itself. This matters because the engine appends a space after 2 s of no
hands without confirming a letter, so the buffer can change on its own.
`letter` is a label (`"A"`), a space (`" "`) when that idle space was added, or
`""` for a pure state sync such as the snapshot sent on connect.

Application-level ping/pong runs every 5 s to verify the message path, but actual
disconnect detection comes from Java-WebSocket's `connectionLostTimeout` (15 s),
which fires `onClose` even when a peer vanishes without closing the TCP
connection.
