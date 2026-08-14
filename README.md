# On-Device Temporal Gesture Recognition with Arm-Optimized Inference

## Project Overview

A privacy-preserving, low-power gesture-recognition system that runs entirely
on-device on an Android phone (Arm CPU) — no cloud, no video ever leaves the
device. The phone's camera feed is processed through a cheap motion-based gate,
MediaPipe hand-landmark extraction, and two lightweight neural networks (a
static-pose MLP and a temporal TCN for dynamic gestures) to recognize hand
gestures in real time and trigger on-device actions.

The core contribution isn't the gesture app itself — it's the systematic,
measured optimization pipeline behind it: FP32 baseline → INT8 quantization →
ExecuTorch export with the XNNPACK backend (Arm-optimized CPU kernels), with
before/after benchmarks (accuracy, model size, latency) captured at every
stage, plus an adaptive motion-gating layer that avoids running the expensive
model pipeline on every frame.

This matters because most gesture-recognition demos either run in the cloud
(privacy/latency cost) or report a single accuracy number with no systems-level
optimization story. This project shows the full trade-off space: what
quantization buys you, what it costs, and where Arm-specific tooling
(XNNPACK/KleidiAI-class kernels) actually pays off versus where small-model
overhead dominates — an honest, data-backed result rather than a single
cherry-picked win.

## Functionality / Output

**Pipeline:** Camera → motion-gate (frame-differencing, near-zero cost) →
MediaPipe HandLandmarker (21 keypoints) → feature engineering (wrist-relative,
scale-normalized coordinates + fingertip-distance features) → classification:
- **Static MLP** — 5 classes: thumbs_up, palm, fist, pinch, no_gesture
- **Dynamic TCN** — 4 classes: swipe_left, swipe_right, wave, no_gesture (sliding
  20-frame window)

**Final deliverables:**
- `static_mlp_xnnpack.pte` / `dynamic_tcn_xnnpack.pte` — Arm-optimized,
  quantization-aware, ExecuTorch-exported models with the XNNPACK backend
- A working Android app running the full pipeline live on-device
- Benchmark data: FP32 vs INT8 vs ExecuTorch/XNNPACK for both models
  (accuracy, size, latency), plus per-stage on-device latency (motion gate,
  MediaPipe, classification)

**Current status (documented honestly):** Static gesture classification works
across all 5 classes with a measured on-device accuracy of ~93-94%
(fist/pinch show more confusion than other classes — likely due to
self-occlusion in MediaPipe's landmark estimation, confirmed in the training
confusion matrix). Dynamic gesture recognition reliably detects `swipe_left`;
`swipe_right` and `wave` need more training data collected directly on-device
to close a laptop-webcam vs. phone-camera domain gap. This gap is itself a
useful finding: it demonstrates that MediaPipe landmark quality varies with
the capture device, motivating device-matched data collection as future work.

## Benchmark Results

| Model | Stage | Accuracy | Size | Latency |
|---|---|---|---|---|
| Static MLP | FP32 baseline | 94.0% | 14.24 KB | 0.064 ms |
| Static MLP | INT8 quantized | 94.0% | 7.95 KB | 0.372 ms |
| Dynamic TCN | FP32 baseline | 95.1% | 41.81 KB | 0.430 ms |
| Dynamic TCN | INT8 quantized | 95.1% | 17.77 KB | 0.462 ms |

**Key finding:** INT8 quantization delivers ~1.8-2.4x model size reduction
with zero accuracy loss on both models, but plain PyTorch CPU inference shows
no latency win at this model scale (quantize/dequantize overhead dominates at
these sizes) — this is exactly why ExecuTorch + XNNPACK matters: its
Arm-optimized INT8 kernels are built to realize the latency gain that naive
quantized inference cannot deliver on CPU.

On-device (OnePlus Nord CE 2) stage latencies: motion gate <1ms, MediaPipe hand
landmark extraction ~76-145ms, classification <1ms — showing the hand-landmark
stage, not the classifier, is the dominant cost, and motivating the
motion-gating architecture that avoids running it on every frame.

## Architecture

Camera → Motion Gate (frame-diff) → MediaPipe Hands (21 landmarks)
→ Feature engineering (69-dim: normalized coords + fingertip distances)
→ Static MLP (per-frame) / Dynamic TCN (20-frame window)
→ Gesture decision → On-screen action / trigger

Static and dynamic classification run in parallel from the same landmark
stream; the dynamic path buffers a rolling window and only fires when
confident.

## Setup Instructions

### Requirements
- Android phone (Arm CPU), Android Studio, USB debugging enabled
- Python 3.12, PyTorch, MediaPipe, ExecuTorch (for retraining/re-export only)

### Run the app
1. Clone this repo
2. Open `GestureControl/` in Android Studio
3. Connect your Android phone via USB (File Transfer mode, USB debugging
   allowed)
4. Click Run — installs and launches the app directly on-device
5. Grant camera permission when prompted

### Retrain / re-export models (optional)
1. `pip install -r requirements.txt`
2. Collect gesture data: `python collect_data.py <label> <static|dynamic> <session_tag>`
3. Train: `python train_static.py` and `python train_dynamic.py`
4. Quantize: `python quantize_static.py` and `python quantize_dynamic.py`
5. Export to ExecuTorch + XNNPACK (Colab recommended for Windows users, see
   `export_static_executorch.py` / `export_dynamic_executorch.py`)
6. Drop the resulting `.pte` files into `app/src/main/assets/`

## Demo Video
[link here]

## Tech Stack
Python, PyTorch, MediaPipe, ExecuTorch (XNNPACK backend), Kotlin, Jetpack
Compose, CameraX, Android

## License
MIT — see [LICENSE](./LICENSE)
