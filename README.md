# Qwen3-Omni — Streaming Intent Prediction System

Real-time multimodal intent prediction for Human-Robot Interaction using **Qwen3-Omni** served via **vLLM**.

The system watches a video stream (with optional audio), predicts the *near-future* intention of the human/agent in the scene (approach, gesture, withdraw, continue, …), and identifies which object is being targeted — all with **1–2 seconds of advance warning**.

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Prerequisites](#prerequisites)
3. [Installation](#installation)
4. [Quick Start](#quick-start)
5. [Usage Guide](#usage-guide)
6. [File Descriptions](#file-descriptions)
7. [How It Works](#how-it-works)
8. [Configuration Reference](#configuration-reference)
9. [Evaluation](#evaluation)
10. [Troubleshooting](#troubleshooting)

---

## Architecture Overview

```
┌──────────────────┐     frames @ 30 fps     ┌──────────────────┐
│                  │ ─────────────────────▶   │   FrameBuffer    │
│  Video Source    │                          │   (90-frame ring)│
│  (.mp4 / camera) │                          └────────┬─────────┘
└──────────────────┘                                   │
                                                       │  every N seconds
┌──────────────────┐     audio chunks         ┌────────▼─────────┐
│  Audio Source    │ ─────────────────────▶   │   Scheduler      │
│  (.wav / mic)    │                          │   (inference      │
└──────────────────┘     ┌────────────────┐   │    interval)      │
                         │   RingBuffer   │◀──┤                  │
                         │   (2 s audio)  │   └────────┬─────────┘
                         └────────────────┘            │
                                                       │  InferenceInput
                                               ┌───────▼──────────┐
                                               │  Inference Worker │
                                               │  (Qwen3-Omni     │
                                               │   via vLLM)      │
                                               └───────┬──────────┘
                                                       │
                                               ┌───────▼──────────┐
                                               │  PredictionOutput │
                                               │  { intent, conf,  │
                                               │    target_object,  │
                                               │    reason }        │
                                               └───────┬──────────┘
                                                       │
                                               ┌───────▼──────────┐
                                               │  predictions.jsonl│
                                               └──────────────────┘
```

### Key Design Decisions

| Decision | Why |
|---|---|
| **3-frame composite** | vLLM limits 1 image per prompt; stitching 3 frames side-by-side gives temporal/motion context in a single image |
| **Thinking mode OFF** | Qwen3 `<think>` blocks consume tokens before JSON output; disabling yields 100% parse success |
| **Regex fallback parser** | If JSON output is malformed, regex extracts fields instead of failing |
| **Backpressure scheduler** | Skips inference ticks when the worker is busy — prevents queue flooding |
| **Connection pooling** | Reuses TCP connections to vLLM — reduces per-request overhead |

---

## Prerequisites

1. **Python 3.10+**
2. **vLLM server** running Qwen3-Omni (30B A3B or similar). Example launch command:

```bash
VLLM_V1_ENABLED=0 python -m vllm.entrypoints.openai.api_server \
    --model /path/to/Qwen3-Omni-30B-A3B-Instruct \
    --served-model-name qwen3-30b-a3b \
    --tensor-parallel-size 2 \
    --gpu-memory-utilization 0.8 \
    --max-model-len 32768 \
    --limit-mm-per-prompt '{"audio":1,"video":1,"image":1}' \
    --port 8000
```

> **Important:** The `--limit-mm-per-prompt image=1` flag is required. The system works around this by stitching multiple frames into one composite image.

3. **ffmpeg** (optional, for transcoding videos to H.264 if needed)

---

## Installation

```bash
# Clone or copy this folder
cd qwen_streaming_intent

# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
# .venv\Scripts\activate    # Windows

# Install dependencies
pip install -r requirements.txt
```

---

## Quick Start

### 1. Run prediction on the sample video

```bash
python file_based_predictor.py \
    --video sample_data/cleaning_h264.mp4 \
    --no-audio \
    --interval 0.5 \
    --output results/predictions.jsonl \
    --vllm-url http://<YOUR_VLLM_IP>:8000/v1
```

This will:
- Open `cleaning_h264.mp4` (35.7 s, 30 fps)
- Feed frames at real-time pace
- Run inference every 0.5 s (~70 predictions)
- Save predictions to `results/predictions.jsonl`

### 2. Evaluate against ground truth

```bash
python compare_ground_truth.py \
    results/predictions.jsonl \
    sample_data/cleaning_ground_truth.json \
    --output results/report.txt
```

---

## Usage Guide

### From a video file (.mp4)

```bash
python file_based_predictor.py \
    --video path/to/video.mp4 \
    --no-audio \
    --interval 0.5 \
    --output predictions.jsonl
```

> **Note:** The video must be in a codec that OpenCV can decode (H.264, H.265, MJPEG, etc.). If your video is AV1, transcode first:
> ```bash
> ffmpeg -i input.mp4 -c:v libx264 -preset fast -crf 18 -an output_h264.mp4
> ```

### From extracted frames

```bash
python file_based_predictor.py \
    --frames-dir path/to/frames/ \
    --no-audio \
    --interval 2.0 \
    --output predictions.jsonl
```

Frames should be JPEG or PNG files that sort alphabetically in temporal order (e.g., `frame_000001.jpg`, `frame_000002.jpg`, …).

### With audio

```bash
python file_based_predictor.py \
    --video video.mp4 \
    --audio-file audio.wav \
    --interval 0.5 \
    --output predictions.jsonl
```

### Specifying known objects

```bash
python file_based_predictor.py \
    --video video.mp4 \
    --no-audio \
    --interval 0.5 \
    --scene-objects red_cube green_plate tissue_box \
    --output predictions.jsonl
```

If `--scene-objects` is omitted, the model auto-detects objects from the video.

---

## File Descriptions

```
qwen_streaming_intent/
├── qwen_inference_engine.py        # Core inference engine (Qwen3-Omni API calls)
├── streaming_intent_predictor.py   # Streaming pipeline (buffers, scheduler, workers)
├── file_based_predictor.py         # CLI tool: run predictions on video files
├── compare_ground_truth.py         # CLI tool: evaluate predictions vs ground truth
├── requirements.txt                # Python dependencies
├── README.md                       # This file
└── sample_data/
    ├── cleaning_h264.mp4           # Sample video (35.7 s, 640×480, H.264)
    └── cleaning_ground_truth.json  # Ground truth annotations (14 events)
```

### Module Dependency Chain

```
file_based_predictor.py
  └─▶ streaming_intent_predictor.py  (StreamingIntentPredictor, StreamConfig)
  └─▶ qwen_inference_engine.py       (FastQwenInferenceEngine)

compare_ground_truth.py              (standalone, no internal imports)
```

---

## How It Works

### 1. Frame Ingestion

Frames are fed into a **FrameBuffer** (ring buffer of 90 frames ≈ 3 seconds at 30 fps). When the scheduler fires, it subsamples 3 evenly-spaced frames from the buffer, giving the model a view of `t-2s`, `t-1s`, and `t-now`.

### 2. Frame Stitching

Since vLLM only allows 1 image per prompt, the 3 frames are stitched **side-by-side** into a single composite image (960×240). Each panel is labeled with its temporal position (`t-2s | t-1s | t-now`).

### 3. Inference

The composite image (and optional audio) is sent to Qwen3-Omni via the OpenAI-compatible API. The model receives a structured prompt with an explicit **decision tree**:

1. Compare hand positions across panels
2. Barely changed → `continue`
3. Moving toward object → `approach`
4. Touching/holding object → `gesture`
5. Moving away → `withdraw`

The model returns a JSON object:
```json
{
    "predicted_intent": "approach",
    "confidence": 0.90,
    "target_object": "green plate",
    "reason": "Hand moving toward the plate from idle position"
}
```

### 4. Streaming & Early Stop

Responses are streamed token-by-token. As soon as the closing `}` of the JSON object is detected, the stream is **closed early** — saving tokens and latency.

### 5. Robust Parsing

The response is first parsed as JSON. If that fails (malformed output), a **regex fallback** extracts `predicted_intent`, `confidence`, `target_object`, and `reason` from the raw text.

---

## Configuration Reference

### CLI Arguments (`file_based_predictor.py`)

| Argument | Default | Description |
|---|---|---|
| `--video` | — | Path to .mp4 video file |
| `--frames-dir` | — | Directory with JPEG/PNG frames |
| `--audio-file` | None | Path to WAV audio file |
| `--no-audio` | False | Run in video-only mode |
| `--interval` | 0.5 (video) / 2.0 (frames) | Inference interval in seconds |
| `--output` | `predictions.jsonl` | Output JSONL file path |
| `--vllm-url` | `http://192.168.2.25:8000/v1` | vLLM server URL |
| `--model-name` | `qwen3-30b-a3b` | Model name on vLLM |
| `--scene-objects` | None | Space-separated list of object names |

### StreamConfig (programmatic use)

| Parameter | Default | Description |
|---|---|---|
| `inference_interval` | 0.2 | Seconds between inference calls |
| `audio_sample_rate` | 16000 | Audio sample rate (Hz) |
| `audio_buffer_duration` | 2.0 | Seconds of audio to buffer |
| `video_buffer_size` | 90 | Number of frames to buffer |
| `video_only` | False | Skip audio processing |
| `vllm_url` | `http://localhost:8000/v1` | vLLM endpoint |
| `model_name` | `qwen3-30b-a3b` | Served model name |

### Intent Classes

| Intent | Description |
|---|---|
| `approach` | Hand/arm moving toward an object (not yet touching) |
| `gesture` | Actively manipulating an object (grasping, holding, placing) |
| `withdraw` | Hand/arm moving away after completing an action |
| `continue` | No significant motion change; idle or holding position |
| `point` | Pointing at an object with extended finger |
| `change_target` | Trajectory redirecting toward a different object |
| `interrupt` | Abrupt stop or verbal "stop" command |
| `unknown` | Insufficient evidence |

---

## Evaluation

### Ground Truth Format

Create a JSON file with this structure:

```json
{
    "video_info": {
        "filename": "video.mp4",
        "duration": 35.7,
        "fps": 30
    },
    "annotations": [
        {
            "event_id": 1,
            "intent": "approach",
            "start_time": 4.0,
            "end_time": 6.0,
            "hand": "left",
            "target_object": "green plate",
            "description": "Left hand reaches toward the green plate"
        }
    ]
}
```

### Running Evaluation

```bash
python compare_ground_truth.py \
    predictions.jsonl \
    ground_truth.json \
    --output report.txt
```

### Metrics

- **Detection Rate** — % of ground truth events matched by at least one prediction
- **Advance Time** — how many seconds before the event the prediction was made (ideal: 1–2 s)
- **False Positive Rate** — predictions that don't match any ground truth event

### Expected Results (sample video)

| Intent | Detection Rate | Avg Advance Time |
|---|---|---|
| approach | 100% | 1.32 s |
| gesture | 100% | 1.69 s |
| withdraw | 100% | — |
| continue | 0% | — |

---

## Troubleshooting

### "Cannot open video" error
The video codec may not be supported by your OpenCV build. Transcode to H.264:
```bash
ffmpeg -i input.mp4 -c:v libx264 -preset fast -crf 18 -an output.mp4
```

### All predictions are "unknown"
1. Check that vLLM is running: `curl http://<IP>:8000/health`
2. Verify `--vllm-url` and `--model-name` match your server config
3. Check that `--limit-mm-per-prompt '{"audio":1,"video":1,"image":1}'` is set on the vLLM server

### High parse failure rate
Ensure thinking mode is disabled. The system does this automatically via:
```python
extra_body={"chat_template_kwargs": {"enable_thinking": False}}
```
If you're using a custom engine, make sure this parameter is included in all API calls.

### Inference is slow (>2 s per call)
- Use `FastQwenInferenceEngine` (default in `file_based_predictor.py`)
- Increase `--interval` to reduce backpressure
- Use tensor parallelism (`--tensor-parallel-size 2`)
- Reduce `max_tokens` in the engine (default: 80)

---

## Programmatic Usage

```python
from streaming_intent_predictor import StreamingIntentPredictor, StreamConfig
from qwen_inference_engine import FastQwenInferenceEngine
import numpy as np

# Configure
config = StreamConfig(
    inference_interval=0.5,
    vllm_url="http://192.168.2.25:8000/v1",
    model_name="qwen3-30b-a3b",
    video_only=True,
    log_file="predictions.jsonl",
)

# Create predictor and engine
predictor = StreamingIntentPredictor(config)
engine = FastQwenInferenceEngine(
    vllm_url=config.vllm_url,
    model_name=config.model_name,
)
predictor.scheduler.set_inference_engine(engine)

# Start
predictor.start(num_workers=1)

# Feed frames (from your camera, simulation, etc.)
frame = np.zeros((480, 640, 3), dtype=np.uint8)  # replace with real frame
predictor.add_frame(frame)

# Check predictions
predictions = predictor.get_all_predictions()
for pred in predictions:
    print(f"{pred.predicted_intent} → {pred.target_object} (conf={pred.confidence:.2f})")

# Stop
predictor.stop()
```

---

## License

This project is part of a Master's Thesis on Human-Robot Interaction with the Unitree G1 robot.
