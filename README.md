# Echo Scheduling Agent v4.7-AWS — LiveKit Voice Agent

A voice-enabled calendar booking assistant powered by a fine-tuned **Qwen3-4B** LoRA model, deployed on **LiveKit** with real-time Speech-to-Text and Text-to-Speech.

Echo manages Dr. Maya Chen's therapy practice calendar — checking availability, booking, rescheduling, and cancelling appointments via natural conversation.

## Architecture

```
User (voice/text)
    │
    ▼
LiveKit Cloud Room
    │
    ├── STT: Deepgram Nova-3 (speech → text)
    │
    ├── LLM: Fine-tuned Qwen3-4B (text → text, via model_server.py)
    │         ├── LoRA adapters (adapter_model.safetensors)
    │         ├── 4-bit NF4 quantization
    │         └── OpenAI-compatible API with SSE streaming
    │
    └── TTS: Cartesia Sonic-3 (text → speech)
```

## Files

| File | Description |
|------|-------------|
| `model_server.py` | FastAPI server exposing the fine-tuned model as an OpenAI-compatible `/v1/chat/completions` endpoint (supports streaming) |
| `livekit_agent.py` | LiveKit agent with voice pipeline (STT + LLM + TTS) and scheduling tool functions |
| `interactive_agent_v47.py` | Standalone text-based chat agent for testing the model without LiveKit |
| `adapter_model.safetensors` | LoRA adapter weights (fine-tuned on scheduling data) |
| `adapter_config.json` | LoRA adapter configuration |
| `tokenizer.json` / `tokenizer_config.json` | Tokenizer files |
| `chat_template.jinja` | Chat template for Qwen3-4B |
| `.env.example` | Environment variable template |
| `requirements.txt` | Python dependencies |

## Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA support (tested on RTX 4050, 6GB VRAM)
- [LiveKit Cloud](https://cloud.livekit.io/) account (free tier works)
- [LiveKit CLI](https://docs.livekit.io/home/cli/cli-setup/) (`winget install LiveKit.LiveKitCLI` on Windows)

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment

Copy the example and fill in your LiveKit credentials:

```bash
cp .env.example .env.local
```

Edit `.env.local`:

```env
LIVEKIT_URL=wss://your-project.livekit.cloud
LIVEKIT_API_KEY=your-api-key
LIVEKIT_API_SECRET=your-api-secret
LLM_BASE_URL=http://localhost:8000/v1
LLM_MODEL=qwen3-4b-scheduling
```

### 3. Start the model server

In a terminal:

```bash
python model_server.py
```

Wait for `[model_server] Model ready.` and `Uvicorn running on http://0.0.0.0:8000`.

### 4. Start the LiveKit agent

In a **separate** terminal:

```bash
python livekit_agent.py dev
```

Wait for `registered worker {"agent_name": "echo-scheduling", ...}`.

### 5. Connect via LiveKit Playground

1. Open [LiveKit Agents Playground](https://agents-playground.livekit.io/)
2. Click **Settings** (top-right)
3. Enter your **LiveKit URL**, **API Key**, and **API Secret**
4. Set **Agent name** to `echo-scheduling`
5. Click **Connect**

### 6. Manual agent dispatch (if auto-dispatch doesn't work)

If the playground shows "Waiting for agent" and the agent doesn't connect automatically, use the LiveKit CLI to manually dispatch:

```bash
lk dispatch create \
  --url wss://your-project.livekit.cloud \
  --api-key YOUR_API_KEY \
  --api-secret YOUR_API_SECRET \
  --room ROOM_NAME \
  --agent-name echo-scheduling
```

Replace `ROOM_NAME` with the room shown in the playground sidebar (e.g. `playground-UrKd-XQHK`).

### 7. Interact with the agent

**Recommended: use text chat** (type in the chat box in the playground). The model takes ~15-30 seconds per response on a local GPU, so voice interaction may be interrupted by new audio before the model finishes generating.

Example messages to try:
- `What times are free today?`
- `Book an appointment for John at 3 PM today for Individual Therapy`
- `Cancel Sarah Kim's 9 AM appointment on Tuesday`
- `Reschedule Tom Wilson from 4 PM to 5 PM on Tuesday`

## Standalone testing (no LiveKit)

To test the model directly without LiveKit:

```bash
python interactive_agent_v47.py
```

This runs a text-based chat loop in the terminal.

## Model Details

- **Base model:** Qwen/Qwen3-4B
- **Fine-tuning:** PEFT LoRA (rank 64, alpha 128)
- **Training:** SFT on scheduling conversation data
- **Quantization:** 4-bit NF4 via bitsandbytes
- **Framework:** PEFT 0.18.1, Transformers, TRL

## Performance Notes

- On RTX 4050 (6GB VRAM): ~15-30 seconds per response with `transformers.generate()`
- For production use, serve the model with vLLM on a cloud GPU for sub-second latency
- The model server supports SSE streaming, so TTS begins speaking as tokens arrive
