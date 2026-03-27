"""
OpenAI-compatible API server for the fine-tuned Qwen3-4B scheduling model.

Wraps the LoRA fine-tuned model in a FastAPI server that speaks the
OpenAI /v1/chat/completions protocol, so LiveKit (or any OpenAI client)
can use it as a drop-in LLM backend.

Supports both streaming (SSE) and non-streaming responses.

Run:  python model_server.py
      (starts on http://0.0.0.0:8000)
"""

import json, re, gc, os, uuid, time, threading
from typing import Optional, List, Any, Dict

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TextIteratorStreamer
from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
import uvicorn

# ---------------------------------------------------------------------------
# Configuration -- override with environment variables
# ---------------------------------------------------------------------------
BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen3-4B")
V46_ADAPTER = os.environ.get("V46_ADAPTER", "")
V47_ADAPTER = os.environ.get("V47_ADAPTER", os.path.dirname(os.path.abspath(__file__)))
SERVER_PORT = int(os.environ.get("MODEL_SERVER_PORT", "8000"))


# ---------------------------------------------------------------------------
# Pydantic models for the OpenAI chat-completions contract
# ---------------------------------------------------------------------------
class FunctionDef(BaseModel):
    name: str
    arguments: str

class ToolCallOut(BaseModel):
    id: str
    type: str = "function"
    function: FunctionDef

class MessageOut(BaseModel):
    role: str = "assistant"
    content: Optional[str] = None
    tool_calls: Optional[List[ToolCallOut]] = None

class Choice(BaseModel):
    index: int = 0
    message: MessageOut
    finish_reason: str = "stop"

class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[Choice]
    usage: Usage = Usage()

class ChatMessage(BaseModel):
    role: str
    content: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    tool_call_id: Optional[str] = None
    name: Optional[str] = None

class ChatCompletionRequest(BaseModel):
    model: str = "qwen3-4b-scheduling"
    messages: List[ChatMessage]
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Any] = None
    temperature: float = 0.3
    top_p: float = 0.9
    max_tokens: int = 800
    stream: bool = False


# ---------------------------------------------------------------------------
# Global model / tokenizer handles
# ---------------------------------------------------------------------------
_model = None
_tokenizer = None

app = FastAPI(title="Scheduling Model Server")


def _load_model():
    global _model, _tokenizer

    print(f"[model_server] Loading base: {BASE_MODEL} (4-bit NF4) ...")
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    _model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    _tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL, trust_remote_code=True, padding_side="right"
    )
    if _tokenizer.pad_token is None:
        _tokenizer.pad_token = _tokenizer.eos_token

    if os.path.exists(V46_ADAPTER):
        print(f"[model_server] Merging V4.6 adapter from {V46_ADAPTER} ...")
        _model = PeftModel.from_pretrained(_model, V46_ADAPTER)
        _model = _model.merge_and_unload()
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print(f"[model_server] V4.6 adapter not found at {V46_ADAPTER}, skipping")

    if os.path.exists(V47_ADAPTER):
        print(f"[model_server] Stacking V4.7 adapter from {V47_ADAPTER} ...")
        _model = PeftModel.from_pretrained(_model, V47_ADAPTER)
    else:
        print(f"[model_server] V4.7 adapter not found at {V47_ADAPTER}, skipping")

    _model.eval()
    gc.collect()
    torch.cuda.empty_cache()
    print("[model_server] Model ready.")


def _convert_messages(messages: List[ChatMessage]) -> List[Dict[str, Any]]:
    """Convert OpenAI-format messages to the format expected by apply_chat_template."""
    converted = []
    for msg in messages:
        entry: Dict[str, Any] = {"role": msg.role, "content": msg.content or ""}

        if msg.role == "assistant" and msg.tool_calls:
            tc_list = []
            for tc in msg.tool_calls:
                fn = tc.get("function", {})
                args = fn.get("arguments", "{}")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}
                tc_list.append({"function": {"name": fn.get("name", ""), "arguments": args}})
            entry["tool_calls"] = tc_list

        if msg.role == "tool":
            entry["role"] = "tool"
            entry["content"] = msg.content or ""

        converted.append(entry)
    return converted


def _convert_tools(tools: Optional[List[Dict[str, Any]]]) -> Optional[List[Dict[str, Any]]]:
    """Ensure tools are in the format the Qwen3 chat template expects."""
    if not tools:
        return None
    out = []
    for t in tools:
        if "function" in t:
            out.append({
                "type": "function",
                "function": t["function"],
            })
        else:
            out.append(t)
    return out


def _parse_tool_calls(text: str) -> List[ToolCallOut]:
    """Extract tool calls from model output, handling format variations."""
    calls = []

    # Standard format: <tool_call>{"name": "...", "arguments": {...}}</tool_call>
    for match in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.DOTALL):
        try:
            d = json.loads(match.group(1))
            calls.append(ToolCallOut(
                id=f"call_{uuid.uuid4().hex[:12]}",
                function=FunctionDef(
                    name=d.get("name", ""),
                    arguments=json.dumps(d.get("arguments", {})),
                ),
            ))
        except json.JSONDecodeError:
            continue

    if calls:
        return calls

    # Malformed variant: <tool_call>function_name<tool_call>{"key": ...}
    # Model sometimes emits two opening tags with the function name between them
    match = re.search(r"<tool_call>\s*(\w+)\s*<tool_call>\s*(\{.*\})", text, re.DOTALL)
    if match:
        fn_name = match.group(1)
        try:
            args = json.loads(match.group(2))
            calls.append(ToolCallOut(
                id=f"call_{uuid.uuid4().hex[:12]}",
                function=FunctionDef(
                    name=fn_name,
                    arguments=json.dumps(args),
                ),
            ))
        except json.JSONDecodeError:
            pass

    if calls:
        return calls

    # Fallback: bare <tool_call> with JSON but no closing tag
    match = re.search(r"<tool_call>\s*(\{.*\})", text, re.DOTALL)
    if match:
        try:
            d = json.loads(match.group(1))
            calls.append(ToolCallOut(
                id=f"call_{uuid.uuid4().hex[:12]}",
                function=FunctionDef(
                    name=d.get("name", ""),
                    arguments=json.dumps(d.get("arguments", {})),
                ),
            ))
        except json.JSONDecodeError:
            pass

    return calls


def _strip_tags(text: str) -> str:
    """Remove <think> and <tool_call> blocks to get visible response text."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.DOTALL)
    text = re.sub(r"<tool_call>.*", "", text, flags=re.DOTALL)
    return text.strip()


@app.on_event("startup")
async def startup():
    _load_model()


@app.get("/v1/models")
async def list_models():
    return {"data": [{"id": "qwen3-4b-scheduling", "object": "model"}]}


def _build_prompt_and_inputs(request: ChatCompletionRequest):
    """Shared prompt construction for both streaming and non-streaming paths."""
    messages = _convert_messages(request.messages)
    tools = _convert_tools(request.tools)

    template_kwargs = {
        "tokenize": False,
        "add_generation_prompt": True,
        "enable_thinking": False,
    }
    if tools:
        template_kwargs["tools"] = tools

    prompt = _tokenizer.apply_chat_template(messages, **template_kwargs)
    inputs = _tokenizer(prompt, return_tensors="pt").to(_model.device)
    return inputs


def _generate_non_streaming(request: ChatCompletionRequest):
    inputs = _build_prompt_and_inputs(request)
    with torch.no_grad():
        out = _model.generate(
            **inputs,
            max_new_tokens=min(request.max_tokens, 400),
            temperature=max(request.temperature, 0.01),
            top_p=request.top_p,
            do_sample=True,
            repetition_penalty=1.1,
        )
    raw = _tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    del inputs, out
    torch.cuda.empty_cache()
    return raw


def _sse_chunk(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"


async def _stream_response(request: ChatCompletionRequest):
    """Generate tokens via TextIteratorStreamer and yield SSE chunks."""
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    inputs = _build_prompt_and_inputs(request)

    streamer = TextIteratorStreamer(
        _tokenizer, skip_prompt=True, skip_special_tokens=True
    )

    gen_kwargs = dict(
        **inputs,
        max_new_tokens=min(request.max_tokens, 400),
        temperature=max(request.temperature, 0.01),
        top_p=request.top_p,
        do_sample=True,
        repetition_penalty=1.1,
        streamer=streamer,
    )
    thread = threading.Thread(target=lambda: _model.generate(**gen_kwargs))
    thread.start()

    accumulated = ""
    tool_call_detected = False

    for token_text in streamer:
        accumulated += token_text

        if "<tool_call>" in accumulated and not tool_call_detected:
            tool_call_detected = True

        if tool_call_detected:
            continue

        chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": request.model,
            "choices": [{
                "index": 0,
                "delta": {"content": token_text},
                "finish_reason": None,
            }],
        }
        yield _sse_chunk(chunk)

    thread.join()
    del inputs
    torch.cuda.empty_cache()

    if tool_call_detected:
        tool_calls = _parse_tool_calls(accumulated)
        if tool_calls:
            tc_data = []
            for i, tc in enumerate(tool_calls):
                tc_data.append({
                    "index": i,
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                })
            chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": request.model,
                "choices": [{
                    "index": 0,
                    "delta": {"tool_calls": tc_data},
                    "finish_reason": None,
                }],
            }
            yield _sse_chunk(chunk)

    finish = "tool_calls" if tool_call_detected else "stop"
    final_chunk = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": request.model,
        "choices": [{
            "index": 0,
            "delta": {},
            "finish_reason": finish,
        }],
    }
    yield _sse_chunk(final_chunk)
    yield "data: [DONE]\n\n"


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    if _model is None or _tokenizer is None:
        return JSONResponse(status_code=503, content={"error": "Model not loaded yet"})

    if request.stream:
        return StreamingResponse(
            _stream_response(request),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    raw = _generate_non_streaming(request)
    tool_calls = _parse_tool_calls(raw)
    visible = _strip_tags(raw)

    msg = MessageOut(
        content=visible if visible else None,
        tool_calls=tool_calls if tool_calls else None,
    )

    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
        created=int(time.time()),
        model=request.model,
        choices=[Choice(
            message=msg,
            finish_reason="tool_calls" if tool_calls else "stop",
        )],
        usage=Usage(),
    )


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=SERVER_PORT)
