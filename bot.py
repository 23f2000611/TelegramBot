import os
import json
import time
import threading
import traceback
import contextlib
import io
from datetime import datetime, timezone

import requests
from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
import uvicorn

import google.generativeai as genai

# ---------------------------------------------------------------------------
# Config (from environment variables)
# ---------------------------------------------------------------------------
BOT_TOKEN = os.environ["BOT_TOKEN"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
BASE_URL = os.environ.get("BASE_URL", "http://localhost:8000")

# Primary model first, then fallbacks tried in order if the primary is
# rate-limited or errors out. Each Gemini model has its own separate quota
# on the same API key, so falling back to a different model works around a
# 429 on the primary without needing a second API provider.
MODEL_FALLBACK_CHAIN = [
    os.environ.get("MODEL_NAME", "gemini-3.6-flash"),
    os.environ.get("MODEL_NAME_FALLBACK_1", "gemini-2.5-flash"),
    os.environ.get("MODEL_NAME_FALLBACK_2", "gemini-flash-lite-latest"),
]

TELEGRAM_API = f"https://api.telegram.org/bot{BOT_TOKEN}"

genai.configure(api_key=GEMINI_API_KEY)

# ---------------------------------------------------------------------------
# Logging (JSONL, served publicly at /run.jsonl)
# ---------------------------------------------------------------------------
LOG_PATH = "run.jsonl"
log_lock = threading.Lock()


def log_event(event: dict):
    event["timestamp"] = datetime.now(timezone.utc).isoformat()
    with log_lock:
        with open(LOG_PATH, "a") as f:
            f.write(json.dumps(event) + "\n")


# ---------------------------------------------------------------------------
# The run_python tool - executed server-side, output captured
# ---------------------------------------------------------------------------
def run_python(code: str) -> str:
    """Execute python code and return captured stdout (or error trace)."""
    stdout = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout):
            exec_globals = {}
            exec(code, exec_globals)
        output = stdout.getvalue()
    except Exception:
        output = stdout.getvalue() + "\n" + traceback.format_exc()
    # cap output length
    if len(output) > 8000:
        output = output[-8000:]
    return output


TOOL_DECLARATION = {
    "function_declarations": [
        {
            "name": "run_python",
            "description": (
                "Execute Python code on the server and return its stdout. "
                "Use this to download datasets (requests), parse them "
                "(pandas/openpyxl/BeautifulSoup), and compute the answer. "
                "Always print() the final result you need to see."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python code to execute.",
                    }
                },
                "required": ["code"],
            },
        }
    ]
}

SYSTEM_PROMPT = """You are a data-analysis agent replying to Telegram messages.

Rules:
1. Answer the LATEST user message. Earlier messages in this chat are context
   for multi-turn questions.
2. Use the run_python tool to fetch and compute real answers - never guess a
   number you could compute. For well-known published statistics where a
   fetch is impractical or fails, you may answer from your own knowledge.
3. Your FINAL reply (once you are done using tools) must be ONLY a single
   JSON object and nothing else - no prose, no markdown code fences, no
   "Here is the answer:". Example shape:
   {"answer": <answer in the exact shape requested>, "log_url": "PLACEHOLDER"}
4. Match the "answer" shape EXACTLY as the question specifies (keys, nesting,
   string vs number). Never add extra keys beyond what's asked plus log_url.
5. If a message is only a setup message in a multi-turn sequence (e.g. "I'll
   send data next"), still reply with a short JSON acknowledgement in the
   same {"answer": ..., "log_url": "PLACEHOLDER"} shape - never leave a
   message unanswered.
6. Always include "log_url": "PLACEHOLDER" in your final JSON - the server
   will replace it with the real URL automatically.
"""

MAX_STEPS = 10
WALL_CLOCK_BUDGET_SECONDS = 210  # leaves margin under the 300s grader timeout


def extract_json(text: str) -> dict:
    """Strip fences/prose and find the first balanced {...} JSON object."""
    text = text.strip()
    # strip common code fences
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    start = text.find("{")
    if start == -1:
        return {"answer": text.strip()}
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                candidate = text[start : i + 1]
                try:
                    parsed = json.loads(candidate)
                    if "answer" not in parsed:
                        parsed = {"answer": parsed}
                    return parsed
                except Exception:
                    break
    return {"answer": text.strip()}


# ---------------------------------------------------------------------------
# Per-chat conversation history
# ---------------------------------------------------------------------------
chat_histories: dict[int, list] = {}
history_lock = threading.Lock()

MAX_TURNS_KEPT = 20


def get_history(chat_id: int) -> list:
    with history_lock:
        return list(chat_histories.get(chat_id, []))


def append_history(chat_id: int, role: str, text: str):
    with history_lock:
        hist = chat_histories.setdefault(chat_id, [])
        hist.append({"role": role, "parts": [text]})
        if len(hist) > MAX_TURNS_KEPT:
            del hist[0 : len(hist) - MAX_TURNS_KEPT]


# ---------------------------------------------------------------------------
# Agent loop: send to Gemini, handle tool calls, return final JSON string
# ---------------------------------------------------------------------------
def is_rate_limit_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return "429" in text or "rate limit" in text or "resource_exhausted" in text or "quota" in text


def run_agent_with_model(chat_id: int, user_message: str, question_log: dict, model_name: str, deadline: float):
    """Run the tool-use loop against a single model. Raises on rate-limit
    errors so the caller can fall back to the next model in the chain."""
    model = genai.GenerativeModel(
        model_name=model_name,
        system_instruction=SYSTEM_PROMPT,
        tools=[TOOL_DECLARATION],
    )

    history = get_history(chat_id)
    chat = model.start_chat(history=history)

    final_text = None
    message_to_send = user_message

    for step in range(MAX_STEPS):
        time_left = deadline - time.time()
        if time_left <= 0:
            resp = model.generate_content(
                f"{SYSTEM_PROMPT}\n\nTime is up. Answer NOW with only "
                f"the JSON object, your best guess if unsure.\n\n"
                f"Question: {user_message}"
            )
            final_text = resp.text
            break

        response = chat.send_message(message_to_send)

        function_call = None
        for part in response.candidates[0].content.parts:
            if hasattr(part, "function_call") and part.function_call and part.function_call.name:
                function_call = part.function_call
                break

        if function_call is not None and function_call.name == "run_python":
            code = function_call.args.get("code", "")
            output = run_python(code)
            question_log.setdefault("tool_calls", []).append(
                {"step": step, "model": model_name, "code": code, "output": output}
            )
            message_to_send = genai.protos.Content(
                parts=[
                    genai.protos.Part(
                        function_response=genai.protos.FunctionResponse(
                            name="run_python",
                            response={"output": output},
                        )
                    )
                ]
            )
            continue
        else:
            final_text = response.text
            break

    if final_text is None:
        final_text = json.dumps({"answer": "internal error", "log_url": "PLACEHOLDER"})

    return final_text


def run_agent(chat_id: int, user_message: str, question_log: dict) -> dict:
    deadline = time.time() + WALL_CLOCK_BUDGET_SECONDS
    final_text = None
    question_log["model_attempts"] = []

    for model_name in MODEL_FALLBACK_CHAIN:
        if time.time() >= deadline:
            break
        try:
            final_text = run_agent_with_model(chat_id, user_message, question_log, model_name, deadline)
            question_log["model_attempts"].append({"model": model_name, "status": "success"})
            question_log["model_used"] = model_name
            break
        except Exception as e:
            rate_limited = is_rate_limit_error(e)
            question_log["model_attempts"].append(
                {
                    "model": model_name,
                    "status": "rate_limited" if rate_limited else "error",
                    "error": str(e),
                }
            )
            # brief backoff before trying the next model / retrying
            time.sleep(2)
            continue

    if final_text is None:
        final_text = json.dumps({"answer": "internal error", "log_url": "PLACEHOLDER"})

    append_history(chat_id, "user", user_message)
    append_history(chat_id, "model", final_text)

    return extract_json(final_text)


# ---------------------------------------------------------------------------
# Telegram helpers
# ---------------------------------------------------------------------------
def send_message(chat_id: int, text: str):
    requests.post(
        f"{TELEGRAM_API}/sendMessage",
        json={"chat_id": chat_id, "text": text},
        timeout=30,
    )


def handle_update(update: dict):
    message = update.get("message")
    if not message or "text" not in message:
        return

    chat_id = message["chat"]["id"]
    user_text = message["text"]

    question_log = {"chat_id": chat_id, "question": user_text, "tool_calls": []}

    try:
        result = run_agent(chat_id, user_text, question_log)
    except Exception:
        question_log["error"] = traceback.format_exc()
        result = {"answer": "internal error", "log_url": "PLACEHOLDER"}

    result["log_url"] = f"{BASE_URL}/run.jsonl"
    question_log["final_reply"] = result

    reply_text = json.dumps(result, ensure_ascii=False)
    try:
        send_message(chat_id, reply_text)
        question_log["sent"] = True
    except Exception:
        question_log["sent"] = False
        question_log["send_error"] = traceback.format_exc()

    log_event(question_log)


# ---------------------------------------------------------------------------
# Long-polling loop (background thread)
# ---------------------------------------------------------------------------
def polling_loop():
    offset = None
    while True:
        try:
            params = {"timeout": 30}
            if offset is not None:
                params["offset"] = offset
            resp = requests.get(f"{TELEGRAM_API}/getUpdates", params=params, timeout=40)
            data = resp.json()
            for update in data.get("result", []):
                offset = update["update_id"] + 1
                threading.Thread(target=handle_update, args=(update,), daemon=True).start()
        except Exception:
            log_event({"error": "polling_loop_exception", "trace": traceback.format_exc()})
            time.sleep(5)


# ---------------------------------------------------------------------------
# Keep-alive self-ping (for free hosts that idle out)
# ---------------------------------------------------------------------------
def keep_alive_loop():
    while True:
        time.sleep(600)  # every 10 minutes
        try:
            requests.get(f"{BASE_URL}/health", timeout=20)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI()


@app.get("/health")
def health():
    return {"ok": True, "time": datetime.now(timezone.utc).isoformat()}


@app.get("/run.jsonl", response_class=PlainTextResponse)
def get_log():
    if not os.path.exists(LOG_PATH):
        return ""
    with open(LOG_PATH, "r") as f:
        return f.read()


@app.on_event("startup")
def startup():
    threading.Thread(target=polling_loop, daemon=True).start()
    threading.Thread(target=keep_alive_loop, daemon=True).start()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
