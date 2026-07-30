# Data Analyst Telegram Bot

An LLM agent (Gemini) that answers data-analysis questions sent via Telegram
and replies with a single JSON object.

## Environment variables required

- `BOT_TOKEN` - Telegram bot token from @BotFather
- `GEMINI_API_KEY` - Google AI Studio API key
- `BASE_URL` - the public URL of this deployed service (e.g. Render URL)
- `MODEL_NAME` - (optional) defaults to `gemini-3.6-flash`

## Run locally

```bash
pip install -r requirements.txt
set BOT_TOKEN=your_token_here
set GEMINI_API_KEY=your_key_here
set BASE_URL=http://localhost:8000
python bot.py
```

## Deploy on Render

1. Push this repo to GitHub (public).
2. Create a new Web Service on Render, connect the repo.
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn bot:app --host 0.0.0.0 --port $PORT`
5. Add environment variables (BOT_TOKEN, GEMINI_API_KEY, BASE_URL, MODEL_NAME).
6. Deploy. Verify:
   - `curl https://<your-service>.onrender.com/health`
   - `wget https://<your-service>.onrender.com/run.jsonl`
