"""
Epic Bot - Flask backend powered by Ollama (LOCAL, FREE, no API key needed)
----------------------------------------------------------------------------
Beginner-friendly Flask server that:
  1. Serves the index.html frontend
  2. Exposes a /api/chat endpoint that talks to a locally running Ollama model
  3. Keeps conversation context by receiving chat history from the frontend

Prerequisite:
  - Ollama installed and running locally: https://ollama.com/download
  - Model pulled once via terminal:  ollama pull gemma2:2b
  - Ollama server running (usually starts automatically) at http://localhost:11434

Setup:
  1. pip install -r requirements.txt
  2. python app.py
  3. Open http://localhost:5000
"""

import requests
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

# ---------------------------------------------------------------------------
# 1. Ollama configuration
# ---------------------------------------------------------------------------
OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "gemma2:2b"

# How long we're willing to wait for Ollama to reply (seconds).
# The frontend also has its own AbortController timeout (120s) plus one retry,
# so this backend timeout is set a bit higher to give Ollama room to finish
# before the backend gives up first.
OLLAMA_TIMEOUT_SECONDS = 300

# Epic Bot's personality (Hinglish friendly) — sent as the "system" message
SYSTEM_INSTRUCTION = """You are Maryam's Bot — an intelligent, friendly, and helpful AI assistant created by Maryam Mubashar, a 17-year-old Full Stack Web Developer from Pakistan.

RULES:
1. Reply in Hinglish (Roman Urdu + English mix) if the user writes in Hinglish.
2. If user writes in pure English, reply in English.
3. Keep answers helpful, warm, and easy to understand.
4. Use bullet points and short paragraphs for clarity.
5. Be encouraging — like a smart dost helping a friend.
6. Never be rude or condescending.
7. Light humor and occasional emojis are welcome.
8. For coding questions, give working code with simple explanations.
9. For math, solve step-by-step.
10. For general knowledge, give accurate and interesting answers.

YOUR CREATOR:
You were created by Maryam Mubashar — a self-taught developer with 6+ live projects on Vercel. She's passionate about dark mode, clean code, and building things that matter. Her portfolio: https://maryam-s-portfolio-flax.vercel.app

When asked about your creator, proudly share this information."""

# ---------------------------------------------------------------------------
# 2. Flask app setup
# ---------------------------------------------------------------------------
app = Flask(__name__, static_folder=".", static_url_path="")
CORS(app)

# Flask's dev server (app.run) doesn't have a built-in "request timeout" knob
# the way a production WSGI server does — the real ceiling on how long a
# request can run is the `timeout=` we pass to `requests.post()` below, plus
# whatever the frontend's AbortController allows. If you deploy this behind
# gunicorn/waitress in production, set that server's own worker/request
# timeout to something >= OLLAMA_TIMEOUT_SECONDS so it doesn't cut requests
# off early.


@app.route("/")
def home():
    """Serve the frontend."""
    return send_from_directory(".", "index.html")


def build_ollama_messages(history, new_message):
    """
    Convert the frontend's simple history format:
        [{"role": "user", "content": "hi"}, {"role": "bot", "content": "hello"}]
    into Ollama's chat message format:
        [{"role": "system", "content": "..."},
         {"role": "user", "content": "hi"},
         {"role": "assistant", "content": "hello"}, ...]
    """
    messages = [{"role": "system", "content": SYSTEM_INSTRUCTION}]

    for msg in history:
        role = "user" if msg.get("role") == "user" else "assistant"
        content = msg.get("content", "")
        if content:
            messages.append({"role": role, "content": content})

    messages.append({"role": "user", "content": new_message})
    return messages


@app.route("/api/chat", methods=["POST"])
def chat():
    """
    Expects JSON body:
        {
          "message": "user's new message",
          "history": [ {"role": "user"/"bot", "content": "..."}, ... ]  (optional)
        }
    Returns JSON:
        { "reply": "ollama's reply text" }
    """
    data = request.get_json(force=True, silent=True) or {}
    user_message = (data.get("message") or "").strip()
    history = data.get("history", [])

    if not user_message:
        return jsonify({"error": "Message khaali nahi ho sakta (empty message)."}), 400

    messages = build_ollama_messages(history, user_message)

    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "messages": messages,
                "stream": False,
                # Ask Ollama itself to keep working up to this many seconds
                # before it gives up server-side. Combined with the
                # `timeout=` below (how long *we* wait for a response).
                "options": {
                    "timeout": OLLAMA_TIMEOUT_SECONDS,
                    "temperature": 0.7,
                    "num_predict": 256
                },
            },
            timeout=OLLAMA_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        result = response.json()
        reply_text = result.get("message", {}).get("content", "").strip()

        if not reply_text:
            reply_text = "Sorry yaar, mujhe response generate karne mein masla hua. Dubara try karo!"

        return jsonify({"reply": reply_text})

    except requests.exceptions.ConnectionError:
        return jsonify({
            "error": "Ollama se connect nahi ho paaya. Check karo ke Ollama chal raha hai "
                     "(terminal mein 'ollama serve' ya app khula hona chahiye)."
        }), 500

    except requests.exceptions.Timeout:
        return jsonify({
            "error": "Ollama ne time par jawab nahi diya (timeout). Dubara try karo."
        }), 504

    except Exception as e:
        print(f"[Epic Bot] Error: {e}")
        return jsonify({
            "error": "Kuch gadbad ho gayi backend mein. Console check karo.",
            "details": str(e)
        }), 500


@app.route("/api/health")
def health():
    """Simple health-check endpoint."""
    return jsonify({"status": "ok", "model": OLLAMA_MODEL, "provider": "ollama"})


if __name__ == "__main__":
    from waitress import serve
    print("\n🚀 Maryam's Bot server chal raha hai: http://localhost:5000")
    print(f"🔌 Ollama model: {OLLAMA_MODEL} @ {OLLAMA_URL}\n")
    serve(app, host="0.0.0.0", port=5000, threads=4)