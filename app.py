import json
import os
from flask import Flask, Response, render_template, request, stream_with_context
from groq import Groq

app = Flask(__name__)

MODEL_NAME = "openai/gpt-oss-20b"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    messages = data.get("messages", [])

    if not messages:
        user_message = (data.get("message") or "").strip()
        if not user_message:
            return {"error": "Message cannot be empty."}, 400
        messages = [{"role": "user", "content": user_message}]

    api_key = os.environ.get("GROQ_API_KEY","")
    if not api_key:
        return {"error": "GROQ_API_KEY environment variable is not set."}, 500

    client = Groq(api_key=api_key)

    conversation = [
        {"role": "system", "content": "You are a helpful, clear, and friendly assistant."}
    ] + messages

    def generate():
        try:
            stream = client.chat.completions.create(
                model=MODEL_NAME,
                messages=conversation,
                stream=True,
            )
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    payload = json.dumps({"token": chunk.choices[0].delta.content})
                    yield f"data: {payload}\n\n"
        except Exception as exc:
            error_payload = json.dumps({"error": str(exc)})
            yield f"data: {error_payload}\n\n"
        finally:
            yield "data:[DONE]\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)