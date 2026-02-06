from flask import Flask, render_template, request, jsonify
from shahzaibgpt import get_response  
import os  # needed for Render PORT

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html")  

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    message = data.get("message", "")
    reply = get_response(message)
    return jsonify({"reply": reply})

if __name__ == "__main__":
    # This works on Render automatically
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
