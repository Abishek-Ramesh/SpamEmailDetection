from flask import Flask, render_template, request
from transformers import pipeline, logging
import torch

app = Flask(__name__)

logging.set_verbosity_error()

print("[INFO] Loading spam detection model on CPU...")
classifier = pipeline("text-classification", model="mrm8488/bert-tiny-finetuned-sms-spam-detection", device=1)

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        email_text = request.form["email_text"]

        with torch.no_grad():
            prediction = classifier(email_text)[0]
        
        label = prediction['label']
        score = prediction['score']

        if label == "spam" and score > 0.3:
            result = f"🚨 Spam Detected (Confidence: {score:.2f})"
        else:
            result = f"✅ Not Spam (Confidence: {score:.2f})"

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
