from flask import Flask, request, jsonify
import os, json
from ml_engine import (train_all, detect_learning_style, predict_performance,
                        adapt_difficulty, optimize_study_time, recommend_topics, SUBJECTS)

app = Flask(__name__)

print("🚀 Initialising LearnAI...")
MODELS = train_all()

@app.route("/")
def index():
    return open(os.path.join(os.path.dirname(__file__), "index.html")).read()

@app.route("/api/subjects")
def get_subjects():
    return jsonify(SUBJECTS)

@app.route("/api/learning-style", methods=["POST"])
def api_learning_style():
    return jsonify(detect_learning_style(MODELS, request.json))

@app.route("/api/performance", methods=["POST"])
def api_performance():
    return jsonify(predict_performance(MODELS, request.json))

@app.route("/api/difficulty", methods=["POST"])
def api_difficulty():
    return jsonify(adapt_difficulty(MODELS, request.json))

@app.route("/api/study-time", methods=["POST"])
def api_study_time():
    return jsonify(optimize_study_time(MODELS, request.json))

@app.route("/api/recommend", methods=["POST"])
def api_recommend():
    data = request.json
    recs = recommend_topics(MODELS, data.get("completed_topics", []), n=6)
    return jsonify(recs)

if __name__ == "__main__":
    app.run(debug=True, port=5001)
