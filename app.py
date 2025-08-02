from flask import Flask, render_template, request, jsonify
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

app = Flask(__name__)

model_name = "cardiffnlp/twitter-roberta-base-sentiment"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)
sent_pipeline = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    user_input = request.form.get('text', '')
    lines = [line.strip() for line in user_input.split('\n') if line.strip()]
    if not lines:
        return render_template('index.html', error="Please enter some text to analyze.")

    try:
        results = sent_pipeline(lines)
    except Exception as e:
        return render_template('index.html', error=f"Error during prediction: {str(e)}")

    sentiment_map = {
        "LABEL_0": "Negative",
        "LABEL_1": "Neutral",
        "LABEL_2": "Positive"
    }

    sentiment_counts = {v: 0 for v in sentiment_map.values()}
    detailed_sentiments = []

    for line, result in zip(lines, results):
        label = sentiment_map.get(result['label'], "Unknown")
        sentiment_counts[label] += 1
        detailed_sentiments.append((line, label))

    total = len(lines)
    sentiment_percentages = {
        sentiment: round((count / total) * 100, 2)
        for sentiment, count in sentiment_counts.items()
    }

    return render_template(
        'index.html',
        user_input=user_input,
        sentiment_summary=sentiment_percentages,
        detailed_sentiments=detailed_sentiments
    )

@app.route('/analyze', methods=['POST'])
def analyze_sentiment():
    data = request.get_json()
    text = data.get('text', '')
    if not text:
        return jsonify({"error": "No text provided."}), 400

    try:
        result = sent_pipeline([text])
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
