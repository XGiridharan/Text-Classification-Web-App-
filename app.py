import os
import pickle
import threading
import webbrowser
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Base directory for models
MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')

# Load Spam Models
with open(os.path.join(MODELS_DIR, 'spam_model.pkl'), 'rb') as f:
    spam_model = pickle.load(f)
with open(os.path.join(MODELS_DIR, 'spam_vectorizer.pkl'), 'rb') as f:
    spam_vectorizer = pickle.load(f)

# Load Sentiment Models
with open(os.path.join(MODELS_DIR, 'sentiment_model.pkl'), 'rb') as f:
    sentiment_model = pickle.load(f)
with open(os.path.join(MODELS_DIR, 'sentiment_vectorizer.pkl'), 'rb') as f:
    sentiment_vectorizer = pickle.load(f)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    
    if not data or 'text' not in data or 'model_type' not in data:
        return jsonify({'error': 'Missing text or model_type parameter'}), 400
        
    text = data['text'].strip()
    model_type = data['model_type']
    
    if not text:
        return jsonify({'error': 'Please provide text to classify'}), 400
        
    try:
        if model_type == 'spam':
            vectorizer = spam_vectorizer
            model = spam_model
        elif model_type == 'sentiment':
            vectorizer = sentiment_vectorizer
            model = sentiment_model
        else:
            return jsonify({'error': 'Invalid model type selected'}), 400

        # Transform text
        features = vectorizer.transform([text])
        
        # Predict
        prediction = model.predict(features)[0]
        
        # Get probability (confidence score)
        # We take the max probability which corresponds to the predicted class
        probs = model.predict_proba(features)[0]
        confidence = max(probs) * 100
        
        # Format the result nicely
        result = {
            'text': text,
            'prediction': prediction,
            'confidence': round(confidence, 2),
            'model_type': model_type
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def open_browser():
    webbrowser.open_new("http://127.0.0.1:5001/")

if __name__ == '__main__':
    if os.environ.get("WERKZEUG_RUN_MAIN") != "true":
        threading.Timer(1.25, open_browser).start()
    app.run(debug=True, port=5001)
