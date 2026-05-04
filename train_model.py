import os
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# 1. Spam Detection Dataset (Sample)
spam_data = [
    ("Win a $1000 gift card now! Click here to claim.", "spam"),
    ("URGENT! You have won a 1 week FREE membership to our prize.", "spam"),
    ("Claim your free iPhone today, limited offer!", "spam"),
    ("Get cheap loans without any collateral.", "spam"),
    ("Exclusive deal: buy one get two free, act fast!", "spam"),
    ("Congratulations! You've been selected for a cash prize.", "spam"),
    ("Hey, are we still meeting for lunch today?", "not_spam"),
    ("Can you send me the report by 5 PM?", "not_spam"),
    ("I'll be running late to the meeting.", "not_spam"),
    ("Don't forget to buy milk on your way home.", "not_spam"),
    ("Happy birthday! Have a great day ahead.", "not_spam"),
    ("Let's catch up over coffee this weekend.", "not_spam"),
]

# 2. Sentiment Analysis Dataset (Sample)
sentiment_data = [
    ("This product is amazing, I absolutely love it!", "positive"),
    ("Best purchase I've ever made. Highly recommended.", "positive"),
    ("The quality is excellent and the support team is great.", "positive"),
    ("I am so happy with this service, it exceeded my expectations.", "positive"),
    ("A fantastic experience overall, will buy again.", "positive"),
    ("Terrible product, broke after one use.", "negative"),
    ("I hate this, it is a complete waste of money.", "negative"),
    ("The customer service was awful and rude.", "negative"),
    ("Very disappointed with the quality. Do not buy.", "negative"),
    ("This is the worst experience I've ever had.", "negative"),
]

def train_and_save_model(data, model_path, vectorizer_path):
    texts, labels = zip(*data)
    
    # We use a pipeline or separate steps. Here we'll train separately to save both
    # so we can explicitly use the vectorizer in the app.
    vectorizer = TfidfVectorizer(lowercase=True, stop_words='english', max_features=1000)
    X = vectorizer.fit_transform(texts)
    
    model = LogisticRegression()
    model.fit(X, labels)
    
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    
    with open(vectorizer_path, 'wb') as f:
        pickle.dump(vectorizer, f)
        
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    print(f"Saved model to {model_path} and vectorizer to {vectorizer_path}")

if __name__ == "__main__":
    print("Training models...")
    models_dir = os.path.join(os.path.dirname(__file__), 'models')
    
    # Train Spam Model
    train_and_save_model(
        spam_data, 
        os.path.join(models_dir, 'spam_model.pkl'), 
        os.path.join(models_dir, 'spam_vectorizer.pkl')
    )
    
    # Train Sentiment Model
    train_and_save_model(
        sentiment_data, 
        os.path.join(models_dir, 'sentiment_model.pkl'), 
        os.path.join(models_dir, 'sentiment_vectorizer.pkl')
    )
    
    print("Training complete!")
