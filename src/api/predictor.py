import joblib, re, html
from pathlib import Path
from scipy.sparse import hstack

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models"

model = None
word_vectorizer = None
char_vectorizer = None

def load_model_artifacts():
    global model, word_vectorizer, char_vectorizer

    model = joblib.load(
        MODEL_DIR / "quora_spam_model.joblib"
    )

    word_vectorizer = joblib.load(
        MODEL_DIR / "word_tfidf_vectorizer.joblib"
    )

    char_vectorizer = joblib.load(
        MODEL_DIR / "char_tfidf_vectorizer.joblib"
    )

def clean_text(text):
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(
        r"(https?://\S+|www\.\S+|"
        r"\b[a-zA-Z0-9-]+\.(?:com|org|net|edu|gov|io|co|in)"
        r"(?:/\S*)?)",
        " URL ",
        text,
        flags=re.IGNORECASE
    )
    text = re.sub(r"[\ufeff\u200b\u200c\u200d]", "", text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text

def predict_spam(message):
    #Check that the input is String or not!!
    if not isinstance(message, str):
        raise TypeError("Message must be a string.")
    #Reject Empty Message
    if not message.strip():
        raise ValueError("Message cannot be empty.")
    #Clean the message
    cleaned_message = clean_text(message)
    #Transform it using the word Vectorization
    word_features = word_vectorizer.transform([cleaned_message])
    #Transform it using the Character Vectorization
    char_features = char_vectorizer.transform([cleaned_message])
    #Combine two feature sets
    combined_features = hstack([word_features, char_features])
    #Feature to LinearSVC Model
    prediction = model.predict(combined_features)[0]
    score = model.decision_function(combined_features)[0]
    label = "SPAM" if prediction == 1 else "NOT SPAM"
    return {
        "prediction": label,
        "decision_score": round(float(score), 4)
    }

def predict_multiple(messages):
    if not isinstance(messages, list):
        raise TypeError("Messages must be provided as a list.")

    if not messages:
        raise ValueError("Message list cannot be empty.")

    if not all(isinstance(message, str) for message in messages):
        raise TypeError("Every message must be a string.")

    if not all(message.strip() for message in messages):
        raise ValueError("Messages cannot be empty.")

    cleaned_messages = [clean_text(message) for message in messages]

    word_features = word_vectorizer.transform(cleaned_messages)
    char_features = char_vectorizer.transform(cleaned_messages)

    combined_features = hstack([word_features, char_features])

    predictions = model.predict(combined_features)
    scores = model.decision_function(combined_features)

    results = []

    for prediction, score in zip(predictions, scores):
        results.append({
            "prediction": "SPAM" if prediction == 1 else "NOT SPAM",
            "decision_score": round(float(score), 4)
        })

    return results

def is_Model_Ready():
    return all([
        model is not None,
        word_vectorizer is not None,
        char_vectorizer is not None
    ])