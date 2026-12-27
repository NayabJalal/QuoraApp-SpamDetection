from unittest.mock import patch
from fastapi.testclient import TestClient

from src.api.main import app
from src.api.predictor import MODEL_DIR


def test_model_artifacts_loaded():
    with patch(
        "src.api.predictor.joblib.load",
        return_value=object()
    ) as mock_load:

        with TestClient(app):
            assert mock_load.call_count == 3

            loaded_paths = [
                call.args[0]
                for call in mock_load.call_args_list
            ]

            assert loaded_paths == [
                MODEL_DIR / "quora_spam_model.joblib",
                MODEL_DIR / "word_tfidf_vectorizer.joblib",
                MODEL_DIR / "char_tfidf_vectorizer.joblib"
            ]