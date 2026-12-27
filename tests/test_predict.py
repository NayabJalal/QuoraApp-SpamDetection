from fastapi.testclient import TestClient
from unittest.mock import patch

from src.api.main import app
client = TestClient(app)

def test_predict_spam(client):
    with patch("src.api.main.predict_spam") as mock_predict:
        mock_predict.return_value = {
            "prediction": "SPAM",
            "decision_score": 0.85
        }
        response = client.post(
            "/predict",
            json={"message": "Congratulations! You won a prize"}
        )

        assert response.status_code == 200

        assert response.json() == {
            "prediction": "SPAM",
            "decision_score": 0.85
        }

        mock_predict.assert_called_once_with(
            "Congratulations! You won a prize"
        )