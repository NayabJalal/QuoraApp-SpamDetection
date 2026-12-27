import pytest
from unittest.mock import patch

@pytest.mark.parametrize(
    "payload",
    [
        {"message": ""},
        {"message": "     "},
        {"message": "A" * 5001},
        {},
        {"message": 12345}
    ]
)
def test_batch_predict_invalid_input(client, payload):
    response = client.post(
        "/predict/batch",
        json=payload
    )

    assert response.status_code == 422

def test_predict_empty_message_error(client):
    response = client.post(
        "/predict",
        json={"message": ""}
    )

    assert response.status_code == 422

    error = response.json()["detail"][0]

    assert error["type"] == "string_too_short"
    assert error["loc"] == ["body", "message"]
    assert error["input"] == ""
    assert error["ctx"]["min_length"] == 1

def test_batch_prediction_internal_error(client):
    with patch(
        "src.api.main.predict_multiple",
        side_effect=RuntimeError("Batch model crashed")
    ):
        response = client.post(
            "/predict/batch",
            json={
                "messages": [
                    "Hello",
                    "Congratulations! You won a prize"
                ]
            }
        )

    assert response.status_code == 500

    assert response.json() == {
    "detail": "An unexpected server error occurred."
    }

# def test_global_exception_handler(client):
#     response = client.get("/test-global-error")

#     assert response.status_code == 500

#     assert response.json() == {
#         "detail": "An unexpected server error occurred."
#     }