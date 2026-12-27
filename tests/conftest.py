import pytest
from unittest.mock import patch
from fastapi.testclient import TestClient

from src.api.main import app


@pytest.fixture
def client():
    with patch(
        "src.api.predictor.joblib.load",
        return_value=object()
    ):
        with TestClient(app, raise_server_exceptions=False) as test_client:
            yield test_client
