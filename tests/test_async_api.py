import pytest
from httpx import ASGITransport, AsyncClient
from src.api.main import app

@pytest.mark.anyio
async def test_live_async():

    #connect fastAPI to HTTPX
    transport = ASGITransport(app=app)

    #Async HTTP client
    async with AsyncClient(
        transport=transport,
        base_url="http://test"
    ) as client:
        
        #asyn GET to /live
        response = await client.get("/live")

        #Verify
        assert response.status_code == 200

        assert response.json() == {
            "status": "alive"
        }

@pytest.fixture
def anyio_backend(): #ANYIO can support multiple async backends
    return "asyncio"
