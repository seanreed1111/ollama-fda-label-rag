import httpx2

from keyless_rag.api import app


async def test_health_answers_without_a_database() -> None:
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://t") as client:
        response = await client.get("/health")
    assert response.json() == {"status": "ok"}
