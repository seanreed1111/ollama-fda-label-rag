import io
import zipfile

import httpx2
import pytest

from keyless_rag.dailymed import DailyMedClient, DailyMedError, xml_from_zip


def label_zip(xml: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("abc123.xml", xml)
        archive.writestr("image.jpg", b"\xff\xd8")
    return buffer.getvalue()


async def test_downloads_the_pinned_version_from_the_archive(
    examplol_xml: bytes,
) -> None:
    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(200, content=label_zip(examplol_xml))

    async with DailyMedClient(
        "https://dailymed.example/dailymed", transport=httpx2.MockTransport(handler)
    ) as client:
        xml = await client.fetch_label_xml("0f0e0d0c-0b0a-4909-8807-060504030201", 27)

    assert xml == examplol_xml
    (request,) = seen
    assert request.url.path == "/dailymed/getFile.cfm"
    assert dict(request.url.params) == {
        "type": "zip",
        "setid": "0f0e0d0c-0b0a-4909-8807-060504030201",
        "version": "27",
    }
    assert "ollama-fda-label-rag" in request.headers["user-agent"]


async def test_retries_a_server_error_then_succeeds(examplol_xml: bytes) -> None:
    responses = [
        httpx2.Response(503),
        httpx2.Response(200, content=label_zip(examplol_xml)),
    ]

    async with DailyMedClient(
        "https://dailymed.example/dailymed",
        transport=httpx2.MockTransport(lambda _: responses.pop(0)),
    ) as client:
        assert await client.fetch_label_xml("x", 1) == examplol_xml


async def test_a_missing_label_fails_clearly() -> None:
    async with DailyMedClient(
        "https://dailymed.example/dailymed",
        transport=httpx2.MockTransport(lambda _: httpx2.Response(404)),
    ) as client:
        with pytest.raises(DailyMedError, match="HTTP 404"):
            await client.fetch_label_xml("x", 1)


def test_an_html_page_is_not_a_label() -> None:
    with pytest.raises(DailyMedError, match="ZIP"):
        xml_from_zip(b"<html>maintenance</html>")
