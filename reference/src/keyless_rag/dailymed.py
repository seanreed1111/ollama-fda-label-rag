"""Download a pinned label version from DailyMed. No API key is needed.

DailyMed's web services return only a label's newest version as XML, so pinned versions
come from its archive URL, which serves any version as a ZIP holding the SPL XML (and
images, which are ignored): getFile.cfm?type=zip&setid=...&version=...
"""

from __future__ import annotations

import asyncio
import io
import zipfile
from types import TracebackType
from typing import Self

import httpx2

USER_AGENT = (
    "ollama-fda-label-rag/0.1 (+https://github.com/seanreed1111/ollama-fda-label-rag)"
)
MAX_XML_BYTES = 50 * 1024 * 1024


class DailyMedError(RuntimeError):
    """DailyMed could not give us the label we asked for."""


def xml_from_zip(data: bytes) -> bytes:
    """The one SPL XML document inside a DailyMed label ZIP."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise DailyMedError("DailyMed did not return a ZIP file") from exc
    with archive:
        xml_files = [
            info
            for info in archive.infolist()
            if info.filename.lower().endswith(".xml")
        ]
        if len(xml_files) != 1:
            names = [info.filename for info in xml_files]
            raise DailyMedError(f"expected one XML file in the ZIP, found {names}")
        (info,) = xml_files
        if info.file_size > MAX_XML_BYTES:
            raise DailyMedError(f"{info.filename} is {info.file_size} bytes, too big")
        return archive.read(info)


class DailyMedClient:
    """Async DailyMed client; use as an async context manager."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: float = 120.0,
        retries: int = 3,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        self._retries = retries
        self._http = httpx2.AsyncClient(
            base_url=base_url.rstrip("/") + "/",
            headers={"User-Agent": USER_AGENT},
            timeout=timeout_seconds,
            follow_redirects=True,
            transport=transport,
        )

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self._http.aclose()

    async def fetch_label_xml(self, set_id: str, version: int) -> bytes:
        params = {"type": "zip", "setid": set_id, "version": str(version)}
        for attempt in range(1, self._retries + 1):
            try:
                response = await self._http.get("getFile.cfm", params=params)
                if response.status_code < 500:
                    response.raise_for_status()
                    return xml_from_zip(response.content)
                problem = f"HTTP {response.status_code}"
            except httpx2.TransportError as exc:
                problem = f"{type(exc).__name__}: {exc}"
            except httpx2.HTTPStatusError as exc:
                raise DailyMedError(
                    f"label {set_id} version {version}: HTTP {exc.response.status_code}"
                ) from exc
            if attempt < self._retries:
                await asyncio.sleep(2 ** (attempt - 1))
        raise DailyMedError(
            f"label {set_id} version {version}: gave up after {self._retries} "
            f"tries ({problem})"
        )
