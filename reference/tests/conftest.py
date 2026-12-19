from pathlib import Path

import pytest

from keyless_rag.labels import LabelSpec
from keyless_rag.settings import Settings
from tests.fakes import DIMENSIONS

FIXTURES = Path(__file__).parent / "fixtures"

# The synthetic Examplol label: real SPL structure, made-up drug and text.
EXAMPLOL = LabelSpec(
    slug="examplol",
    brand="Examplol",
    generic="examplolban",
    set_id="0f0e0d0c-0b0a-4909-8807-060504030201",
    version=27,
    has_boxed_warning=True,
)


@pytest.fixture
def examplol_xml() -> bytes:
    return (FIXTURES / "spl" / "examplol.xml").read_bytes()


@pytest.fixture
def settings() -> Settings:
    return Settings(
        vector_store="memory",
        embed_model="fake-embed",
        embed_dimensions=DIMENSIONS,
        embed_batch_size=3,
    )
