"""SPL parsing and chunking on the synthetic Examplol label."""

import pytest

from keyless_rag.parse.chunk import chunk_label, estimate_tokens, split_blocks
from keyless_rag.parse.spl import SectionKind, SplError, parse_spl


def test_header_fields(examplol_xml: bytes) -> None:
    label = parse_spl(examplol_xml)
    assert str(label.set_id) == "0f0e0d0c-0b0a-4909-8807-060504030201"
    assert label.version == 27
    assert label.effective_date.isoformat() == "2026-02-12"


def test_boxed_warning_is_its_own_section(examplol_xml: bytes) -> None:
    (boxed,) = parse_spl(examplol_xml).boxed_warnings
    assert boxed.loinc_code == "34066-1"
    assert boxed.title.startswith("WARNING: (A) PREMATURE DISCONTINUATION")
    assert "Spinal/epidural hematoma" in boxed.text


def test_highlights_of_the_boxed_warning_count_as_boxed(examplol_xml: bytes) -> None:
    label = parse_spl(examplol_xml)
    highlights = [s for s in label.sections if s.kind is SectionKind.HIGHLIGHTS]
    boxed_highlights = [h for h in highlights if h.is_boxed_warning]
    assert len(boxed_highlights) == 1
    assert len(label.boxed_warnings) == 1  # the excerpt isn't a second boxed warning


def test_subsections_found_from_the_tree(examplol_xml: bytes) -> None:
    label = parse_spl(examplol_xml)
    bleeding = label.by_number("5.1")
    assert bleeding.title == "Bleeding Risk"
    assert bleeding.path == ("5 WARNINGS AND PRECAUTIONS", "5.1 Bleeding Risk")


def test_product_data_section_is_skipped(examplol_xml: bytes) -> None:
    assert all(s.loinc_code != "48780-1" for s in parse_spl(examplol_xml).sections)


def test_tables_render_as_text(examplol_xml: bytes) -> None:
    text = parse_spl(examplol_xml).by_number("2.1").text
    assert (
        "| Pretend thrombosis | 10 mg twice daily for 7 days, then 5 mg twice daily |"
        in text
    )


def test_not_an_spl_document() -> None:
    with pytest.raises(SplError):
        parse_spl(b"<html><body>Not found</body></html>")


def test_chunks_carry_a_drug_and_section_header(examplol_xml: bytes) -> None:
    label = parse_spl(examplol_xml)
    chunks = chunk_label(
        label, slug="examplol", brand="Examplol", generic="examplolban"
    )
    bleeding = next(c for c in chunks if c.section_number == "5.1")
    assert bleeding.header == (
        "Examplol (examplolban) > 5 WARNINGS AND PRECAUTIONS > 5.1 Bleeding Risk"
    )
    assert bleeding.text.startswith(bleeding.header + "\n\n")
    assert bleeding.id.startswith("0f0e0d0c-0b0a-4909-8807-060504030201:27:")
    assert any(c.is_boxed for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)


def test_long_sections_split_on_blocks_but_a_table_never_splits() -> None:
    table = "\n".join(f"| row {i} | {'x' * 60} |" for i in range(80))
    text = "\n\n".join(["intro " * 50, table, "outro " * 50])
    parts = split_blocks(text, max_tokens=200)
    assert len(parts) == 3
    assert table in parts
    assert estimate_tokens(table) > 200


ONE_SECTION = """<?xml version="1.0" encoding="UTF-8"?>
<document xmlns="urn:hl7-org:v3">
  <id root="11111111-2222-4333-8444-555555555555"/>
  <title>Test</title>
  <effectiveTime value="20260101"/>
  <setId root="0f0e0d0c-0b0a-4909-8807-060504030201"/>
  <versionNumber value="1"/>
  <component><structuredBody><component>
    <section>
      <id root="b0000000-0000-4000-8000-000000000001"/>
      <code code="42231-1" codeSystem="2.16.840.1.113883.6.1"/>
      <text>
        <paragraph>Advise patients
          of the following:</paragraph>
        <list>
          <item>\u2022
            Not to stop without talking to their physician
            <content>[see Warnings (5.1)]</content>.</item>
        </list>
      </text>
    </section>
  </component></structuredBody></component>
</document>""".encode()


def test_source_line_breaks_and_typed_bullets_are_cleaned() -> None:
    (section,) = parse_spl(ONE_SECTION).sections
    assert section.text == (
        "Advise patients of the following:\n\n"
        "- Not to stop without talking to their physician [see Warnings (5.1)]."
    )


def test_an_untitled_section_is_named_from_its_loinc_code() -> None:
    (section,) = parse_spl(ONE_SECTION).sections
    assert section.path == ("Medication Guide",)
