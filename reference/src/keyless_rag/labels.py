"""Load the pinned labels from labels.toml."""

from __future__ import annotations

import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict


class LabelSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    slug: str
    brand: str
    generic: str
    set_id: str
    version: int
    has_boxed_warning: bool


def load_labels(path: Path) -> list[LabelSpec]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    labels = [LabelSpec.model_validate(item) for item in data.get("label", [])]
    slugs = [label.slug for label in labels]
    if len(set(slugs)) != len(slugs):
        raise ValueError(f"duplicate slugs in {path}: {slugs}")
    return labels
