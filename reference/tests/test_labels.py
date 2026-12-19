from keyless_rag.labels import load_labels
from keyless_rag.settings import Settings


def test_the_five_pinned_labels() -> None:
    labels = load_labels(Settings().labels_file)
    assert [label.slug for label in labels] == [
        "eliquis",
        "xarelto",
        "ozempic",
        "jardiance",
        "biktarvy",
    ]
    boxed = {label.slug: label.has_boxed_warning for label in labels}
    assert boxed == {
        "eliquis": True,
        "xarelto": True,
        "ozempic": True,
        "jardiance": False,
        "biktarvy": True,
    }
    assert all(label.version > 0 for label in labels)
