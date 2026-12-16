"""Tests for SAYT storage helper validation and artifact edge cases."""

# pylint: disable=protected-access,too-few-public-methods,missing-function-docstring,no-member

import json
from contextlib import contextmanager

import pytest

from survey_assist_embed_core.sayt import (
    PrefixRetrieverSpec,
    SemanticRetrieverSpec,
    retriever_specs,
    storage,
)
from survey_assist_embed_core.sayt.core import CleanCorpus
from survey_assist_embed_core.sayt.weight_specs import (
    NgramWeightSpec,
    PrefixWeightSpec,
    SemanticWeightSpec,
    WeightSpecs,
    default_weight_specs,
)


@pytest.fixture(name="artifact_manifest_path")
def fixture_artifact_manifest_path(tmp_path):
    """Write an otherwise valid manifest with non-default runtime settings."""
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(
            {
                "artifact_type": "sayt",
                "artifact_version": 2,
                "min_chars": 3,
                "max_suggestions": 5,
                "include_tied_suggestions": False,
                "nec_suggestions_score_scale": 0.5,
                "corpus_file": "corpus.csv",
                "corpus_size": 1,
                "retrievers": [{"type": "prefix", "path": None, "config": {}}],
                "weight_specs": [{"retriever_name": "prefix", "weights": 1.0}],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_prepare_artifact_dir_handles_existing_paths(tmp_path):
    """Reject accidental reuse, then replace existing directories or files."""
    artifact_dir = tmp_path / "artifact"
    artifact_dir.mkdir()
    stale_file = artifact_dir / "stale.txt"
    stale_file.write_text("stale", encoding="utf-8")

    with pytest.raises(FileExistsError, match="Artifact directory already exists"):
        storage.prepare_artifact_dir(artifact_dir)

    result = storage.prepare_artifact_dir(artifact_dir, overwrite=True)

    assert result == artifact_dir
    assert artifact_dir.is_dir()
    assert not stale_file.exists()

    artifact_file = tmp_path / "artifact-file"
    artifact_file.write_text("stale", encoding="utf-8")

    replaced = storage.prepare_artifact_dir(artifact_file, overwrite=True)

    assert replaced == artifact_file
    assert artifact_file.is_dir()


@pytest.mark.parametrize(
    ("metadata_cols", "expected_metadata"),
    [
        (None, {}),
        (["code"], {"Dog": {"code": "01123"}}),
        (["source"], {"Dog": {"source": "test"}}),
        (["code", "source"], {"Dog": {"code": "01123", "source": "test"}}),
    ],
)
def test_load_corpus_from_csv_downloads_gcs_inputs(
    monkeypatch, tmp_path, metadata_cols, expected_metadata
):
    """Resolve GCS input and return text pairs with optional selected metadata."""
    csv_path = tmp_path / "source.csv"
    csv_path.write_text(
        "code,title,display,source\n01123,dog,Dog,test\n",
        encoding="utf-8",
    )

    @contextmanager
    def fake_resolve_local_path(_path: str):
        yield str(csv_path)

    monkeypatch.setattr(storage, "resolve_local_path", fake_resolve_local_path)

    rows, metadata_lookup = storage.load_corpus_from_csv(
        "gs://bucket/source.csv",
        display_text_col="display",
        metadata_cols=metadata_cols,
    )

    assert rows == [("dog", "Dog")]
    assert metadata_lookup == expected_metadata


@pytest.mark.parametrize("invalid_search", ["", "-9", " \t-9 ", "!!!"])
def test_load_corpus_from_csv_ignores_metadata_from_rejected_rows(
    tmp_path, invalid_search
):
    """Do not let rejected search text claim metadata for a valid display."""
    csv_path = tmp_path / "source.csv"
    csv_path.write_text(
        "title,display,code\n"
        f"{invalid_search},Agriculture,WRONG\n"
        "agriculture,Agriculture,01100\n",
        encoding="utf-8",
    )

    rows, metadata_lookup = storage.load_corpus_from_csv(
        csv_path,
        display_text_col="display",
        metadata_cols=["code"],
    )
    with pytest.warns(UserWarning, match="Skipping empty or invalid corpus item"):
        corpus = CleanCorpus.from_corpus(rows, metadata_lookup=metadata_lookup)

    assert corpus.rows == [("agriculture", "Agriculture")]
    assert corpus.metadata_lookup == {"Agriculture": {"code": "01100"}}


@pytest.mark.parametrize("empty_display", ["", "   "])
def test_load_corpus_from_csv_preserves_metadata_with_blank_cells(
    tmp_path, empty_display
):
    """Match display fallback keys and preserve blank metadata as strings."""
    csv_path = tmp_path / "source.csv"
    csv_path.write_text(
        f"title,display,code\nagriculture,{empty_display},01100\nfarming,Farming,\n",
        encoding="utf-8",
    )

    rows, metadata_lookup = storage.load_corpus_from_csv(
        csv_path,
        display_text_col="display",
        metadata_cols=["code"],
    )
    with pytest.warns(UserWarning, match="using search text as display"):
        corpus = CleanCorpus.from_corpus(rows, metadata_lookup=metadata_lookup)

    assert corpus.rows == [
        ("agriculture", "agriculture"),
        ("farming", "Farming"),
    ]
    assert corpus.metadata_lookup == {
        "agriculture": {"code": "01100"},
        "Farming": {"code": ""},
    }


def test_load_corpus_from_csv_rejects_missing_metadata_column(tmp_path):
    """Report a missing requested column even when other metadata exists."""
    csv_path = tmp_path / "source.csv"
    csv_path.write_text(
        "title,display,source\ndog,Dog,test\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Column 'code' not found in CSV"):
        storage.load_corpus_from_csv(
            csv_path,
            display_text_col="display",
            metadata_cols=["source", "code"],
        )


def test_read_artifact_inputs_validate_missing_and_malformed_state(tmp_path):
    """Raise clear errors for missing files and malformed manifest payloads."""
    with pytest.raises(FileNotFoundError, match="Artifact corpus file not found"):
        storage.read_artifact_corpus(artifact_dir=tmp_path)

    with pytest.raises(FileNotFoundError, match="Artifact manifest not found"):
        storage.read_artifact_manifest(artifact_dir=tmp_path)

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "artifact_type": "other",
                "artifact_version": 2,
                "metadata_columns": None,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsupported artifact type"):
        storage.read_artifact_manifest(artifact_dir=tmp_path)

    manifest_path.write_text(
        json.dumps(
            {
                "artifact_type": "sayt",
                "artifact_version": 999,
                "metadata_columns": None,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsupported artifact version"):
        storage.read_artifact_manifest(artifact_dir=tmp_path)

    manifest_path.write_text(
        json.dumps(
            {
                "artifact_type": "sayt",
                "artifact_version": 2,
                "min_chars": 3,
                "corpus_file": "corpus.csv",
                "corpus_size": 1,
                "retrievers": [],
                "weights": [{"type": "prefix", "weights": 1}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(
        ValueError, match="Malformed artifact manifest: missing max_suggestions"
    ):
        storage.read_artifact_manifest(artifact_dir=tmp_path)


@pytest.mark.parametrize(
    ("setting", "value", "exc_type", "message"),
    [
        (
            "include_tied_suggestions",
            None,
            TypeError,
            "include_tied_suggestions must be a boolean",
        ),
        (
            "include_tied_suggestions",
            0,
            TypeError,
            "include_tied_suggestions must be a boolean",
        ),
        (
            "include_tied_suggestions",
            1,
            TypeError,
            "include_tied_suggestions must be a boolean",
        ),
        (
            "include_tied_suggestions",
            "false",
            TypeError,
            "include_tied_suggestions must be a boolean",
        ),
        (
            "nec_suggestions_score_scale",
            None,
            TypeError,
            "nec_suggestions_score_scale must be a number",
        ),
        (
            "nec_suggestions_score_scale",
            "0.5",
            TypeError,
            "nec_suggestions_score_scale must be a number",
        ),
        (
            "nec_suggestions_score_scale",
            -0.1,
            ValueError,
            "nec_suggestions_score_scale must be between 0 and 1",
        ),
        (
            "nec_suggestions_score_scale",
            1.1,
            ValueError,
            "nec_suggestions_score_scale must be between 0 and 1",
        ),
    ],
)
def test_read_artifact_manifest_rejects_invalid_runtime_settings(
    artifact_manifest_path, setting, value, exc_type, message
):
    """Validate persisted settings rather than coercing or ignoring invalid values."""
    payload = json.loads(artifact_manifest_path.read_text(encoding="utf-8"))
    payload[setting] = value
    artifact_manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(exc_type, match=message):
        storage.read_artifact_manifest(artifact_dir=artifact_manifest_path.parent)


@pytest.mark.parametrize(
    ("missing_settings", "expected_ties", "expected_scale"),
    [
        (("include_tied_suggestions",), True, 0.5),
        (("nec_suggestions_score_scale",), False, 1.0),
        (("include_tied_suggestions", "nec_suggestions_score_scale"), True, 1.0),
    ],
)
def test_read_artifact_manifest_defaults_missing_runtime_settings(
    artifact_manifest_path, missing_settings, expected_ties, expected_scale
):
    """Default omitted legacy settings without replacing settings still present."""
    payload = json.loads(artifact_manifest_path.read_text(encoding="utf-8"))
    for setting in missing_settings:
        del payload[setting]
    artifact_manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    manifest = storage.read_artifact_manifest(
        artifact_dir=artifact_manifest_path.parent
    )

    assert manifest.include_tied_suggestions is expected_ties
    assert manifest.nec_suggestions_score_scale == pytest.approx(expected_scale)


@pytest.mark.parametrize(
    ("extra_fields", "expected_columns"),
    [
        ({}, ()),
        ({"metadata_columns": []}, ()),
        ({"metadata_columns": ["code", "source"]}, ("code", "source")),
    ],
)
def test_read_artifact_manifest_metadata_columns(
    artifact_manifest_path, extra_fields, expected_columns
):
    """Support legacy manifests and preserve declared metadata columns."""
    payload = json.loads(artifact_manifest_path.read_text(encoding="utf-8"))
    payload.update(extra_fields)
    artifact_manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    manifest = storage.read_artifact_manifest(
        artifact_dir=artifact_manifest_path.parent
    )

    assert manifest.metadata_columns == expected_columns


@pytest.mark.parametrize(
    "columns",
    [None, [1], ["code", "code"], [""], ["search_text"], ["display_text"]],
)
def test_read_artifact_manifest_rejects_invalid_metadata_columns(
    artifact_manifest_path, columns
):
    """Reject malformed metadata instead of treating it as absent."""
    payload = json.loads(artifact_manifest_path.read_text(encoding="utf-8"))
    payload["metadata_columns"] = columns
    artifact_manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError):
        storage.read_artifact_manifest(artifact_dir=artifact_manifest_path.parent)


def test_storage_helper_validation_errors():
    """Guard helper APIs against invalid types, paths, and unsupported specs."""
    stored_retriever = storage.StoredRetrieverSpec(
        spec=PrefixRetrieverSpec(),
        path=None,
    )

    with pytest.raises(
        ValueError, match="Retriever 'ngram' does not have a stored filespace"
    ):
        retriever_specs._require_filespace_path(None, spec_name="ngram")

    with pytest.raises(ValueError, match="does not have a stored filespace"):
        storage.retriever_filespace_path("artifact", stored_retriever)

    with pytest.raises(ValueError, match="Malformed retriever config for type: prefix"):
        storage._deserialise_stored_retriever(
            {"type": "prefix", "weight": 1.0, "config": []}
        )

    with pytest.raises(ValueError, match="Unsupported stored retriever type: missing"):
        storage._deserialise_stored_retriever(
            {"type": "missing", "weight": 1.0, "config": {}}
        )

    class _UnknownSpec:
        name = "unknown"

        def build(self, corpus, *, min_chars):
            _ = (corpus, min_chars)

    with pytest.raises(
        TypeError,
        match="Only artifact-aware retriever specs can be persisted; got _UnknownSpec",
    ):
        storage._build_stored_retriever(0, _UnknownSpec())

    with pytest.raises(
        ValueError, match="Malformed integer value for retriever field: n"
    ):
        storage._coerce_int(True, field_name="n")


def test_serialise_stored_retriever_uses_object_dict_for_non_dataclass_specs():
    """Serialise runtime-only spec config from a plain object's __dict__."""

    class _CustomSpec:
        def __init__(self):
            self.name = "custom"
            self.trigger = "groom"
            self.limit = 3

        def build(self, corpus, *, min_chars):
            _ = (corpus, min_chars)

        def load_from_artifact(self, corpus, *, min_chars, filespace_path):
            _ = (corpus, min_chars, filespace_path)

    stored_retriever = storage.StoredRetrieverSpec(
        spec=_CustomSpec(),
        path="retrievers/99-custom",
    )

    assert storage._serialise_stored_retriever(stored_retriever) == {
        "type": "custom",
        "path": "retrievers/99-custom",
        "config": {
            "trigger": "groom",
            "limit": 3,
        },
    }


def test_default_weight_specs_round_trip_through_json_storage():
    """Preserve default weight thresholds and types through JSON serialization."""
    original = default_weight_specs()

    payload = json.loads(json.dumps(storage._serialise_weight_specs(original)))
    restored = storage._deserialise_weight_specs(payload)

    assert restored.specs == original.specs
    assert [type(spec) for spec in restored.specs] == [
        PrefixWeightSpec,
        NgramWeightSpec,
        SemanticWeightSpec,
    ]
    assert restored.get_normalised_weights() == original.get_normalised_weights()


def test_weight_specs_round_trip_through_storage():
    """Preserve weight names, values, and order through serialization."""
    original = WeightSpecs(
        specs=[
            PrefixWeightSpec(weights=2.0),
            NgramWeightSpec(weights={1: 0.5, 4: 1.5}),
        ]
    )

    payload = storage._serialise_weight_specs(original)
    restored = storage._deserialise_weight_specs(payload)

    assert restored.specs == original.specs


def test_empty_weight_specs_round_trip_through_storage():
    """Preserve an empty weight-spec collection through serialization."""
    original = WeightSpecs(specs=[])

    payload = storage._serialise_weight_specs(original)
    restored = storage._deserialise_weight_specs(payload)

    assert not payload
    assert not restored.specs


def test_all_weight_spec_types_round_trip_through_storage():
    """Restore each supported weight-spec subtype from serialized data."""
    original = WeightSpecs(
        specs=[
            PrefixWeightSpec(weights=1.0),
            NgramWeightSpec(weights=2.0),
            SemanticWeightSpec(weights=3.0),
        ]
    )

    restored = storage._deserialise_weight_specs(
        storage._serialise_weight_specs(original)
    )

    assert [type(spec) for spec in restored.specs] == [
        PrefixWeightSpec,
        NgramWeightSpec,
        SemanticWeightSpec,
    ]
    assert restored.specs == original.specs


def test_deserialise_weight_spec_defaults_missing_weights():
    """Use the default weight when the serialized field is absent."""
    restored = storage._deserialise_weight_specs([{"retriever_name": "prefix"}])

    assert restored.specs == [
        PrefixWeightSpec(),
    ]


@pytest.mark.parametrize(
    "payload, message",
    [
        ({}, "Weight specs payload must be a list"),
        ([None], "Each weight spec item must be a dictionary"),
        ([{"retriever_name": "unknown"}], "Unsupported weight spec type: unknown"),
    ],
)
def test_deserialise_weight_specs_rejects_malformed_payload(payload, message):
    """Reject malformed or unsupported serialized weight specifications."""
    with pytest.raises(ValueError, match=message):
        storage._deserialise_weight_specs(payload)


def test_semantic_retriever_artifact_round_trips_and_loads(
    monkeypatch, tmp_path, small_corpus
):
    """Round-trip semantic artifact state and delegate dense index load/build calls."""
    captured = {}
    corpus = CleanCorpus.model_validate(small_corpus)
    spec = SemanticRetrieverSpec(
        model="all-MiniLM-L6-v2",
        vectoriser_class="OnnxVectoriser",
    )
    stored_retriever = storage._build_stored_retriever(2, spec)
    path = tmp_path / stored_retriever.path

    def _fake_build_semantic_index(
        corpus_arg, *, model, vectoriser_class, output_dir, overwrite
    ):
        captured["build"] = {
            "corpus": corpus_arg,
            "model": model,
            "vectoriser_class": vectoriser_class,
            "output_dir": output_dir,
            "overwrite": overwrite,
        }

    def _fake_load_semantic_index(corpus_arg, *, model, vectoriser_class, folder_path):
        captured["load"] = {
            "corpus": corpus_arg,
            "model": model,
            "vectoriser_class": vectoriser_class,
            "folder_path": folder_path,
        }
        return "loaded-index"

    class _StubSemanticRetriever:
        @classmethod
        def from_index(cls, corpus_arg, *, min_chars, index):
            captured["from_index"] = {
                "corpus": corpus_arg,
                "min_chars": min_chars,
                "index": index,
            }
            return {"index": index, "min_chars": min_chars}

    monkeypatch.setattr(
        retriever_specs, "build_semantic_index", _fake_build_semantic_index
    )
    monkeypatch.setattr(
        retriever_specs, "load_semantic_index", _fake_load_semantic_index
    )
    monkeypatch.setattr(retriever_specs, "SemanticRetriever", _StubSemanticRetriever)

    rebuilt = storage._deserialise_stored_retriever(
        {
            "type": stored_retriever.spec.name,
            "path": stored_retriever.path,
            "config": {
                "model": "all-MiniLM-L6-v2",
                "vectoriser_class": "OnnxVectoriser",
            },
        }
    )

    assert stored_retriever.spec.name == "semantic"
    assert stored_retriever.path == "retrievers/02-semantic"
    assert isinstance(rebuilt.spec, SemanticRetrieverSpec)
    assert rebuilt.spec.vectoriser_class == "OnnxVectoriser"

    storage.build_retriever_artifact(
        corpus=corpus,
        min_chars=3,
        stored_retriever=stored_retriever,
        artifact_dir=tmp_path,
    )
    retriever = storage.load_retriever_from_artifact(
        corpus=corpus,
        min_chars=3,
        stored_retriever=stored_retriever,
        artifact_dir=tmp_path,
    )

    assert retriever == {"index": "loaded-index", "min_chars": 3}
    assert captured == {
        "build": {
            "corpus": corpus,
            "model": "all-MiniLM-L6-v2",
            "vectoriser_class": "OnnxVectoriser",
            "output_dir": path,
            "overwrite": True,
        },
        "load": {
            "corpus": corpus,
            "model": "all-MiniLM-L6-v2",
            "vectoriser_class": "OnnxVectoriser",
            "folder_path": path,
        },
        "from_index": {
            "corpus": corpus,
            "min_chars": 3,
            "index": "loaded-index",
        },
    }
