"""Artifact and storage helpers for SAYT builder and loader paths."""

import csv
import json
import os
import shutil
from collections.abc import Sequence
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path

import pandas as pd
from pydantic import TypeAdapter

from survey_assist_embed_core.adapters.storage import resolve_local_path
from survey_assist_embed_core.sayt.core import (
    CleanCorpus,
    PersistedCorpusRow,
    _normalise,
    validate_include_tied_suggestions,
    validate_max_suggestions,
    validate_min_chars,
    validate_nec_suggestions_score_scale,
)
from survey_assist_embed_core.sayt.retriever_specs import (
    ArtifactRetrieverSpec,
    NgramRetrieverSpec,
    PrefixRetrieverSpec,
    Retriever,
    RetrieverSpec,
    SemanticRetrieverSpec,
)
from survey_assist_embed_core.sayt.weight_specs import (
    NgramWeightSpec,
    PrefixWeightSpec,
    SemanticWeightSpec,
    WeightConfig,
    WeightSpecs,
)

SAYT_ARTIFACT_TYPE = "sayt"
SAYT_ARTIFACT_VERSION = 2
MANIFEST_FILE_NAME = "manifest.json"
CORPUS_FILE_NAME = "corpus.csv"
_ARTIFACT_CORPUS_FIELDS = ["search_text", "display_text"]


@dataclass(frozen=True, slots=True)
class StoredRetrieverSpec:
    """Persisted retriever spec plus its optional filespace path."""

    spec: ArtifactRetrieverSpec
    path: str | None = None


@dataclass(frozen=True, slots=True)
class SaytArtifactManifest:  # pylint: disable=too-many-instance-attributes
    """Structured manifest data for a persisted SAYT artifact."""

    min_chars: int
    max_suggestions: int
    include_tied_suggestions: bool
    nec_suggestions_score_scale: float
    corpus_file: str
    corpus_size: int
    retrievers: tuple[StoredRetrieverSpec, ...]
    weight_specs: WeightSpecs
    metadata_columns: tuple[str, ...] = ()


# pylint: disable=too-many-locals
def load_corpus_from_csv(
    file_path: str | os.PathLike[str],
    *,
    search_text_col: str = "title",
    display_text_col: str | None = None,
    metadata_cols: Sequence[str] | None = None,
) -> tuple[list[tuple[object, object]], dict[str, dict[str, str]]]:
    """Load search/display pairs and optional metadata from a CSV.

    Args:
        file_path: Local path or ``gs://`` URI for the CSV file containing
            suggestion rows.
        search_text_col: Column containing the searchable text.
        display_text_col: Optional column containing display text. When
            omitted, the search column is reused for display values.
        metadata_cols: Optional columns to include in suggestion metadata.


    Returns:
        Raw search/display pairs and metadata keyed by cleaned display text.

    Raises:
        ValueError: If the requested search or display column is missing.
    """
    with resolve_local_path(str(file_path)) as local_file:
        df = pd.read_csv(
            local_file,
            dtype=str,
            keep_default_na=False,
        )

    if display_text_col is None:
        display_text_col = search_text_col

    metadata_columns = [] if metadata_cols is None else list(metadata_cols)
    for column in [search_text_col, display_text_col, *metadata_columns]:
        if column not in df.columns:
            raise ValueError(f"Column '{column}' not found in CSV")

    rows: list[tuple[object, object]] = list(
        zip(
            df[search_text_col].tolist(),
            df[display_text_col].tolist(),
            strict=True,
        )
    )

    metadata_lookup: dict[str, dict[str, str]] = {}

    # Build metadata lookup for each display text.
    # If there are two or more items with the same display text,
    # the first valid occurrence's metadata is used.
    if metadata_columns:
        for index, (search_text, display_text) in enumerate(rows):
            text = _normalise(search_text)
            if not text:
                continue
            display = str(display_text).strip() or str(search_text).strip()
            metadata = {
                column: str(df[column].iat[index]) for column in metadata_columns
            }
            metadata_lookup.setdefault(display, metadata)

    return rows, metadata_lookup


def prepare_artifact_dir(
    artifact_dir: str | os.PathLike[str],
    *,
    overwrite: bool = False,
) -> Path:
    """Create or replace the output directory for a SAYT artifact."""
    path = Path(artifact_dir)
    if path.exists():
        if not overwrite:
            raise FileExistsError("Artifact directory already exists")
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    path.mkdir(parents=True, exist_ok=True)
    return path


def _get_metadata_columns(corpus: CleanCorpus) -> tuple[str, ...]:
    columns = sorted(
        {
            key
            for _, display_text in corpus.rows
            for key in corpus.metadata_lookup.get(display_text, {})
        }
    )

    if any(not column or column in _ARTIFACT_CORPUS_FIELDS for column in columns):
        raise ValueError(
            "Metadata column names must be non-empty and must not use "
            "'search_text' or 'display_text'"
        )

    return tuple(columns)


def write_artifact_corpus(
    corpus: CleanCorpus,
    *,
    artifact_dir: str | Path,
) -> Path:
    """Persist cleaned SAYT rows and their
    metadata columns as the artifact corpus source of truth.
    """
    output_path = Path(artifact_dir) / CORPUS_FILE_NAME

    metadata_columns = _get_metadata_columns(corpus)

    fieldnames = [*_ARTIFACT_CORPUS_FIELDS, *metadata_columns]

    with open(output_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(
            {
                "search_text": search_text,
                "display_text": display_text,
                **corpus.metadata_lookup.get(display_text, {}),
            }
            for search_text, display_text in corpus.rows
        )
    return output_path


def read_artifact_corpus(
    *,
    artifact_dir: str | Path,
    corpus_file: str = CORPUS_FILE_NAME,
    metadata_columns: Sequence[str] = (),
) -> list[PersistedCorpusRow]:
    """Read persisted corpus rows from a SAYT artifact."""
    corpus_path = Path(artifact_dir) / corpus_file
    if not corpus_path.exists():
        raise FileNotFoundError(f"Artifact corpus file not found: {corpus_path}")

    with open(corpus_path, encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        required_columns = [*_ARTIFACT_CORPUS_FIELDS, *metadata_columns]
        missing = set(required_columns) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Artifact corpus is missing columns: {sorted(missing)}")

        persisted_rows = []
        for row in reader:
            if any(row[column] is None for column in required_columns):
                raise ValueError("Artifact corpus contains a row with missing cells")

            metadata = TypeAdapter(dict[str, str]).validate_python(
                {column: row[column] for column in metadata_columns},
                strict=True,
            )
            persisted_rows.append(
                PersistedCorpusRow(
                    search_text=row["search_text"],
                    display_text=row["display_text"],
                    metadata=metadata,
                )
            )

        return persisted_rows


def build_artifact_manifest(  # noqa: PLR0913 pylint: disable = R0913
    *,
    corpus: CleanCorpus,
    min_chars: int,
    max_suggestions: int,
    include_tied_suggestions: bool,
    nec_suggestions_score_scale: float,
    retriever_specs: tuple[RetrieverSpec, ...],
    weight_specs: WeightSpecs,
) -> SaytArtifactManifest:
    """Build the structured manifest payload for a SAYT artifact."""
    metadata_columns = _get_metadata_columns(corpus)

    return SaytArtifactManifest(
        min_chars=min_chars,
        max_suggestions=max_suggestions,
        include_tied_suggestions=include_tied_suggestions,
        corpus_file=CORPUS_FILE_NAME,
        corpus_size=corpus.size,
        retrievers=tuple(
            _build_stored_retriever(index, spec)
            for index, spec in enumerate(retriever_specs)
        ),
        weight_specs=weight_specs,
        nec_suggestions_score_scale=nec_suggestions_score_scale,
        metadata_columns=metadata_columns,
    )


def write_artifact_manifest(
    manifest: SaytArtifactManifest,
    *,
    artifact_dir: str | Path,
) -> Path:
    """Write the manifest for a SAYT artifact."""
    manifest_path = Path(artifact_dir) / MANIFEST_FILE_NAME
    manifest_path.write_text(
        json.dumps(_serialise_manifest(manifest), indent=2),
        encoding="utf-8",
    )
    return manifest_path


def read_artifact_manifest(*, artifact_dir: str | Path) -> SaytArtifactManifest:
    """Read a SAYT manifest, defaulting legacy metadata columns to empty."""
    manifest_path = Path(artifact_dir) / MANIFEST_FILE_NAME
    if not manifest_path.exists():
        raise FileNotFoundError(f"Artifact manifest not found: {manifest_path}")

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))

    if payload.get("artifact_type") != SAYT_ARTIFACT_TYPE:
        raise ValueError("Unsupported artifact type")
    if payload.get("artifact_version") != SAYT_ARTIFACT_VERSION:
        raise ValueError("Unsupported artifact version")

    try:
        metadata_columns = TypeAdapter(list[str]).validate_python(
            payload.get("metadata_columns", []),
            strict=True,
        )
        if len(metadata_columns) != len(set(metadata_columns)) or any(
            not column or column in _ARTIFACT_CORPUS_FIELDS
            for column in metadata_columns
        ):
            raise ValueError("Invalid metadata columns in artifact manifest")

        return SaytArtifactManifest(
            min_chars=validate_min_chars(payload["min_chars"]),
            max_suggestions=validate_max_suggestions(payload["max_suggestions"]),
            include_tied_suggestions=validate_include_tied_suggestions(
                payload.get("include_tied_suggestions", True)
            ),
            nec_suggestions_score_scale=validate_nec_suggestions_score_scale(
                payload.get("nec_suggestions_score_scale", 1.0)
            ),
            corpus_file=str(payload["corpus_file"]),
            corpus_size=int(payload["corpus_size"]),
            retrievers=tuple(
                _deserialise_stored_retriever(item) for item in payload["retrievers"]
            ),
            weight_specs=_deserialise_weight_specs(payload["weight_specs"]),
            metadata_columns=tuple(metadata_columns),
        )
    except KeyError as exc:
        raise ValueError(f"Malformed artifact manifest: missing {exc.args[0]}") from exc


def retriever_filespace_path(
    artifact_dir: str | Path,
    stored_retriever: StoredRetrieverSpec,
) -> Path:
    """Resolve the persisted filespace for a dense retriever entry."""
    if stored_retriever.path is None:
        raise ValueError(
            f"Retriever '{stored_retriever.spec.name}' does not have a stored filespace"
        )
    return Path(artifact_dir) / stored_retriever.path


def _require_artifact_spec(spec: RetrieverSpec) -> ArtifactRetrieverSpec:
    if not isinstance(spec, ArtifactRetrieverSpec):
        raise TypeError(
            "Only artifact-aware retriever specs can be persisted; "
            f"got {type(spec).__name__}"
        )
    return spec


def build_retriever_artifact(
    *,
    corpus: CleanCorpus,
    min_chars: int,
    stored_retriever: StoredRetrieverSpec,
    artifact_dir: str | Path,
) -> None:
    """Persist built-in retriever assets required by a SAYT artifact."""
    if stored_retriever.path is None:
        return

    stored_retriever.spec.build(
        corpus,
        min_chars=min_chars,
        filespace_path=retriever_filespace_path(artifact_dir, stored_retriever),
        overwrite=True,
    )


def load_retriever_from_artifact(
    *,
    corpus: CleanCorpus,
    min_chars: int,
    stored_retriever: StoredRetrieverSpec,
    artifact_dir: str | Path,
) -> Retriever:
    """Restore a built-in runtime retriever from persisted artifact state."""
    return stored_retriever.spec.load_from_artifact(
        corpus,
        min_chars=min_chars,
        filespace_path=(
            retriever_filespace_path(artifact_dir, stored_retriever)
            if stored_retriever.path is not None
            else None
        ),
    )


def _build_stored_retriever(
    index: int,
    spec: RetrieverSpec,
) -> StoredRetrieverSpec:
    artifact_spec = _require_artifact_spec(spec)

    return StoredRetrieverSpec(
        spec=artifact_spec,
        path=(
            None
            if isinstance(artifact_spec, PrefixRetrieverSpec)
            else f"retrievers/{index:02d}-{artifact_spec.name}"
        ),
    )


def _serialise_manifest(manifest: SaytArtifactManifest) -> dict[str, object]:
    return {
        "artifact_type": SAYT_ARTIFACT_TYPE,
        "artifact_version": SAYT_ARTIFACT_VERSION,
        "min_chars": manifest.min_chars,
        "max_suggestions": manifest.max_suggestions,
        "include_tied_suggestions": manifest.include_tied_suggestions,
        "nec_suggestions_score_scale": manifest.nec_suggestions_score_scale,
        "corpus_file": manifest.corpus_file,
        "corpus_size": manifest.corpus_size,
        "retrievers": [
            _serialise_stored_retriever(stored_retriever)
            for stored_retriever in manifest.retrievers
        ],
        "weight_specs": _serialise_weight_specs(manifest.weight_specs),
        "metadata_columns": list(manifest.metadata_columns),
    }


def _serialise_stored_retriever(
    stored_retriever: StoredRetrieverSpec,
) -> dict[str, object]:
    spec = stored_retriever.spec

    if is_dataclass(spec):
        config: dict[str, object] = {
            field.name: getattr(spec, field.name)
            for field in fields(spec)
            if field.name not in {"name"}
        }
    else:
        raw_config = getattr(spec, "__dict__", None)
        config = (
            {
                str(key): value
                for key, value in raw_config.items()
                if key not in {"name"}
            }
            if isinstance(raw_config, dict)
            else {}
        )

    return {
        "type": spec.name,
        "path": stored_retriever.path,
        "config": config,
    }


def _deserialise_stored_retriever(payload: dict[str, object]) -> StoredRetrieverSpec:
    retriever_type = str(payload["type"])
    path = payload.get("path")
    config = payload.get("config", {})
    if not isinstance(config, dict):
        raise ValueError(f"Malformed retriever config for type: {retriever_type}")
    spec: RetrieverSpec
    if retriever_type == "prefix":
        spec = PrefixRetrieverSpec()
    elif retriever_type == "ngram":
        spec = NgramRetrieverSpec(
            n=_coerce_int(config["n"], field_name="n"),
            max_df=_coerce_float(config["max_df"], field_name="max_df"),
        )
    elif retriever_type == "semantic":
        vectoriser_class = config.get("vectoriser_class")
        spec = SemanticRetrieverSpec(
            model=str(config["model"]),
            vectoriser_class=(
                None if vectoriser_class is None else str(vectoriser_class)
            ),
        )
    else:
        raise ValueError(f"Unsupported stored retriever type: {retriever_type}")

    return StoredRetrieverSpec(
        spec=spec, path=str(path) if isinstance(path, str) else None
    )


def _serialise_weight_specs(weight_specs: WeightSpecs) -> list[dict[str, object]]:
    """Serialize WeightSpecs to a list of dictionaries."""
    serialized: list[dict[str, object]] = []
    for spec in weight_specs.specs:
        serialized.append(
            {
                "retriever_name": spec.retriever_name,
                "weights": spec.weights,
            }
        )
    return serialized


def _deserialise_weight_specs(payload: list[object]) -> WeightSpecs:
    """Deserialize a list of dictionaries back to WeightSpecs."""
    if not isinstance(payload, list):
        raise ValueError("Weight specs payload must be a list")

    specs: list[WeightConfig] = []
    for item in payload:
        if not isinstance(item, dict):
            raise ValueError("Each weight spec item must be a dictionary")

        spec_type = str(item.get("retriever_name", ""))
        weights_value = item.get("weights", 1.0)

        # Deserialize dict weights if present
        if isinstance(weights_value, dict):
            # Convert string keys to int keys
            weights_value = {int(k): float(v) for k, v in weights_value.items()}

        if spec_type == "prefix":
            specs.append(PrefixWeightSpec(weights=weights_value))
        elif spec_type == "ngram":
            specs.append(NgramWeightSpec(weights=weights_value))
        elif spec_type == "semantic":
            specs.append(SemanticWeightSpec(weights=weights_value))
        else:
            raise ValueError(f"Unsupported weight spec type: {spec_type}")

    return WeightSpecs(specs=specs)


def _coerce_int(value: object, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int | str):
        raise ValueError(f"Malformed integer value for retriever field: {field_name}")
    return int(value)


def _coerce_float(value: object, *, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise ValueError(f"Malformed float value for retriever field: {field_name}")
    return float(value)
