"""Core SAYT data models, corpus cleaning, and ranking helpers."""

# ruff: noqa: PLR2004

import re
import warnings
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, cast

import pandas as pd
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    TypeAdapter,
    model_validator,
)

_WS_RE = re.compile(r"\s+")
_NON_ALNUM_SPACE_RE = re.compile(r"[^a-z0-9 ]+")


def _normalise(text: object) -> str:
    if not isinstance(text, str):
        return ""
    text = text.strip().lower()
    if text == "-9":
        return ""
    text = _NON_ALNUM_SPACE_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip()
    return text


@dataclass(frozen=True, slots=True)
class PersistedCorpusRow:
    """Represent a persisted SAYT corpus row restored from artifact storage."""

    search_text: str
    display_text: str
    metadata: dict[str, str] = field(default_factory=dict)


class CleanCorpus(BaseModel):
    """Store cleaned and sorted SAYT rows and their derived lookup tables.

    Instances are created from raw strings or ``(search_text, display_text)``
    sets and expose display-level duplication counts used for ranking.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)
    rows: list[tuple[str, str]] = Field(default_factory=list)
    size: int = 0
    _display_text_value_counts: dict[str, int] = PrivateAttr(default_factory=dict)
    _metadata_lookup: dict[str, dict[str, str]] = PrivateAttr(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _coerce_input(cls, data: object) -> object:
        if isinstance(data, cls):
            return data
        if isinstance(data, dict):
            if "rows" in data:
                return data
            if "corpus" in data:
                data = data["corpus"]

        return {
            "rows": cls._clean_corpus(
                cast(Iterable[str] | Iterable[tuple[object, object]], data)
            )
        }

    @property
    def display_text_value_counts(self) -> dict[str, int]:
        """Return per-display-text occurrence counts for the cleaned corpus."""
        return self._display_text_value_counts

    @property
    def metadata_lookup(self) -> dict[str, dict[str, str]]:
        """Return metadata lookup for the cleaned corpus."""
        return self._metadata_lookup

    # Pylint does not understand Pydantic's model_post_init signature here.
    def model_post_init(  # pylint: disable=arguments-differ
        self, __context: Any
    ) -> None:
        self._sort_rows()
        self._populate_indexes()

    def _sort_rows(self) -> "CleanCorpus":
        """Sort the cleaned rows by search text and display text."""
        self.rows = sorted(self.rows)
        return self

    def _populate_indexes(self) -> "CleanCorpus":
        """Rebuild lookup tables from the current cleaned rows."""
        self._display_text_value_counts = {}
        for _, display in self.rows:
            self._display_text_value_counts[display] = (
                self._display_text_value_counts.get(display, 0) + 1
            )
        self.size = len(self.rows)
        return self

    def attach_metadata(
        self, metadata_lookup: dict[str, dict[str, str]]
    ) -> "CleanCorpus":
        """Validate and replace the metadata lookup by display text."""
        adapter = TypeAdapter(dict[str, dict[str, str]])
        validated_metadata = adapter.validate_python(
            metadata_lookup,
            strict=True,
        )

        self._metadata_lookup = {
            display: metadata.copy() for display, metadata in validated_metadata.items()
        }
        return self

    @classmethod
    def from_corpus(
        cls,
        rows: Iterable[str] | Iterable[tuple[object, object]],
        *,
        metadata_lookup: dict[str, dict[str, str]] | None = None,
    ) -> "CleanCorpus":
        """Clean corpus rows and attach optional metadata by display text."""
        corpus = cls.model_validate(rows)

        if metadata_lookup is not None:
            corpus.attach_metadata(metadata_lookup)

        return corpus

    @classmethod
    def from_persisted_rows(
        cls,
        rows: Iterable[PersistedCorpusRow | tuple[str, str]],
    ) -> "CleanCorpus":
        """Restore a cleaned corpus from persisted search and display text pairs.

        Args:
            rows: Persisted ``(search_text, display_text)`` sets or
                ``PersistedCorpusRow`` objects.

        Returns:
            A ``CleanCorpus`` whose rows match the persisted artifact data.

        Raises:
            ValueError: If no persisted rows are supplied.
        """
        restored_rows = [cls._coerce_persisted_row(row) for row in rows]
        if not restored_rows:
            raise ValueError("corpus is empty after filtering")

        corpus = cls.model_construct(
            rows=[
                (search_text, display_text)
                for search_text, display_text, _ in restored_rows
            ]
        )

        for _, display_text, metadata in restored_rows:
            corpus._metadata_lookup.setdefault(display_text, metadata.copy())

        return corpus

    @staticmethod
    def _coerce_persisted_row(
        row: PersistedCorpusRow | tuple[str, str],
    ) -> tuple[str, str, dict[str, str]]:
        """Separate persisted text and metadata.
        Convert persisted row data into the internal tuple format.
        """
        if isinstance(row, PersistedCorpusRow):
            return (row.search_text, row.display_text, row.metadata.copy())
        search_text, display_text = row
        return (str(search_text), str(display_text), {})

    @staticmethod
    def _clean_corpus(
        corpus: Iterable[str] | Iterable[tuple[object, object]],
    ) -> list[tuple[str, str]]:
        if not isinstance(corpus, Iterable):
            raise TypeError(
                "corpus must be an iterable of strings or "
                "(search_text, display_text) tuples"
            )

        cleaned: list[tuple[str, str]] = []
        for item in corpus:
            item_tuple = item if isinstance(item, tuple) else (item, item)
            text = _normalise(item_tuple[0])
            if not text:
                warnings.warn(
                    f"Skipping empty or invalid corpus item: {item!r}",
                    stacklevel=2,
                )
                continue

            display = str(item_tuple[1]).strip()
            if pd.isna(item_tuple[1]) or not display:
                warnings.warn(
                    f"Empty display value for item: {item!r}, "
                    "using search text as display",
                    stacklevel=2,
                )
                display = str(item_tuple[0]).strip()

            cleaned.append((text, display))

        if not cleaned:
            raise ValueError("corpus is empty after filtering")
        return cleaned


def _coerce_sayt_int_setting(value: object, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int | str):
        raise TypeError(f"{field_name} must be an integer")
    try:
        return int(value)
    except ValueError as exc:
        raise TypeError(f"{field_name} must be an integer") from exc


def validate_min_chars(value: object) -> int:
    """Validate the global SAYT minimum query length setting."""
    min_chars = _coerce_sayt_int_setting(value, field_name="min_chars")
    if min_chars < 3:
        raise ValueError("min_chars must be >= 3")
    return min_chars


def validate_max_suggestions(value: object) -> int:
    """Validate the global SAYT maximum suggestion count setting."""
    max_suggestions = _coerce_sayt_int_setting(value, field_name="max_suggestions")
    if not 1 <= max_suggestions <= 100:
        raise ValueError("max_suggestions must be between 1 and 100")
    return max_suggestions


def validate_include_tied_suggestions(value: object) -> bool:
    """Validate the global SAYT include_tied_suggestions setting."""
    if not isinstance(value, bool):
        raise TypeError("include_tied_suggestions must be a boolean")
    return value


def validate_nec_suggestions_score_scale(value: object) -> float:
    """Validate that the NEC (Not Elsewhere Classified) suggestions score scale is in [0, 1]."""
    if not isinstance(value, (int, float)):
        raise TypeError("nec_suggestions_score_scale must be a number")
    if value < 0 or value > 1:
        raise ValueError(
            "nec_suggestions_score_scale must be between 0 and 1 (inclusive)"
        )
    return float(value)


class SaytGlobalSettings(BaseModel):
    """Define shared SAYT runtime settings and their defaults."""

    model_config = ConfigDict(extra="forbid")

    min_chars: int = 3
    max_suggestions: int = 10
    include_tied_suggestions: bool = False
    nec_suggestions_score_scale: float = 0.8


class SaytCorpusSummary(BaseModel):
    """Summarise the cleaned corpus bound to a suggester."""

    model_config = ConfigDict(extra="forbid")

    size: int
    unique_display_texts: int
    max_duplication: int


class SaytRetrieverArtifactProvenance(BaseModel):
    """Capture persisted artifact details for one retriever entry."""

    model_config = ConfigDict(extra="forbid")

    artifact_type: str
    path: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)


class SaytArtifactProvenance(BaseModel):
    """Describe the artifact source of a suggester restored from disk."""

    model_config = ConfigDict(extra="forbid")

    artifact_dir: str
    artifact_type: str
    artifact_version: int
    corpus_file: str
    corpus_size: int


class SaytRetrieverSummary(BaseModel):
    """Summarise one configured retriever within a suggester."""

    model_config = ConfigDict(extra="forbid")

    name: str
    spec_type: str
    retriever_type: str
    config: dict[str, Any] = Field(default_factory=dict)
    artifact_provenance: SaytRetrieverArtifactProvenance | None = None


class SaytWeightConfigSummary(BaseModel):
    """Summarise one retriever's weight configuration."""

    model_config = ConfigDict(extra="forbid")

    retriever_name: str
    spec_type: str
    weights: int | float | dict[int, float]
    normalised_weights: int | float | dict[int, float] | None


class SaytWeightSpecsSummary(BaseModel):
    """Summarise the configured collection of weight specifications."""

    model_config = ConfigDict(extra="forbid")

    specs: list[SaytWeightConfigSummary] = Field(default_factory=list)


class SaytConfiguration(BaseModel):
    """Return a rich runtime summary of a configured suggester."""

    model_config = ConfigDict(extra="forbid")

    settings: SaytGlobalSettings
    corpus: SaytCorpusSummary
    retrievers: list[SaytRetrieverSummary] = Field(default_factory=list)
    weight_specs: SaytWeightSpecsSummary
    artifact_provenance: SaytArtifactProvenance | None = None


class Suggestion(BaseModel):
    """Represent a SAYT match with its display text, metadata, and combined score."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    display_text: str
    score: float
    metadata: dict[str, str] = Field(default_factory=dict)


def take_with_ties(
    items: list[Suggestion],
    limit: int,
    display_text_value_counts: dict[str, int] | None = None,
) -> list[Suggestion]:
    """Return the first ``limit`` items and any later items tied on score.

    The items are ranked based on the following factors (in order):
        1. Descending score.
        2. Descending display-text duplication count (when provided).
        3. Case-insensitive display-text alphabetical order.
    Duplicates with the same display text are removed, keeping the highest-scoring one.

    Args:
        items: Scored ``Suggestion`` objects to rank.
        limit: Maximum number of leading items before tie extension is applied.
        display_text_value_counts: Optional mapping of display text to occurrence counts
            in the corpus. If provided, items whose display text occurs more than
            once will be considered for higher priority.

    Returns:
        The highest-scoring items up to ``limit``, plus any later items that are
        tied with the cutoff score.
    """
    if limit < 1 or not items:
        return []
    if display_text_value_counts is None:
        display_text_value_counts = {}

    items = sorted(
        items,
        key=lambda kv: (
            -kv.score,
            -display_text_value_counts.get(kv.display_text, 0),
            kv.display_text.lower(),
        ),
    )
    # drop duplicates with the same display text, keeping the highest-scoring one
    seen_display_texts: set[str] = set()
    deduped_items: list[Suggestion] = []
    for item in items:
        if item.display_text not in seen_display_texts:
            deduped_items.append(item)
            seen_display_texts.add(item.display_text)

    if limit >= len(deduped_items):
        return deduped_items

    cutoff_score = float(deduped_items[limit - 1].score)
    end = limit
    while end < len(deduped_items) and float(deduped_items[end].score) == cutoff_score:
        end += 1
    return deduped_items[:end]


def is_nec_text(text: str) -> bool:
    """Check if display text is worded as a "Not Elsewhere Classified" (NEC) entry.

    NEC entries are identified by patterns like "Other" at the start or
    "n.e.c.", "nec", or "n.e.c" at the end of the text.

    Args:
        text: The display text to check.

    Returns:
        True if the text matches NEC patterns, False otherwise.
    """
    nec_patterns = [
        re.compile(r"^other\b", flags=re.IGNORECASE),
        re.compile(r"\bn\.?e\.?c\.?$", flags=re.IGNORECASE),
    ]
    return any(p.search(text.strip()) for p in nec_patterns)


def apply_nec_suggestions_score_scale(
    suggestions: list[Suggestion], scale: float
) -> list[Suggestion]:
    """Apply a score multiplier to NEC (Not Elsewhere Classified) suggestions.

    This function scales the scores of suggestions that are identified as NEC
    entries by the given scale factor, leaving non-NEC suggestions unchanged.
    When scale is 0, NEC suggestions are removed entirely.

    Args:
        suggestions: List of Suggestion objects to potentially scale.
        scale: Multiplier to apply to NEC suggestion scores in range [0, 1].
            A scale of 1.0 leaves NEC scores unchanged. Values in (0, 1.0)
            de-emphasize NEC entries in ranking. A scale of 0.0 removes NEC
            entries from results.

    Returns:
        A new list of Suggestion objects with NEC scores scaled accordingly.
        Non-NEC suggestions are returned as-is. When scale is 0, NEC
        suggestions are excluded from the result.
    """
    if scale == 1.0:
        return suggestions
    if scale == 0.0:
        return [s for s in suggestions if not is_nec_text(s.display_text)]
    scaled_suggestions: list[Suggestion] = []
    for s in suggestions:
        if is_nec_text(s.display_text):
            scaled_suggestions.append(
                Suggestion(
                    display_text=s.display_text,
                    score=s.score * scale,
                    metadata=s.metadata,
                )
            )
        else:
            scaled_suggestions.append(s)
    return scaled_suggestions
