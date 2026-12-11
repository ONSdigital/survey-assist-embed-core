"""Shared bootstrap helpers for corpus-bound SAYT classes."""

# pylint: disable=too-few-public-methods, too-many-arguments
# ruff: noqa: PLR0913

import os
from collections.abc import Iterable, Sequence

from survey_assist_embed_core.sayt.core import (
    CleanCorpus,
    SaytGlobalSettings,
    validate_include_tied_suggestions,
    validate_max_suggestions,
    validate_min_chars,
    validate_nec_suggestions_score_scale,
)
from survey_assist_embed_core.sayt.retriever_specs import (
    RetrieverSpec,
    default_retriever_specs,
)
from survey_assist_embed_core.sayt.storage import load_corpus_from_csv
from survey_assist_embed_core.sayt.weight_specs import WeightSpecs, default_weight_specs


class BaseCorpusBound:
    """Shared corpus/retriever bootstrap for SAYT runtime classes."""

    _corpus: CleanCorpus
    _min_chars: int
    _max_suggestions: int
    _include_tied_suggestions: bool
    _nec_suggestions_score_scale: float
    _retriever_specs: tuple[RetrieverSpec, ...]
    _weight_specs: WeightSpecs

    def __init__(
        self,
        corpus: Iterable[tuple[object, object]] | Iterable[str],
        *,
        metadata_lookup: dict[str, dict[str, str]] | None = None,
        retrievers: Sequence[RetrieverSpec] | None = None,
        weights: WeightSpecs | None = None,
        min_chars: int = SaytGlobalSettings().min_chars,
        max_suggestions: int = SaytGlobalSettings().max_suggestions,
        include_tied_suggestions: bool = SaytGlobalSettings().include_tied_suggestions,
        nec_suggestions_score_scale: float = SaytGlobalSettings().nec_suggestions_score_scale,
    ) -> None:
        """Validate and store the shared corpus-bound SAYT configuration."""
        self._corpus = CleanCorpus.from_corpus(
            corpus,
            metadata_lookup=metadata_lookup,
        )
        self._min_chars = validate_min_chars(min_chars)
        self._max_suggestions = validate_max_suggestions(max_suggestions)
        self._include_tied_suggestions = validate_include_tied_suggestions(
            include_tied_suggestions
        )
        self._retriever_specs = tuple(
            default_retriever_specs() if retrievers is None else retrievers
        )
        self._weight_specs = default_weight_specs() if weights is None else weights
        self._nec_suggestions_score_scale = validate_nec_suggestions_score_scale(
            nec_suggestions_score_scale
        )

    @classmethod
    def from_csv[CorpusBoundT: "BaseCorpusBound"](
        cls: type[CorpusBoundT],
        file_path: str | os.PathLike,
        *,
        search_text_col: str = "title",
        display_text_col: str | None = None,
        metadata_cols: Sequence[str] | None = None,
        retrievers: Sequence[RetrieverSpec] | None = None,
        weights: WeightSpecs | None = None,
        min_chars: int = SaytGlobalSettings().min_chars,
        max_suggestions: int = SaytGlobalSettings().max_suggestions,
        include_tied_suggestions: bool = SaytGlobalSettings().include_tied_suggestions,
        nec_suggestions_score_scale: float = SaytGlobalSettings().nec_suggestions_score_scale,
    ) -> CorpusBoundT:
        """Build a corpus-bound SAYT object from CSV input."""
        corpus_rows, metadata_lookup = load_corpus_from_csv(
            file_path,
            search_text_col=search_text_col,
            display_text_col=display_text_col,
            metadata_cols=metadata_cols,
        )
        return cls(
            corpus_rows,
            metadata_lookup=metadata_lookup,
            retrievers=retrievers,
            min_chars=min_chars,
            weights=weights,
            max_suggestions=max_suggestions,
            include_tied_suggestions=include_tied_suggestions,
            nec_suggestions_score_scale=nec_suggestions_score_scale,
        )
