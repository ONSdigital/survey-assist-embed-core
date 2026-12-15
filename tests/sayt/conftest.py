"""Shared pytest fixtures for SAYT tests."""

# pylint: disable=redefined-outer-name

import pytest

from survey_assist_embed_core.sayt.retriever_specs import PrefixRetrieverSpec
from survey_assist_embed_core.sayt.suggester import SAYTSuggester
from survey_assist_embed_core.sayt.weight_specs import PrefixWeightSpec, WeightSpecs


@pytest.fixture
def small_corpus_with_codes():
    """Return raw CSV-style code, search, and display values."""
    return [
        ("15489", "Car wash", "Car Wash"),
        ("15489", "Car wash", "CAR WASH (duplicate)"),
        ("64223", "Car waxing", "Car Waxing"),
        ("02423", "Waxing car", "Car Waxing"),
        ("03986", "Carpentry services", "Carpentry services"),
        ("12345", "Dog grooming", "Dog grooming"),
    ]


@pytest.fixture
def small_corpus(small_corpus_with_codes):
    """Return search/display pairs with duplicates for ranking tests."""
    return [
        (search_text, display_text)
        for _, search_text, display_text in small_corpus_with_codes
    ]


@pytest.fixture
def small_corpus_metadata(small_corpus_with_codes):
    """Return metadata separately, keeping the first code per display text."""
    metadata = {}
    for code, _, display_text in small_corpus_with_codes:
        metadata.setdefault(display_text, {"code": code, "source": "test"})
    return metadata


@pytest.fixture
def prefix_suggester(small_corpus):
    """Return the standard prefix-only suggester used by ranking tests."""
    return SAYTSuggester(
        small_corpus,
        min_chars=3,
        retrievers=[PrefixRetrieverSpec()],
        weights=WeightSpecs(specs=[PrefixWeightSpec()]),
    )
