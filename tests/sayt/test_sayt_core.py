"""Tests for shared SAYT core helpers."""

import pytest

from survey_assist_embed_core.sayt.core import (
    Suggestion,
    apply_nec_suggestions_score_scale,
    is_nec_text,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", False),
        (" \t\n ", False),
        ("Car Wash", False),
        ("Other", True),
        ("oThEr services", True),
        (" \tOther services\n", True),
        ("Other-services", True),
        ("Otherworldly services", False),
        ("Otherwise", False),
        ("Some other services", False),
        ("NEC", True),
        ("Services nec", True),
        ("Services N.E.C.", True),
        ("Services n.e.c", True),
        (" \tServices NeC\n", True),
        ("Services - nec", True),
        ("Services ANEC", False),
        ("NEC services", False),
        ("Services nec extra", False),
        ("Services necessary", False),
    ],
)
def test_is_nec_text(text, expected):
    """Detect NEC wording at the expected boundaries without matching other text."""
    assert is_nec_text(text) is expected


@pytest.mark.parametrize(
    ("scale", "expected"),
    [
        (0.0, [("Car Wash", 0.6)]),
        (
            0.25,
            [("Other services", 0.2), ("Car Wash", 0.6), ("Services NEC", 0.1)],
        ),
        (
            1.0,
            [("Other services", 0.8), ("Car Wash", 0.6), ("Services NEC", 0.4)],
        ),
    ],
)
def test_apply_nec_suggestions_score_scale_preserves_order_and_input(scale, expected):
    """Scale or remove NEC entries without sorting or mutating the input."""
    suggestions = [
        Suggestion(display_text="Other services", score=0.8),
        Suggestion(display_text="Car Wash", score=0.6),
        Suggestion(display_text="Services NEC", score=0.4),
    ]
    original = [suggestion.model_dump() for suggestion in suggestions]

    results = apply_nec_suggestions_score_scale(suggestions, scale)

    assert [result.display_text for result in results] == [text for text, _ in expected]
    assert [result.score for result in results] == pytest.approx(
        [score for _, score in expected]
    )
    assert [suggestion.model_dump() for suggestion in suggestions] == original


@pytest.mark.parametrize(
    ("display_text", "expected_score"),
    [
        ("Other", 0.2),
        ("  oThEr services  ", 0.2),
        ("Services nec", 0.2),
        ("Services N.E.C.", 0.2),
        ("Services n.e.c", 0.2),
        ("  Services NeC  ", 0.2),
        ("Otherworldly services", 0.8),
        ("Some other services", 0.8),
        ("NEC services", 0.8),
        ("Services ANEC", 0.8),
    ],
)
def test_apply_nec_suggestions_score_scale_matches_nec_wording(
    display_text, expected_score
):
    """Recognise NEC wording while leaving non-matching display text unchanged."""
    results = apply_nec_suggestions_score_scale(
        [Suggestion(display_text=display_text, score=0.8)],
        0.25,
    )

    assert len(results) == 1
    assert results[0].display_text == display_text
    assert results[0].score == pytest.approx(expected_score)


@pytest.mark.parametrize("scale", [0.0, 0.25, 1.0])
def test_apply_nec_suggestions_score_scale_handles_empty_input(scale):
    """Return no suggestions when there are no candidates to scale."""
    assert apply_nec_suggestions_score_scale([], scale) == []
