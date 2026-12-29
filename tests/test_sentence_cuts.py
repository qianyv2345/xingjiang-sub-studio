"""User-visible English cut rules and timestamp fidelity."""

from copy import deepcopy

import pytest

from drama_studio.align.engine import _apply_padding_and_merge
from drama_studio.models import CharTimestamp, SubtitleCue, SubtitleTemplate
from drama_studio.nlp.punctuation import sentence_ends, single_ending_display
from drama_studio.nlp.segmenter import (
    build_unit_tokens, enforce_sentence_breaks, segment_tokens_dp, split_cue, verify_text_integrity,
)


@pytest.mark.parametrize("text, expected", [
    ("I... I was only joking!", ["I…", "I was only joking!"]),
    ("Wait……Mother?!", ["Wait…", "Mother?"]),
    ("I lied. The ring is fake.", ["I lied.", "The ring is fake."]),
    ("…Fine.", ["Fine."]),
    ("Hey, come here!", ["Hey, come here!"]),
    ("Dr. Lee, it's 3.14!", ["Dr. Lee, it's 3.14!"]),
    ("Yes! No? Go.", ["Yes!", "No?", "Go."]),
    ('"Go!" She left.', ['"Go!"', "She left."]),
])
def test_english_endings(text, expected):
    template = SubtitleTemplate.preset_english_default()
    tokens = build_unit_tokens(text, [], fallback_start_ms=100, fallback_end_ms=3600, language="en")
    result = [segment[2] for segment in segment_tokens_dp(tokens, template)]
    assert result == expected
    assert all(len(sentence_ends(line)) <= 1 for line in result)


def test_fallback_and_merge_respect_template():
    t = SubtitleTemplate.from_dict(dict(template_id="old", name="old project", language="en"))
    assert t.single_sentence
    cue = SubtitleCue(1, 0, 2000, "Yes. No? Go!")
    parts = enforce_sentence_breaks([deepcopy(cue)], t)
    assert [c.effective_text for c in parts] == ["Yes.", "No?", "Go!"]
    assert verify_text_integrity([cue], parts)[0]
    assert len(_apply_padding_and_merge(parts, t, 2500)) == 3
    t.single_sentence = False
    assert enforce_sentence_breaks([cue], t) == [cue]
    assert single_ending_display("U.S. Army, $3.14?!") == "U.S. Army, $3.14?"


def test_exact_time_and_word_cut_preserve_metadata():
    t = SubtitleTemplate.preset_english_portrait()
    cue = SubtitleCue(5, 17872, 19115, "I…… I was only joking!", turn_id=7, source_cue_indices=[6])
    cue.char_timings = [CharTimestamp("I", 17955, 18355)] + [
        CharTimestamp(ch, 18355 + i * 50, 18405 + i * 50) for i, ch in enumerate("Iwasonlyjoking")
    ]
    a, b = split_cue(cue, t, 18073)
    assert (a.end_ms, b.start_ms) == (18072, 18073)
    assert (a.effective_text, b.effective_text) == ("I……", "I was only joking!")
    assert a.char_timings + b.char_timings == cue.char_timings
    assert a.turn_id == b.turn_id == 7 and a.source_cue_indices == b.source_cue_indices == [6]
    with pytest.raises(ValueError):
        split_cue(cue, t, 17873)
    with pytest.raises(ValueError):
        split_cue(SubtitleCue(1, 0, 1000, "don't"), t, 500)
