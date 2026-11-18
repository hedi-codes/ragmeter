import pytest

from ragmeter import agreement, build_judge_prompt, judge, parse_verdict


def fake_llm(reply):
    """A stand-in for a real model: remembers the prompt, returns a fixed reply."""
    seen = []

    def call(prompt):
        seen.append(prompt)
        return reply

    call.seen = seen
    return call


# --- parse_verdict ---

def test_parse_clean_json():
    assert parse_verdict('{"critique": "all supported", "verdict": "pass"}') == ("pass", "all supported")


def test_parse_json_inside_extra_text():
    reply = 'Sure! {"critique": "port 8000 not in sources", "verdict": "FAIL"} Hope this helps.'
    assert parse_verdict(reply) == ("fail", "port 8000 not in sources")


def test_parse_plain_text_fallback():
    verdict, _ = parse_verdict("The claim is unsupported.\nVerdict: fail")
    assert verdict == "fail"


def test_parse_no_verdict_raises():
    with pytest.raises(ValueError):
        parse_verdict('{"critique": "hmm", "verdict": "maybe"}')


# --- prompts ---

def test_faithfulness_prompt_numbers_sources():
    prompt = build_judge_prompt("faithfulness", "Q?", "A.", ["first chunk", "second chunk"])
    assert "[1] first chunk" in prompt and "[2] second chunk" in prompt
    assert "Question: Q?" in prompt


def test_relevance_prompt_has_no_sources():
    prompt = build_judge_prompt("relevance", "Q?", "A.", ["secret chunk"])
    assert "secret chunk" not in prompt


def test_unknown_criterion_raises():
    with pytest.raises(ValueError):
        build_judge_prompt("tone", "Q?", "A.")


def test_custom_template():
    prompt = build_judge_prompt("faithfulness", "Q?", "A.", template="{question}|{answer}")
    assert prompt == "Q?|A."


# --- judge ---

def test_judge_calls_llm_once_and_returns_verdict():
    llm = fake_llm('{"critique": "ok", "verdict": "pass"}')
    result = judge("faithfulness", "How do I add CORS?", "Use CORSMiddleware [1].", llm, ["CORSMiddleware ..."])
    assert result["verdict"] == "pass"
    assert len(llm.seen) == 1
    assert "CORSMiddleware ..." in llm.seen[0]


# --- agreement ---

def test_agreement_counts():
    human = ["pass", "pass", "fail", "fail", "pass"]
    judged = ["pass", "fail", "fail", "pass", "pass"]
    result = agreement(human, judged)
    assert result["agreement"] == pytest.approx(3 / 5)
    assert result["tpr"] == pytest.approx(2 / 3)
    assert result["tnr"] == pytest.approx(1 / 2)
    assert (result["tp"], result["fn"], result["tn"], result["fp"]) == (2, 1, 1, 1)
    assert result["disagree"] == [1, 3]


def test_judge_that_passes_everything_looks_good_on_agreement_only():
    human = ["pass"] * 9 + ["fail"]
    judged = ["pass"] * 10
    result = agreement(human, judged)
    assert result["agreement"] == pytest.approx(0.9)
    assert result["tnr"] == 0.0  # it never catches a failure


def test_agreement_no_fails_gives_none_tnr():
    assert agreement(["pass"], ["pass"])["tnr"] is None


def test_agreement_accepts_case_and_spaces():
    assert agreement([" Pass"], ["PASS "])["agreement"] == 1.0


def test_agreement_bad_label_raises():
    with pytest.raises(ValueError):
        agreement(["pass"], ["yes"])


def test_agreement_length_mismatch_raises():
    with pytest.raises(ValueError):
        agreement(["pass", "fail"], ["pass"])
