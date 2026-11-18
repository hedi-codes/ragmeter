import pytest

from ragmeter import agreement, build_judge_prompt, judge, parse_verdict, unsupported_code_lines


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


def test_faithfulness_prompt_renders_placeholder_rule_and_examples():
    prompt = build_judge_prompt("faithfulness", "Q?", "A.", ["chunk"])
    assert "{* ../../docs_src/example.py hl[3] *}" in prompt  # braces render once, not doubled
    assert "VERDICT: fail" in prompt and "VERDICT: pass" in prompt


def test_parse_error_shows_end_of_reply():
    reply = '{"critique": "' + "x" * 500 + 'TAIL'
    with pytest.raises(ValueError, match="TAIL"):
        parse_verdict(reply)


def test_ollama_llm_sends_context_size_and_no_format(monkeypatch):
    import io
    import json as _json
    import urllib.request

    from ragmeter import ollama_llm

    sent = {}

    def fake_urlopen(request, timeout):
        sent.update(_json.loads(request.data))
        return io.BytesIO(_json.dumps({"message": {"content": "ok"}}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert ollama_llm("qwen2.5:7b")("hi") == "ok"
    assert sent["options"] == {"temperature": 0.0, "num_ctx": 8192}
    assert "format" not in sent  # plain text by default


# --- v4: plain text verdict line, refusals decided by rule ---

def test_parse_plain_text_last_verdict_line_wins():
    reply = "claim -> [1] 'words'\nThe verdict depends on code.\nother -> UNSUPPORTED\nVERDICT: fail"
    verdict, critique = parse_verdict(reply)
    assert verdict == "fail"
    assert critique.endswith("other -> UNSUPPORTED")


def test_parse_plain_text_survives_double_quotes_in_code():
    reply = 'return {"search": q} -> UNSUPPORTED\nVERDICT: fail'
    assert parse_verdict(reply)[0] == "fail"


@pytest.mark.parametrize("answer", ["I don't know.", "i do not know", "I don\u2019t know!"])
def test_bare_refusal_is_decided_without_llm(answer):
    llm = fake_llm("VERDICT: fail")
    assert judge("faithfulness", "Q?", answer, llm)["verdict"] == "pass"
    assert judge("relevance", "Q?", answer, llm)["verdict"] == "fail"
    assert llm.seen == []


def test_refusal_with_more_text_still_goes_to_llm():
    llm = fake_llm("VERDICT: pass")
    judge("faithfulness", "Q?", "I don't know. The sources cover memory only.", llm, ["c"])
    assert len(llm.seen) == 1


# --- v5: code lines are checked by code ---

PLACEHOLDER_SOURCE = "tutorial/cors.md | Use CORSMiddleware\n{* ../../docs_src/cors/tutorial001_py310.py hl[2] *}"
TOML_SOURCE = 'fastapi-cli.md | Configure\n```toml\n[tool.fastapi]\nentrypoint = "main:app"\n```'


def test_code_next_to_placeholder_is_unsupported():
    answer = "Use it:\n```python\nfrom fastapi.middleware.cors import CORSMiddleware\napp.add_middleware(\n    CORSMiddleware,\n)\n```"
    missing = unsupported_code_lines(answer, [PLACEHOLDER_SOURCE])
    assert "from fastapi.middleware.cors import CORSMiddleware" in missing
    assert ")" not in missing  # bracket-only lines are skipped


def test_code_written_out_in_a_source_is_supported():
    answer = "Like this:\n```toml\n[tool.fastapi]\nentrypoint = 'main:app'\n```"  # quote style differs
    assert unsupported_code_lines(answer, [TOML_SOURCE]) == []


def test_comments_and_answers_without_code_are_ignored():
    answer = "```python\n# open the pool here\n...\n```"
    assert unsupported_code_lines(answer, ["anything"]) == []
    assert unsupported_code_lines("No code at all.", ["anything"]) == []


def test_judge_fails_unsupported_code_without_llm_call():
    llm = fake_llm("VERDICT: pass")
    answer = "```python\ndef lifespan():\n    yield\n```"
    result = judge("faithfulness", "Q?", answer, llm, [PLACEHOLDER_SOURCE])
    assert result["verdict"] == "fail" and "def lifespan():" in result["critique"]
    assert llm.seen == []
    judge("relevance", "Q?", answer, llm, [PLACEHOLDER_SOURCE])  # relevance still asks the LLM
    assert len(llm.seen) == 1
