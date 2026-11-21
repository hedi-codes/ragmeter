import json
from collections import Counter

from ragmeter import (
    QUESTION_SCHEMA,
    build_question_prompt,
    check_question,
    generate_questions,
    longest_copied_run,
    parse_question,
    passages_from_folder,
    plan_questions,
    word_overlap,
    write_question,
)

PASSAGE = (
    "You can declare a query parameter with a maximum length. "
    "Use Query with max_length=50 and FastAPI will validate the data. "
    "If the value is longer, the client gets a clear error."
)


def fake_llm(reply):
    seen = []

    def call(prompt):
        seen.append(prompt)
        return reply

    call.seen = seen
    return call


def make_passages(docs=10, per_doc=3, words=50):
    return [
        {"doc_id": f"page{d}.md", "heading": f"H{i}", "text": " ".join(["word"] * words) + f" {d}-{i}"}
        for d in range(docs)
        for i in range(per_doc)
    ]


# --- passages_from_folder ---

def test_passages_split_at_headings_not_inside_code(tmp_path):
    (tmp_path / "a.md").write_text(
        "# Title\nintro text\n## First\nbody one\n```python\n## not a heading\n```\n### Second\nbody two\n",
        encoding="utf-8",
    )
    passages = passages_from_folder(tmp_path)
    assert [p["heading"] for p in passages] == [None, "First", "Second"]
    assert "## not a heading" in passages[1]["text"]
    assert passages[0]["doc_id"] == "a.md"


# --- plan_questions ---

def test_plan_is_repeatable_and_one_per_doc():
    passages = make_passages(docs=10)
    a = plan_questions(passages, n=6, seed=1)
    b = plan_questions(passages, n=6, seed=1)
    assert a == b
    assert len({item["doc_id"] for item in a}) == 6
    assert [item["id"] for item in a] == ["s01", "s02", "s03", "s04", "s05", "s06"]


def test_plan_spreads_tuples_evenly():
    plan = plan_questions(make_passages(docs=12), n=12)
    combos = Counter((item["style"], item["persona"]) for item in plan)
    assert len(combos) == 6 and set(combos.values()) == {2}


def test_plan_skips_short_passages_and_counts_prose_only():
    code = "```python\n" + "x = 1\n" * 100 + "```"
    passages = [
        {"doc_id": "short.md", "heading": None, "text": "too short"},
        {"doc_id": "code.md", "heading": None, "text": "Example:\n" + code},
        {"doc_id": "ok.md", "heading": None, "text": " ".join(["word"] * 45)},
    ]
    assert [item["doc_id"] for item in plan_questions(passages, n=5)] == ["ok.md"]


def test_plan_allows_second_passage_when_few_docs():
    plan = plan_questions(make_passages(docs=2, per_doc=3), n=5)
    assert len(plan) == 5


# --- checks ---

def test_overlap_and_copied_run():
    assert word_overlap("max_length query parameter", PASSAGE) == 1.0
    assert word_overlap("How do I stop people sending huge search strings?", PASSAGE) < 0.3
    assert longest_copied_run("can I declare a query parameter with a maximum length", PASSAGE) == 8


def test_check_good_question_has_no_problems():
    question = "How can I stop people from sending really long search strings?"
    quote = "Use `Query` with **max_length=50** and FastAPI will validate the data."
    assert check_question(question, quote, PASSAGE) == []


def test_check_finds_each_problem():
    assert check_question("What does max_length do?", "FastAPI checks it twice.", PASSAGE) == ["quote_not_in_passage"]
    assert "mentions_source" in check_question(
        "According to the passage, what is the limit?", "Use Query with max_length=50", PASSAGE)
    assert "copies_passage" in check_question(
        "Can you declare a query parameter with a maximum length?", "Use Query with max_length=50", PASSAGE)


# --- prompt, parsing, generation ---

def test_prompt_contains_passage_style_and_persona():
    prompt = build_question_prompt(PASSAGE, "detail", "beginner")
    assert PASSAGE in prompt and "default value" in prompt and "beginner" in prompt
    assert '{"question": "...", "quote": "..."}' in prompt


def test_parse_question_json_and_errors():
    assert parse_question('{"question": "Why?", "quote": "Because."}') == ("Why?", "Because.")
    assert parse_question('Sure: {"question": "Why?"}') == ("Why?", "")
    for bad in ["no json here", '{"quote": "x"}', '{"question": "  "}']:
        try:
            parse_question(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad!r}")


def test_write_question_adds_checks_and_survives_bad_reply():
    item = {"id": "s01", "doc_id": "q.md", "heading": None, "passage": PASSAGE,
            "style": "paraphrase", "persona": "beginner"}
    good = json.dumps({"question": "How do I limit the length of a query string?",
                       "quote": "Use Query with max_length=50 and FastAPI will validate the data."})
    row = write_question(item, fake_llm(good))
    assert row["problems"] == [] and row["doc_id"] == "q.md" and 0 < row["overlap"] < 1
    bad = write_question(item, fake_llm("I can't help with that."))
    assert bad["problems"] == ["no_question"] and bad["question"] == ""


def test_generate_questions_calls_llm_once_per_question():
    llm = fake_llm('{"question": "Q?", "quote": "word word word word"}')
    rows = generate_questions(make_passages(docs=5), llm, n=4)
    assert len(rows) == 4 and len(llm.seen) == 4


def test_schema_requires_both_fields():
    assert QUESTION_SCHEMA["required"] == ["question", "quote"]
