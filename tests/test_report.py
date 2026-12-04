"""compare(), the reports, and the command line. Numbers are worked out in the comments."""
import json

import pytest

from ragmeter import compare, html_report, load_results, make_results, markdown_summary, save_results, score_runs
from ragmeter.cli import main

# 4 questions. Base: 3 hits of 4 = 0.75. Head: "q2" is now missed, so 2 of 4 = 0.50.
QUESTIONS = ["q1", "q2", "q3", "q4"]
BASE_RUNS = [(["a"], {"a"}), (["x", "b"], {"b"}), (["c"], {"c"}), (["x"], {"d"})]
HEAD_RUNS = [(["a"], {"a"}), (["x", "y"], {"b"}), (["c"], {"c"}), (["x"], {"d"})]


def results(runs):
    return make_results({"Rerank": score_runs(runs, k=5, questions=QUESTIONS)}, k=5, label="test")


def test_score_runs_matches_evaluate_and_keeps_questions():
    system = score_runs(BASE_RUNS, k=5, questions=QUESTIONS)
    assert system["scores"]["hit_rate"] == 0.75
    assert system["scores"]["n"] == 4
    assert system["questions"][1]["id"] == "q2"
    assert system["questions"][1]["scores"]["mrr"] == 0.5  # "b" found at rank 2


def test_drop_bigger_than_max_drop_fails():
    result = compare(results(BASE_RUNS), results(HEAD_RUNS), max_drop=0.05, metrics=["hit_rate"])
    row = next(r for r in result["rows"] if r["metric"] == "hit_rate")
    assert row["delta"] == pytest.approx(-0.25)  # 0.50 - 0.75
    assert row["failed"] and not result["passed"]


def test_drop_within_max_drop_passes():
    assert compare(results(BASE_RUNS), results(HEAD_RUNS), max_drop=0.25, metrics=["hit_rate"])["passed"]


def test_drop_equal_to_max_drop_passes_despite_float_error():
    base = make_results({"S": {"scores": {"hit_rate": 0.9, "n": 20}}})
    head = make_results({"S": {"scores": {"hit_rate": 0.85, "n": 20}}})  # 0.9 - 0.85 = 0.0500000001
    assert compare(base, head, max_drop=0.05)["passed"]


def test_ungated_metric_can_drop_without_failing():
    # Only mrr is gated. mrr: base (1 + 0.5 + 1 + 0) / 4 = 0.625, head (1 + 0 + 1 + 0) / 4 = 0.5.
    result = compare(results(BASE_RUNS), results(HEAD_RUNS), max_drop=0.2, metrics=["mrr"])
    assert result["passed"]
    hit = next(r for r in result["rows"] if r["metric"] == "hit_rate")
    assert not hit["gated"] and not hit["failed"]


def test_ungated_system_is_diagnostic_only():
    base = make_results({"A": {"scores": {"hit_rate": 0.9}}, "B": {"scores": {"hit_rate": 0.9}}})
    head = make_results({"A": {"scores": {"hit_rate": 0.9}}, "B": {"scores": {"hit_rate": 0.1}}})
    assert compare(base, head, systems=["A"])["passed"]
    assert not compare(base, head)["passed"]


def test_improvement_passes():
    assert compare(results(HEAD_RUNS), results(BASE_RUNS))["passed"]


def test_missing_gated_metric_fails():
    base = make_results({"S": {"scores": {"hit_rate": 0.9, "mrr": 0.8}}})
    head = make_results({"S": {"scores": {"hit_rate": 0.9}}})
    result = compare(base, head)
    assert not result["passed"]
    assert any("missing" in w for w in result["warnings"])


def test_new_metric_is_not_a_failure():
    base = make_results({"S": {"scores": {"hit_rate": 0.9}}})
    head = make_results({"S": {"scores": {"hit_rate": 0.9, "ndcg": 0.7}}})
    assert compare(base, head)["passed"]


def test_changed_question_set_warns():
    base = make_results({"S": {"scores": {"hit_rate": 0.9, "n": 30}}})
    head = make_results({"S": {"scores": {"hit_rate": 0.9, "n": 58}}})
    assert any("30 -> 58" in w for w in compare(base, head)["warnings"])


def test_changes_list_the_newly_missed_question():
    changes = compare(results(BASE_RUNS), results(HEAD_RUNS))["changes"]["Rerank"]
    assert changes == [{"id": "q2", "question": "q2", "change": "newly missed"}]


def test_markdown_shows_change_in_questions():
    text = markdown_summary(compare(results(BASE_RUNS), results(HEAD_RUNS), metrics=["hit_rate"]))
    assert "FAILED" in text
    assert "-0.250 (-1 q)" in text  # 0.25 x 4 questions = 1 question
    assert "newly missed: q2" in text


def test_html_escapes_and_has_no_script():
    runs = [(["<b>x</b>"], {"a"})]
    page = html_report(make_results({"S": score_runs(runs, k=5, questions=["<script>alert(1)</script>"])}))
    assert "<script>" not in page
    assert "&lt;script&gt;" in page and "&lt;b&gt;x&lt;/b&gt;" in page


def test_save_and_load_round_trip(tmp_path):
    path = tmp_path / "r.json"
    save_results(results(BASE_RUNS), path)
    assert load_results(path)["systems"]["Rerank"]["scores"]["hit_rate"] == 0.75


def test_load_rejects_other_json(tmp_path):
    path = tmp_path / "x.json"
    path.write_text(json.dumps({"hello": 1}))
    with pytest.raises(ValueError):
        load_results(path)


def test_cli_exit_codes_and_files(tmp_path):
    base, head = tmp_path / "base.json", tmp_path / "head.json"
    save_results(results(BASE_RUNS), base)
    save_results(results(HEAD_RUNS), head)
    summary, page = tmp_path / "summary.md", tmp_path / "out" / "report.html"
    args = [str(base), str(head), "--metrics", "hit_rate", "--summary", str(summary), "--html", str(page)]
    assert main(["compare", *args, "--max-drop", "0.05"]) == 1
    assert main(["compare", *args, "--max-drop", "0.30"]) == 0
    assert summary.read_text().count("## ragmeter") == 2  # appended, not overwritten
    assert page.read_text().startswith("<!doctype html>")


def test_cli_missing_baseline(tmp_path):
    head = tmp_path / "head.json"
    save_results(results(HEAD_RUNS), head)
    missing = str(tmp_path / "nope.json")
    assert main(["compare", missing, str(head)]) == 2
    assert main(["compare", missing, str(head), "--missing-baseline-ok"]) == 0


def test_cli_report(tmp_path):
    head = tmp_path / "head.json"
    save_results(results(HEAD_RUNS), head)
    page = tmp_path / "r.html"
    assert main(["report", str(head), "--html", str(page)]) == 0
    assert "Rerank" in page.read_text()


def test_changes_list_rank_moves():
    # q4 still a hit, but the right page moved from rank 1 to rank 2: RR 1.0 -> 0.5.
    base = make_results({"S": score_runs([(["a"], {"a"})], k=5, questions=["q4"])})
    head = make_results({"S": score_runs([(["x", "a"], {"a"})], k=5, questions=["q4"])})
    assert compare(base, head)["changes"]["S"] == [{"id": "q4", "question": "q4", "change": "moved down"}]
