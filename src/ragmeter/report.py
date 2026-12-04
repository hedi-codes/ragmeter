"""Save eval results, compare two runs, and write reports (Markdown and HTML).

A results file is JSON with this shape:

    {
      "ragmeter_version": "0.4.0",
      "created": "2026-11-21T18:00:00+00:00",
      "label": "docs-rag",
      "k": 5,
      "systems": {
        "Hybrid + rerank": {
          "scores": {"hit_rate": 0.93, "mrr": 0.83, ..., "n": 30},
          "questions": [
            {"id": "...", "question": "...", "relevant": [...], "retrieved": [...],
             "scores": {"hit_rate": 1.0, "mrr": 0.5, ...}}
          ]
        }
      }
    }

"questions" is optional. Scores can be any numbers where higher is better, so judge pass rates
fit too, not only retrieval metrics.
"""
import html
import json
from datetime import datetime, timezone
from pathlib import Path

from ragmeter.retrieval import METRICS, evaluate

# Small float slack, so a drop of exactly max_drop passes (0.9 - 0.85 is 0.0500000001 in floats).
EPS = 1e-9


def score_runs(runs, k, questions=None, ids=None):
    """Score one system. runs: one (retrieved, relevant) pair per question.

    questions: optional question texts, in the same order. ids: optional stable ids; by default
    the question text is the id, so a reworded question counts as a new question.
    Returns {"scores": {...}, "questions": [...]}, ready to go under results["systems"][name].
    """
    runs = [(list(retrieved), sorted(set(relevant))) for retrieved, relevant in runs]
    rows = []
    for i, (retrieved, relevant) in enumerate(runs):
        text = questions[i] if questions else ""
        rows.append({
            "id": ids[i] if ids else (text or f"q{i + 1:03d}"),
            "question": text,
            "relevant": relevant,
            "retrieved": retrieved[:k],
            "scores": {name: fn(retrieved, relevant, k) for name, fn in METRICS.items()},
        })
    return {"scores": evaluate(runs, k=k), "questions": rows}


def make_results(systems, k=None, label=""):
    """Wrap {system name: score_runs(...) or {"scores": {...}}} into one results dict."""
    from ragmeter import __version__

    return {
        "ragmeter_version": __version__,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "label": label,
        "k": k,
        "systems": systems,
    }


def save_results(results, path):
    Path(path).write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_results(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data.get("systems"), dict) or not data["systems"]:
        raise ValueError(f"{path}: no 'systems' found. Is this a ragmeter results file?")
    for name, system in data["systems"].items():
        if not isinstance(system.get("scores"), dict):
            raise ValueError(f"{path}: system {name!r} has no 'scores'")
    return data


def _metric_names(scores):
    return [m for m, v in scores.items() if m != "n" and isinstance(v, (int, float))]


def compare(baseline, current, max_drop=0.05, metrics=None, systems=None):
    """Compare two results dicts. A gated score fails if it fell by more than max_drop.

    max_drop is in score units: 0.05 = 5 percentage points of hit rate.
    metrics / systems: which scores are gated. None = all of them. The rest are still shown,
    as diagnostics.
    Returns {"passed", "max_drop", "rows", "warnings", "changes"}.
    """
    rows, warnings, changes = [], [], {}
    base_systems = baseline["systems"]
    cur_systems = current["systems"]

    def gated(system, metric):
        return (systems is None or system in systems) and (metrics is None or metric in metrics)

    for name in list(cur_systems) + [s for s in base_systems if s not in cur_systems]:
        cur = cur_systems.get(name, {}).get("scores", {})
        base = base_systems.get(name, {}).get("scores", {})
        n_cur, n_base = cur.get("n"), base.get("n")
        if cur and base and n_cur != n_base:
            warnings.append(f"{name}: the question set changed ({n_base} -> {n_cur} questions), "
                            "so the two runs are not measured on the same questions.")
        for metric in _metric_names(cur) + [m for m in _metric_names(base) if m not in cur]:
            before, after = base.get(metric), cur.get(metric)
            row = {"system": name, "metric": metric, "baseline": before, "current": after,
                   "delta": None, "n": n_cur or n_base, "gated": gated(name, metric), "failed": False}
            if before is not None and after is not None:
                row["delta"] = after - before
                row["failed"] = row["gated"] and (before - after) > max_drop + EPS
            elif after is None and row["gated"]:
                row["failed"] = True
                warnings.append(f"{name} / {metric} is in the baseline but missing now.")
            rows.append(row)
        changes[name] = _hit_changes(base_systems.get(name, {}), cur_systems.get(name, {}))

    for name in systems or []:
        if name not in cur_systems and name not in base_systems:
            warnings.append(f"Gated system {name!r} is in neither file. Check the name.")
    return {
        "passed": not any(r["failed"] for r in rows),
        "max_drop": max_drop,
        "rows": rows,
        "warnings": warnings,
        "changes": changes,
    }


def _hit_changes(base_system, cur_system):
    """Questions whose result changed between runs, matched by id: the diagnostic behind a drop.

    newly missed / newly found: the hit changed. moved down / moved up: still a hit, but the
    first correct page is at a different rank (reciprocal rank changed).
    """
    before = {q["id"]: q for q in base_system.get("questions", [])}
    out = []
    for q in cur_system.get("questions", []):
        old = before.get(q["id"])
        if old is None:
            continue
        a, b = old["scores"].get("hit_rate"), q["scores"].get("hit_rate")
        ra, rb = old["scores"].get("mrr"), q["scores"].get("mrr")
        if a is not None and b is not None and a != b:
            change = "newly missed" if b < a else "newly found"
        elif ra is not None and rb is not None and abs(ra - rb) > EPS:
            change = "moved down" if rb < ra else "moved up"
        else:
            continue
        out.append({"id": q["id"], "question": q.get("question", ""), "change": change})
    return out


def _fmt(value):
    return "" if value is None else f"{value:.3f}"


def _fmt_delta(row):
    if row["delta"] is None:
        return "new" if row["baseline"] is None else "missing"
    if abs(row["delta"]) <= EPS:
        return "0"
    text = f"{row['delta']:+.3f}"
    if row["metric"] == "hit_rate" and row["n"]:
        # Each question moves a hit rate over n questions by 1/n, so show the change in questions.
        text += f" ({row['delta'] * row['n']:+.0f} q)"
    return text


def markdown_summary(comparison):
    """A short Markdown summary, for the terminal or a GitHub job summary."""
    status = "PASSED" if comparison["passed"] else "FAILED"
    lines = [f"## ragmeter: {status}", "",
             f"A gated score fails if it drops by more than {comparison['max_drop']:.3f}.", ""]
    lines += ["| System | Metric | Baseline | Current | Change | Gate |", "|---|---|---|---|---|---|"]
    for r in comparison["rows"]:
        gate = ("FAIL" if r["failed"] else "ok") if r["gated"] else "-"
        lines.append(f"| {r['system']} | {r['metric']} | {_fmt(r['baseline'])} | "
                     f"{_fmt(r['current'])} | {_fmt_delta(r)} | {gate} |")
    for w in comparison["warnings"]:
        lines += ["", f"Warning: {w}"]
    for name, items in comparison["changes"].items():
        if items:
            counts = ", ".join(f"{sum(i['change'] == c for i in items)} {c}"
                               for c in ("newly missed", "newly found", "moved down", "moved up"))
            lines += ["", f"**{name}**: {counts}."]
            lines += [f"- {i['change']}: {i['question'] or i['id']}" for i in items]
    return "\n".join(lines) + "\n"


CSS = """
:root { --bg:#fff; --fg:#1b1b1f; --muted:#5f6368; --line:#e3e3e8; --head:#f5f5f7;
        --good:#137333; --bad:#c5221f; --good-bg:#e6f4ea; --bad-bg:#fce8e6; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#16161a; --fg:#ececf1; --muted:#a0a0ab; --line:#2e2e36; --head:#1f1f25;
          --good:#81c995; --bad:#f28b82; --good-bg:#1e3326; --bad-bg:#3b1f1e; } }
body { background:var(--bg); color:var(--fg); margin:0 auto; max-width:1100px;
       padding:24px 16px; font:15px/1.5 system-ui, -apple-system, Segoe UI, sans-serif; }
h1 { font-size:24px; margin:0 0 4px; } h2 { font-size:18px; margin:32px 0 8px; }
.meta { color:var(--muted); margin:0 0 16px; }
.status { padding:10px 14px; border-radius:8px; font-weight:600; margin:16px 0; }
.status.pass { background:var(--good-bg); color:var(--good); }
.status.fail { background:var(--bad-bg); color:var(--bad); }
.wrap { overflow-x:auto; }
table { border-collapse:collapse; width:100%; font-variant-numeric:tabular-nums; }
th, td { border-bottom:1px solid var(--line); padding:6px 10px; text-align:left; vertical-align:top; }
th { background:var(--head); font-weight:600; }
td.num { text-align:right; white-space:nowrap; }
.up { color:var(--good); } .down { color:var(--bad); } .muted { color:var(--muted); }
details { margin:8px 0; } summary { cursor:pointer; font-weight:600; }
code { font-size:13px; }
"""


def _e(value):
    return html.escape(str(value))


def _delta_cell(row):
    if row["delta"] is None:
        return f'<td class="num muted">{_e(_fmt_delta(row))}</td>'
    cls = "up" if row["delta"] > EPS else "down" if row["delta"] < -EPS else "muted"
    return f'<td class="num {cls}">{_e(_fmt_delta(row))}</td>'


def html_report(current, comparison=None, title="ragmeter report"):
    """One self-contained HTML page: no JavaScript, no external files."""
    label = current.get("label") or ""
    meta = [f"Created {current.get('created', '')}", f"ragmeter {current.get('ragmeter_version', '')}"]
    if current.get("k"):
        meta.append(f"k = {current['k']}")
    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<title>{_e(title)}</title><style>{CSS}</style></head><body>",
        f"<h1>{_e(title)}{(': ' + _e(label)) if label else ''}</h1>",
        f"<p class='meta'>{_e(' · '.join(meta))}</p>",
    ]

    if comparison:
        ok = comparison["passed"]
        parts.append(f"<div class='status {'pass' if ok else 'fail'}'>"
                     f"{'Passed' if ok else 'Failed'}: a gated score may drop by at most "
                     f"{comparison['max_drop']:.3f}.</div>")
        for w in comparison["warnings"]:
            parts.append(f"<p class='status fail'>Warning: {_e(w)}</p>")
        parts.append("<h2>Scores against the baseline</h2><div class='wrap'><table>"
                     "<tr><th>System</th><th>Metric</th><th>Baseline</th><th>Current</th>"
                     "<th>Change</th><th>Gate</th></tr>")
        for r in comparison["rows"]:
            gate = ("<span class='down'>fail</span>" if r["failed"] else "ok") if r["gated"] \
                else "<span class='muted'>not gated</span>"
            parts.append(f"<tr><td>{_e(r['system'])}</td><td>{_e(r['metric'])}</td>"
                         f"<td class='num'>{_fmt(r['baseline'])}</td>"
                         f"<td class='num'>{_fmt(r['current'])}</td>{_delta_cell(r)}<td>{gate}</td></tr>")
        parts.append("</table></div>")
    else:
        names = []
        for system in current["systems"].values():
            names += [m for m in _metric_names(system["scores"]) if m not in names]
        parts.append("<h2>Scores</h2><div class='wrap'><table><tr><th>System</th><th>n</th>"
                     + "".join(f"<th>{_e(m)}</th>" for m in names) + "</tr>")
        for name, system in current["systems"].items():
            s = system["scores"]
            parts.append(f"<tr><td>{_e(name)}</td><td class='num'>{_e(s.get('n', ''))}</td>"
                         + "".join(f"<td class='num'>{_fmt(s.get(m))}</td>" for m in names) + "</tr>")
        parts.append("</table></div>")

    for name, system in current["systems"].items():
        questions = system.get("questions") or []
        if not questions:
            continue
        changed = {c["id"]: c["change"] for c in (comparison or {}).get("changes", {}).get(name, [])}
        misses = sum(q["scores"].get("hit_rate") == 0 for q in questions)
        parts.append(f"<details{' open' if changed else ''}><summary>{_e(name)}: "
                     f"{len(questions)} questions, {misses} missed, {len(changed)} changed</summary>"
                     "<div class='wrap'><table><tr><th>Question</th><th>Expected</th>"
                     "<th>Retrieved (top k)</th><th>Hit</th><th>RR</th><th>Change</th></tr>")
        # Changed questions first, then misses, so the reason for a drop is at the top.
        order = sorted(questions, key=lambda q: (q["id"] not in changed, q["scores"].get("hit_rate", 1)))
        for q in order:
            relevant = set(q.get("relevant", []))
            retrieved = "<br>".join(
                (f"<b>{i}. {_e(r)}</b>" if r in relevant else f"{i}. {_e(r)}")
                for i, r in enumerate(q.get("retrieved", []), start=1))
            hit = q["scores"].get("hit_rate")
            change = changed.get(q["id"], "")
            cls = "down" if change in ("newly missed", "moved down") else "up" if change else ""
            parts.append(
                f"<tr><td>{_e(q.get('question') or q['id'])}</td>"
                f"<td>{'<br>'.join(_e(r) for r in q.get('relevant', []))}</td><td><code>{retrieved}</code></td>"
                f"<td class='{'up' if hit else 'down'}'>{'yes' if hit else 'no'}</td>"
                f"<td class='num'>{_fmt(q['scores'].get('mrr'))}</td><td class='{cls}'>{_e(change)}</td></tr>")
        parts.append("</table></div></details>")

    parts.append("<p class='meta'>Bold = a correct page. RR = 1 / rank of the first correct page."
                 " Made by ragmeter.</p></body></html>")
    return "\n".join(parts)
