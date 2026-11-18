"""LLM-as-judge for RAG answers: one binary pass/fail verdict per criterion, critique first.

The judge does not call any provider itself. You pass `llm`, a function that takes a prompt
string and returns the model's reply string. `ollama_llm()` builds one for a local Ollama model.
"""
import json
import re
import urllib.request

FAITHFULNESS_PROMPT = """You check answers from a documentation assistant.

Criterion: FAITHFULNESS. Is every claim in the answer supported by the sources below?
- Pass: every factual claim, code line, parameter name and version number can be found in, or directly follows from, the sources.
- Pass: the answer says it does not know, and makes no other claims.
- Fail: at least one claim is missing from the sources or contradicts them, even if it is true in general.
- Ignore whether the answer is helpful or complete. Judge support only.

Sources:
{contexts}

Question: {question}

Answer:
{answer}

First write a short critique that names each unsupported claim, or says that all claims are supported.
Then give the verdict. Reply with JSON only, in this shape:
{{"critique": "...", "verdict": "pass" or "fail"}}"""

RELEVANCE_PROMPT = """You check answers from a documentation assistant.

Criterion: RELEVANCE. Does the answer address the question that was asked?
- Pass: the answer responds to what the user asked, without drifting to a different topic.
- Fail: the answer responds to a different question, misses the main point, or only says it does not know.
- Ignore whether the facts are correct or supported. Judge relevance only.

Question: {question}

Answer:
{answer}

First write a short critique that says what the user asked and whether the answer addresses it.
Then give the verdict. Reply with JSON only, in this shape:
{{"critique": "...", "verdict": "pass" or "fail"}}"""

PROMPTS = {"faithfulness": FAITHFULNESS_PROMPT, "relevance": RELEVANCE_PROMPT}
VERDICTS = ("pass", "fail")


def format_contexts(contexts):
    """Number the sources [1], [2], ... the same way the RAG prompt does."""
    return "\n\n".join(f"[{i}] {text}" for i, text in enumerate(contexts, start=1))


def build_judge_prompt(criterion, question, answer, contexts=(), template=None):
    if template is None:
        if criterion not in PROMPTS:
            raise ValueError(f"unknown criterion {criterion!r}, use one of {sorted(PROMPTS)}")
        template = PROMPTS[criterion]
    return template.format(
        question=question, answer=answer, contexts=format_contexts(contexts)
    )


def parse_verdict(reply):
    """Return (verdict, critique) from the judge's reply.

    Tries JSON first. Small models sometimes add text around it, so it then looks for the
    first {...} block, and last for a bare "verdict: pass/fail". Raises ValueError if none work.
    """
    candidates = [reply]
    block = re.search(r"\{.*\}", reply, re.DOTALL)
    if block:
        candidates.append(block.group(0))
    for text in candidates:
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            verdict = str(data.get("verdict", "")).strip().lower()
            if verdict in VERDICTS:
                return verdict, str(data.get("critique", "")).strip()
    match = re.search(r"verdict\W*(pass|fail)", reply, re.IGNORECASE)
    if match:
        return match.group(1).lower(), reply.strip()
    raise ValueError(f"no pass/fail verdict in judge reply: {reply[:200]!r}")


def judge(criterion, question, answer, llm, contexts=(), template=None):
    """Ask the judge once. Returns {"verdict": "pass"|"fail", "critique": str, "raw": str}."""
    reply = llm(build_judge_prompt(criterion, question, answer, contexts, template))
    verdict, critique = parse_verdict(reply)
    return {"verdict": verdict, "critique": critique, "raw": reply}


def ollama_llm(model, url="http://localhost:11434/api/chat", temperature=0.0, timeout=300):
    """A `llm` function for a local Ollama model. Temperature 0 so reruns give the same verdicts."""

    def call(prompt):
        body = json.dumps(
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "format": "json",
                "stream": False,
                "options": {"temperature": temperature},
            }
        ).encode()
        request = urllib.request.Request(
            url, data=body, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())["message"]["content"]

    return call
