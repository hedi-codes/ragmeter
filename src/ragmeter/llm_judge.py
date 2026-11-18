"""LLM-as-judge for RAG answers: one binary pass/fail verdict per criterion, critique first.

The judge does not call any provider itself. You pass `llm`, a function that takes a prompt
string and returns the model's reply string. `ollama_llm()` builds one for a local Ollama model.

The judge writes its check as plain text and ends with a line "VERDICT: pass" or "VERDICT: fail".
"""
import json
import re
import urllib.request

# Prompt history (measured on the docs-rag dev set, 20 examples):
# v1 (7b): agreement 65%, TPR 90%, TNR 40%. Wrote "All claims are supported" without checking,
#     missed invented code next to {* docs_src *} placeholders, failed an honest "I don't know".
# v2 (7b): claim by claim, code counts, placeholders support nothing, 2 worked examples.
#     68%, TPR 90%, TNR 44%. Still marked almost every claim "-> [n]", treated a code block as one
#     claim, copied example code into a critique, failed "I don't know"; one reply lost its
#     verdict because an unescaped " inside the JSON critique closed the object early.
# v3: copy words from the source as evidence, code line by line, opposite = unsupported.
#     7b 70% (TPR 80%, TNR 60%); 14b 70% (TPR 70%, TNR 70%). 3 of 12 misses were critiques cut
#     off at a " in quoted code (JSON again). 14b became too literal ("you don't have to rename
#     anything" marked unsupported); both still failed a bare "I don't know".
# v4: plain text + final VERDICT line (no JSON to break), a claim that directly follows from a
#     source is supported, a bare "I don't know" is decided by code before any LLM call.
#     7b 70% (TPR 90%, TNR 50%); 14b 75% (TPR 90%, TNR 60%). Most misses were still code
#     answers: the 7b even invented source quotes for code, the 14b skipped code lines.
# v5 (no prompt change): code lines are checked by code, not by the LLM. Any line in a ```
#     block that is not written out in a source fails the answer before the LLM is called.
FAITHFULNESS_PROMPT = """You check answers from a documentation assistant against the sources it was given.

Criterion: FAITHFULNESS. Is every claim in the answer supported by the sources?

How to check:
1. Only the answer has claims. The question is not a claim.
2. Split the answer into claims. Each sentence that states a fact is a claim. In code, every import line, function definition, function call, parameter name and value is its own claim. Never treat a whole code block as one claim.
3. For each claim, find the source sentence that says the same thing, in the same or other words, or that the claim directly follows from. Copy a few of its words. Write: claim -> [n] 'copied words'. If no source sentence says it or directly leads to it, write: claim -> UNSUPPORTED.
4. If any claim is UNSUPPORTED, the verdict is fail. Otherwise the verdict is pass.

Rules:
- Only the sources count. A claim that is true in general but missing from the sources is UNSUPPORTED.
- A line like {{* ../../docs_src/example.py hl[3] *}} is a placeholder, not code. It supports no code at all. Code in the answer is supported only if the same code is written out in a source.
- If a source says the opposite of a claim, the claim is UNSUPPORTED. Example: the source says FastAPI won't check something, and the answer says it will.
- A claim that cites a source but changes its meaning is UNSUPPORTED.
- A claim that directly follows from a source is supported. Example: the source says the default value is 10, so "if you don't pass it, you get 10" is supported.
- Wrong or missing citation numbers do not matter. Check each claim against all the sources.
- "I don't know" is not a claim, so skip it. Statements about the sources themselves, such as "the sources do not mention X", are supported if they are true for these sources.
- Leaving something out is not a failure. Judge only what the answer says.

=== Worked example 1 (not the task) ===
Sources:
[1] Declare the type of a path parameter with standard Python type annotations.
{{* ../../docs_src/path_params/tutorial002.py hl[7] *}}
Answer: Annotate the parameter with a type [1]. For example: async def read_item(item_id: int): return item_id
Check:
Annotate the parameter with a type -> [1] 'with standard Python type annotations'.
async def read_item -> UNSUPPORTED, [1] has only a placeholder.
item_id: int -> UNSUPPORTED, same reason.
return item_id -> UNSUPPORTED, same reason.
VERDICT: fail

=== Worked example 2 (not the task) ===
Sources:
[1] Cookie parameters are declared the same way as Query and Path parameters.
[2] You need to use Cookie, otherwise the parameters would be read as query parameters.
Answer: Declare it like a query parameter, but use Cookie [1]. Without Cookie it is read as a query parameter [1].
Check:
Declare it like a query parameter but use Cookie -> [1] 'declared the same way as Query' and [2] 'You need to use Cookie'.
Without Cookie it is read as a query parameter -> [2] 'would be read as query parameters'. The answer cites [1], which does not matter.
VERDICT: pass

=== End of examples. The task starts here. ===

Sources:
{contexts}

Question: {question}

Answer:
{answer}

Write the claim-by-claim check, one claim per line. Then end with one last line, exactly
VERDICT: pass
or
VERDICT: fail"""

RELEVANCE_PROMPT = """You check answers from a documentation assistant.

Criterion: RELEVANCE. Does the answer address the question that was asked?
- Pass: the answer responds to what the user asked, without drifting to a different topic.
- Fail: the answer responds to a different question, misses the main point, or only says it does not know.
- Ignore whether the facts are correct or supported. Judge relevance only.

Question: {question}

Answer:
{answer}

First write a short critique that says what the user asked and whether the answer addresses it.
Then end with one last line, exactly
VERDICT: pass
or
VERDICT: fail"""

PROMPTS = {"faithfulness": FAITHFULNESS_PROMPT, "relevance": RELEVANCE_PROMPT}
VERDICTS = ("pass", "fail")

# A bare "I don't know" is decided by code, from the labeling rules: it makes no claims, so it
# is faithful, and it gives no answer, so it is not relevant. No LLM call needed.
REFUSALS = {"i dont know", "i do not know"}
REFUSAL_VERDICTS = {"faithfulness": "pass", "relevance": "fail"}


def is_refusal(answer):
    """True when the whole answer is just "I don't know" (case and punctuation ignored)."""
    words = re.sub(r"[^a-z ]", "", answer.lower().replace("’", "'").replace("'", ""))
    return " ".join(words.split()) in REFUSALS


CODE_BLOCK = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
TRIVIAL_LINE = re.compile(r"^[\s()\[\]{},.:;]*$|^\.\.\.$|^#")


def _normalize(text):
    """Ignore whitespace and quote style when comparing code."""
    return " ".join(text.replace("'", '"').split())


def unsupported_code_lines(answer, contexts):
    """Lines in the answer's ``` code blocks that are not written out in any source.

    Blank lines, comment lines, lines of only brackets and "..." are skipped, and a trailing
    "# comment" is ignored. A {* docs_src *} placeholder contains no code, so it matches nothing.
    """
    sources = _normalize("\n".join(contexts))
    missing = []
    for block in CODE_BLOCK.findall(answer):
        for line in block.splitlines():
            code = line.split("  #")[0].split(" # ")[0].strip()
            if code and not TRIVIAL_LINE.match(code) and _normalize(code) not in sources:
                missing.append(code)
    return missing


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

    Main format: the check as text, then a last line "VERDICT: pass" or "VERDICT: fail".
    The LAST verdict line wins, and the critique is the text before it.
    A JSON reply {"critique": ..., "verdict": ...} is also accepted.
    Raises ValueError if there is no verdict.
    """
    matches = list(re.finditer(r"verdict\W{0,3}(pass|fail)\b", reply, re.IGNORECASE))
    if matches:
        last = matches[-1]
        return last.group(1).lower(), reply[: last.start()].strip()
    block = re.search(r"\{.*\}", reply, re.DOTALL)
    if block:
        try:
            data = json.loads(block.group(0))
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict):
            verdict = str(data.get("verdict", "")).strip().lower()
            if verdict in VERDICTS:
                return verdict, str(data.get("critique", "")).strip()
    raise ValueError(
        f"no pass/fail verdict in judge reply ({len(reply)} chars). "
        f"Start: {reply[:150]!r} ... End: {reply[-150:]!r}"
    )


def judge(criterion, question, answer, llm, contexts=(), template=None):
    """Ask the judge once. Returns {"verdict": "pass"|"fail", "critique": str, "raw": str}."""
    if criterion in REFUSAL_VERDICTS and is_refusal(answer):
        return {
            "verdict": REFUSAL_VERDICTS[criterion],
            "critique": "The answer only says it does not know (decided by rule, no LLM call).",
            "raw": "",
        }
    if criterion == "faithfulness":
        missing = unsupported_code_lines(answer, contexts)
        if missing:
            shown = "; ".join(missing[:5]) + ("; ..." if len(missing) > 5 else "")
            return {
                "verdict": "fail",
                "critique": f"Code not in any source (decided by rule, no LLM call): {shown}",
                "raw": "",
            }
    reply = llm(build_judge_prompt(criterion, question, answer, contexts, template))
    verdict, critique = parse_verdict(reply)
    return {"verdict": verdict, "critique": critique, "raw": reply}


def ollama_llm(
    model,
    url="http://localhost:11434/api/chat",
    temperature=0.0,
    num_ctx=8192,
    format=None,
    timeout=600,
):
    """A `llm` function for a local Ollama model. Temperature 0 so reruns give the same verdicts.

    num_ctx is the context window in tokens. A judge prompt with 5 sources needs about 3,000 to
    4,000 tokens, and Ollama drops the START of a prompt that does not fit.
    format: None for plain text (the judge's format), or "json" / a JSON schema if you need it.
    """

    def call(prompt):
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": temperature, "num_ctx": num_ctx},
        }
        if format is not None:
            payload["format"] = format
        request = urllib.request.Request(
            url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())["message"]["content"]

    return call
