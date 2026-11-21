"""Synthetic test questions: an LLM reads one passage and writes a question that it answers.

The passage's document becomes the expected answer, so the label comes for free.
Three checks run as plain code, because a generated question can be wrong in known ways:
the quote that should answer it is not in the passage, it mentions "the passage" (a real
user never saw it), or it copies a long run of words from the passage (too easy to find).
Every question is still meant to be reviewed by a person before it is used.

Variety comes from dimensions, not from luck: code gives each question one style and one
persona (a "tuple"), spread evenly, and the LLM only writes the words.

Like the judge, the generator does not call a provider itself. Pass `llm`, a function that
takes a prompt string and returns the reply string, for example
`ollama_llm("qwen2.5:7b", format=QUESTION_SCHEMA)`.
"""
import json
import random
import re
from pathlib import Path

STYLES = {
    "paraphrase": (
        "Describe the user's situation or goal in everyday words. Do not use the function "
        "names, parameter names or headings from the passage."
    ),
    "keyword": (
        "A short, search-style question that names the main technical term from the passage, "
        "the way someone types into a search box."
    ),
    "detail": (
        "Ask about one specific detail the passage states: a default value, a parameter name, "
        "a version, a limit, or an exact behavior."
    ),
}

PERSONAS = {
    "beginner": "a beginner who just started with the library and does not know its terms yet",
    "experienced": "an experienced developer who knows the library and wants a precise answer",
}

QUESTION_PROMPT = """You write test questions for a documentation search engine.

Read the passage. Write ONE question that a real user could ask and that this passage answers.

The user is {persona}.
Question style: {style}

Rules:
- The passage alone must be enough to answer the question.
- Write it the way people ask questions online: one sentence, not too formal, not too short, not too long.
- Never mention "the passage", "the document", "the text" or "the section". The user has never seen it.
- Use as few words from the passage as you can. Never copy a whole phrase.
- Then copy, word for word, the one sentence (or code line) from the passage that answers the question. This is the "quote".

Passage:
\"\"\"
{passage}
\"\"\"

Reply in JSON: {{"question": "...", "quote": "..."}}"""

# Ollama structured output: the reply must have both fields (see ollama_llm(format=...)).
QUESTION_SCHEMA = {
    "type": "object",
    "properties": {"question": {"type": "string"}, "quote": {"type": "string"}},
    "required": ["question", "quote"],
}

STOPWORDS = set(
    "a an and are as at be but by can do does for from how i if in into is it its me my "
    "of on or so that the then there this to use using want what when where which while "
    "who why will with without you your yours".split()
)
MENTIONS_SOURCE = re.compile(
    r"\b(the|this|that) (passage|document|text|section|excerpt|snippet)\b|\baccording to\b",
    re.IGNORECASE,
)
FENCE = re.compile(r"```.*?```", re.DOTALL)
HEADING = re.compile(r"^#{2,3} (.*)$")
COPY_LIMIT = 6  # this many words in a row, copied from the passage, is too easy to search for


# --- passages ---

def prose_words(text):
    """Number of words outside ``` code blocks."""
    return len(FENCE.sub(" ", text).split())


def passages_from_folder(folder, pattern="**/*.md"):
    """Split every matching file at ## and ### headings (not inside code blocks).

    Returns [{"doc_id": path relative to folder, "heading": str or None, "text": str}].
    If you already have chunks (for example in a database), skip this and pass those instead.
    """
    folder = Path(folder)
    passages = []
    for path in sorted(folder.glob(pattern)):
        doc_id = str(path.relative_to(folder))
        heading, lines, in_code = None, [], False
        for line in path.read_text(encoding="utf-8").splitlines() + ["## (end)"]:
            if line.startswith("```"):
                in_code = not in_code
            match = None if in_code else HEADING.match(line)
            if match:
                text = "\n".join(lines).strip()
                if text:
                    passages.append({"doc_id": doc_id, "heading": heading, "text": text})
                heading, lines = match.group(1).strip(), []
            else:
                lines.append(line)
    return passages


def plan_questions(passages, n=40, seed=42, styles=None, personas=None, min_words=40,
                   one_per_doc=True):
    """Pick n passages and give each one a (style, persona) tuple. No LLM call.

    The same inputs and seed always give the same plan, so a run can stop and resume.
    Passages with fewer than min_words words outside code are skipped (too little to ask about).
    one_per_doc: at most one question per document while there are enough documents.
    Returns [{"id": "s01", "doc_id", "heading", "passage", "style", "persona"}].
    """
    styles = list(styles or STYLES)
    personas = list(personas or PERSONAS)
    pool = [p for p in passages if prose_words(p["text"]) >= min_words]
    random.Random(seed).shuffle(pool)

    picked, seen = [], set()
    for p in pool:
        if not one_per_doc or p["doc_id"] not in seen:
            picked.append(p)
            seen.add(p["doc_id"])
    if len(picked) < n:  # fewer documents than questions: allow a second passage per document
        picked += [p for p in pool if p not in picked]
    picked = picked[:n]

    plan = []
    for i, p in enumerate(picked):
        plan.append({
            "id": f"s{i + 1:02d}",
            "doc_id": p["doc_id"],
            "heading": p.get("heading"),
            "passage": p["text"],
            # every style with every persona, as evenly as n allows
            "style": styles[i % len(styles)],
            "persona": personas[(i // len(styles)) % len(personas)],
        })
    return plan


# --- one question ---

def build_question_prompt(passage, style, persona, template=None):
    return (template or QUESTION_PROMPT).format(
        passage=passage, style=STYLES.get(style, style), persona=PERSONAS.get(persona, persona)
    )


def parse_question(reply):
    """Return (question, quote) from a JSON reply. Raises ValueError if there is no question."""
    block = re.search(r"\{.*\}", reply, re.DOTALL)
    data = None
    if block:
        try:
            data = json.loads(block.group(0))
        except json.JSONDecodeError:
            data = None
    if not isinstance(data, dict) or not str(data.get("question", "")).strip():
        raise ValueError(f"no question in reply: {reply[:200]!r}")
    return str(data["question"]).strip(), str(data.get("quote", "")).strip()


def _words(text):
    return re.findall(r"[a-z0-9_]+", text.lower())


def _normalize(text):
    """Ignore case, whitespace, quote style and Markdown marks (* ` _) when comparing."""
    text = text.lower().replace("’", "'").replace("'", '"')
    return " ".join(re.sub(r"[*`]", "", text).split())


def word_overlap(question, text):
    """Share of the question's content words (not stopwords) that also appear in text, 0 to 1.

    A rough "how easy is this for keyword search" number. Real users usually score lower
    than generated questions, because they do not know the docs' words.
    """
    content = [w for w in _words(question) if w not in STOPWORDS]
    if not content:
        return 0.0
    vocabulary = set(_words(text))
    return sum(w in vocabulary for w in content) / len(content)


def longest_copied_run(question, text):
    """Length of the longest run of words that appears in the same order in both."""
    q, t = _words(question), _words(text)
    best = 0
    previous = [0] * (len(t) + 1)
    for i in range(1, len(q) + 1):
        current = [0] * (len(t) + 1)
        for j in range(1, len(t) + 1):
            if q[i - 1] == t[j - 1]:
                current[j] = previous[j - 1] + 1
                best = max(best, current[j])
        previous = current
    return best


def check_question(question, quote, passage):
    """Rule-based checks. Returns a list of problems (empty = no problem found).

    quote_not_in_passage: the sentence that should answer the question is not in the passage
        (missing, invented or changed), so the question may not be answerable from it.
    mentions_source: talks about "the passage" or "the document", which no real user would.
    copies_passage: COPY_LIMIT or more words in a row come straight from the passage.
    """
    problems = []
    if len(quote) < 10 or _normalize(quote) not in _normalize(passage):
        problems.append("quote_not_in_passage")
    if MENTIONS_SOURCE.search(question):
        problems.append("mentions_source")
    if longest_copied_run(question, passage) >= COPY_LIMIT:
        problems.append("copies_passage")
    return problems


def write_question(item, llm, template=None):
    """Run the LLM for one planned item. Returns the item plus question, quote, overlap, problems."""
    prompt = build_question_prompt(item["passage"], item["style"], item["persona"], template)
    reply = llm(prompt)
    try:
        question, quote = parse_question(reply)
    except ValueError:
        return {**item, "question": "", "quote": "", "overlap": 0.0,
                "problems": ["no_question"], "raw": reply}
    return {
        **item,
        "question": question,
        "quote": quote,
        "overlap": round(word_overlap(question, item["passage"]), 2),
        "problems": check_question(question, quote, item["passage"]),
        "raw": reply,
    }


def generate_questions(passages, llm, n=40, seed=42, **plan_options):
    """Plan n questions and write each one. Returns a list of results (see write_question)."""
    return [write_question(item, llm) for item in plan_questions(passages, n, seed, **plan_options)]
