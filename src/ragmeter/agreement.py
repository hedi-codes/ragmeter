"""How often does the judge agree with your own labels?

Your labels are the ground truth. Raw agreement can hide a judge that passes everything, so
this also reports each class on its own (Hamel Husain, "Creating a LLM-as-a-Judge..."):
- TPR (true positive rate): of the answers YOU passed, how many the judge passed.
- TNR (true negative rate): of the answers YOU failed, how many the judge failed.
"""

LABELS = ("pass", "fail")


def _clean(label):
    value = str(label).strip().lower()
    if value not in LABELS:
        raise ValueError(f"label must be 'pass' or 'fail', got {label!r}")
    return value


def agreement(human, judged):
    """Compare two equal-length lists of "pass"/"fail" labels.

    Returns n, agreement, tpr, tnr (None when a class has no examples), the 4 confusion counts,
    and `disagree`: the positions where the two lists differ.
    """
    if len(human) != len(judged):
        raise ValueError(f"{len(human)} human labels but {len(judged)} judge labels")
    if not human:
        raise ValueError("no labels to compare")
    human = [_clean(h) for h in human]
    judged = [_clean(j) for j in judged]

    pairs = list(zip(human, judged))
    tp = sum(h == "pass" and j == "pass" for h, j in pairs)
    fn = sum(h == "pass" and j == "fail" for h, j in pairs)
    tn = sum(h == "fail" and j == "fail" for h, j in pairs)
    fp = sum(h == "fail" and j == "pass" for h, j in pairs)
    return {
        "n": len(pairs),
        "agreement": (tp + tn) / len(pairs),
        "tpr": tp / (tp + fn) if tp + fn else None,
        "tnr": tn / (tn + fp) if tn + fp else None,
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
        "disagree": [i for i, (h, j) in enumerate(pairs) if h != j],
    }
