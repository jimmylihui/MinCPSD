"""Score generated training-set answers against both dataset and SFT targets."""
import argparse
import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import experiment as prior
from luna_student import visible_answer


FONT = r"\\(?:textbf|textrm|text|mathbf|mathrm|mbox|textsf)\s*\{"
LABEL = re.compile(
    FONT + r"\s*(?:\(\s*([A-E])\s*\)|([A-E])(?=\s*[\}.:]))\s*[.:]?\s*\}?"
    r"|\(\s*(?:\$\s*)?(?:\\(?:textbf|text|mathbf|mathrm)\s*\{\s*)?([A-E])\s*\}?\s*\$?\s*\)"
)
UNITS = re.compile(
    r"\s+(?:(?:additional )?workers?|cans?|files?|ounces?|peanuts?|teachers?|"
    r"steps?|sheets?|(?:cubic )?yards?|hours?|cups?|inches per hour|cm(?:\^[23])?|centimeters?|"
    r"feet|minutes?|degrees|dollars?)(?:\s*\([A-E]\))?$", re.I
)


def extract_choices(problem):
    matches = list(LABEL.finditer(problem))
    labels = [next(value for value in match.groups() if value) for match in matches]
    for start in range(len(matches) - 5, -1, -1):
        if labels[start:start + 5] == list("ABCDE"):
            group = matches[start:start + 5]
            ends = [match.start() for match in group[1:]] + [len(problem)]
            return {
                letter: problem[match.end():end].strip()
                for letter, match, end in zip("ABCDE", group, ends, strict=True)
            }
    # Some diagram questions only retain one of their textual choices.
    if len(matches) == 1 and "\n" in problem[:matches[0].start()]:
        match = matches[0]
        return {labels[0]: problem[match.end():].strip()}
    return {}


def choice_and_body(answer):
    text = answer.strip().lstrip("$").strip()
    match = LABEL.match(text)
    if match:
        return next(value for value in match.groups() if value), text[match.end():]
    if re.fullmatch(r"[A-E]\s*[\).:]?", text):
        return text[0], ""
    match = re.match(r"([A-E])[\).:]\s+", text)
    if match:
        return match[1], text[match.end():]
    cleaned = clean(text)
    match = re.fullmatch(r"(?:graph|choice|option)\s+([A-E])", cleaned, flags=re.I)
    if match:
        return match[1].upper(), ""
    for match in reversed(list(LABEL.finditer(cleaned))):
        prefix = cleaned[:match.start()]
        suffix = cleaned[match.end():]
        if not suffix.strip() and (re.search(r"\d", prefix) or re.search(r"\bchoice\s*$", prefix, re.I)):
            return next(value for value in match.groups() if value), prefix
    return None, text


def clean(text):
    text = re.sub(r"\\(?:qquad|quad|hspace\{[^}]*\}|displaystyle|left|right)\b|\\[,;! ]", " ", text)
    text = re.sub(FONT + r"([^{}]*)\}", r"\1", text)
    text = re.sub(r"\{?\\small\s*([AP]M)\}?", r"\1", text, flags=re.I)
    text = re.sub(r"(?<=\d)(?:\{,\}|,)(?=\d{3}\b)", "", text)
    text = re.sub(r"^[\s$~}]+|[\s$~.,;]+$", "", text)
    text = text.rstrip("\\").rstrip()
    return UNITS.sub("", re.sub(r"\s+", " ", text))


@lru_cache(maxsize=4096)
def equivalent(left, right):
    left, right = clean(left), clean(right)
    if not left or not right:
        return False
    if re.sub(r"\s+", "", left).casefold() == re.sub(r"\s+", "", right).casefold():
        return True
    if {left.casefold(), right.casefold()} == {"forty billion", "40000000000"}:
        return True
    return prior.grade(right, rf"\boxed{{{left}}}")[0]


def score(prediction, reference, choices):
    if not prediction:
        return False
    p_label, p_value = choice_and_body(prediction)
    r_label, r_value = choice_and_body(reference)
    if p_label and r_label:
        return p_label == r_label
    if p_label:
        p_value = choices.get(p_label) or p_value
        if not clean(p_value):
            return None
    if r_label:
        r_value = choices.get(r_label) or r_value
        if not clean(r_value):
            return None
    if equivalent(p_value, r_value):
        return True
    p_clean, r_clean = clean(p_value), clean(r_value)
    if ("=" in p_clean) != ("=" in r_clean):
        equation, scalar = (p_clean, r_clean) if "=" in p_clean else (r_clean, p_clean)
        if re.search(r"\d", scalar) and not re.search(r"\\(?:leq|geq|neq)|[<>]", equation):
            return any(equivalent(part, scalar) for part in equation.split("=") if re.search(r"\d", part))
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    corpus, predictions = map(prior.read_jsonl, (args.corpus, args.predictions))
    assert len(corpus) == len(predictions) == 456
    assert [row["id"] for row in corpus] == [row["id"] for row in predictions]
    recorded = []
    for row, pred in zip(corpus, predictions, strict=True):
        text = visible_answer(pred["output"])
        answer = prior.last_box(text)
        if answer is None and text:
            _, answer = prior.grade(row["dataset_answer"], text)
        choices = extract_choices(row["problem"])
        recorded.append({
            "id": row["id"], "dataset_answer": row["dataset_answer"], "luna_target": row["answer"],
            "student_answer": answer, "choices": choices,
            "dataset_correct": score(answer, row["dataset_answer"], choices),
            "luna_agreement": score(answer, row["answer"], choices),
            "luna_dataset_correct": score(row["answer"], row["dataset_answer"], choices),
            "tokens": pred["tokens"], "truncated": pred["finish_reason"] == "length",
        })
    for key in ("dataset_correct", "luna_agreement", "luna_dataset_correct"):
        print(key, dict(Counter(row[key] for row in recorded)), flush=True)
    prior.write_jsonl(args.output, recorded)


if __name__ == "__main__":
    main()
