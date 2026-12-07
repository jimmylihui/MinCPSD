"""Reward only the visible final answer, using answer equivalence when applicable."""
import re
from decimal import Decimal
from functools import lru_cache

from experiment import last_box
from luna_student import visible_answer
from score_train_corpus import clean, extract_choices, score


FINAL_LINE = re.compile(r"(?im)^[ \t]*(?:\*\*)?(?:final\s+answer|answer)[ \t]*(?::\*\*|\*\*:|:)[ \t]*([^\n]+)")
DECIMAL = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)")


def canonical(value):
    value = clean(value).replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    return re.sub(r"\s+", "", value).replace("−", "-")


@lru_cache(maxsize=1500)
def choices_for(problem):
    return extract_choices(problem)


@lru_cache(maxsize=50000)
def parse_expression(value):
    from math_verify import LatexExtractionConfig, parse

    return parse(
        f"${value}$", extraction_config=[LatexExtractionConfig()],
        fallback_mode="no_fallback", parsing_timeout=1,
    )


def equivalent_answer(reference, candidate):
    left, right = canonical(reference), canonical(candidate)
    if left == right:
        return True
    if len(candidate) > 150:
        return False
    if DECIMAL.fullmatch(left) and DECIMAL.fullmatch(right):
        return Decimal(left) == Decimal(right)
    from math_verify import verify

    # Compare complete simple expressions. Avoid extracting one member from
    # a long or multipart answer and mistaking it for the entire response.
    if re.search(r"\\(?:begin|text|qquad|quad|boxed)\b|[=,;\n]", candidate):
        return False
    if re.search(r"\\(?:begin|text|qquad|quad|boxed)\b|[=,;\n]", reference):
        return False
    gold, pred = parse_expression(reference), parse_expression(candidate)
    return bool(gold and pred and verify(gold, pred, timeout_seconds=1))


def final_answer(text):
    box = last_box(text)
    if box:
        return box
    matches = FINAL_LINE.findall(text)
    if matches:
        return matches[-1].strip().strip("*$")
    return text if len(text) <= 72 and "\n" not in text else ""


def math_reward(completion, mode, reference, problem):
    answer = visible_answer(completion)
    if not answer:
        return 0.0
    candidate = final_answer(answer)
    if not candidate:
        return 0.0
    if mode == "luna_answer":
        return float(equivalent_answer(reference, candidate))
    if len(candidate) > 300:
        return 0.0
    if DECIMAL.fullmatch(canonical(reference)) and DECIMAL.fullmatch(canonical(candidate)):
        return float(equivalent_answer(reference, candidate))
    return float(bool(score(candidate, reference, choices_for(problem))))


def reward_luna(completions, mode, reference, problem, **kwargs):
    return [
        math_reward(text, kind, ref, question)
        for text, kind, ref, question in zip(
            completions, mode, reference, problem, strict=True
        )
    ]
