import json
import re


SEED = 42
SOLVER_INSTRUCTION = '\n\nSolve the problem step by step and put your final answer in \\boxed{}.'


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    temp = path.with_suffix('.tmp')
    with temp.open('w') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    temp.replace(path)


def format_prompt(tokenizer, messages, tokenize):
    return tokenizer.apply_chat_template(messages, tokenize=tokenize,
                                         add_generation_prompt=True, enable_thinking=True)


def last_box(text):
    for match in reversed(list(re.finditer(r'\\boxed\s*\{', text))):
        depth, start = 1, match.end()
        for i in range(start, len(text)):
            if i > 0 and text[i - 1] == '\\':
                continue
            if text[i] == '{':
                depth += 1
            elif text[i] == '}':
                depth -= 1
                if depth == 0:
                    return text[start:i].strip()
    return None


def grade(gold, prediction):
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify
    opts = [LatexExtractionConfig(), ExprExtractionConfig()]
    answer = last_box(prediction)
    if answer is not None:
        candidate = f'${answer}$'
    else:
        # A concise answer-only model may provide just the answer or a Final answer line.
        final = re.findall(r'(?:^|\n)\s*(?:\*\*)?\s*(?:final\s+answer|answer)\s*:\s*(.+)',
                           prediction, flags=re.I)
        candidate = final[-1].strip().strip('*').strip() if final else prediction.strip()
        if not final and (len(candidate) > 100 or len(candidate.splitlines()) != 1):
            return False, None
        answer = candidate
    canonical_gold = re.sub(r'\s+', '', gold.strip().strip('$'))
    canonical_pred = re.sub(r'\s+', '', answer.strip().strip('$'))
    if canonical_gold == canonical_pred:
        return True, answer
    gold_cache = parse(f'${gold.strip().strip("$")}$', extraction_config=opts,
                       fallback_mode='no_fallback', parsing_timeout=3)
    pred_cache = parse(candidate, extraction_config=opts, fallback_mode='no_fallback', parsing_timeout=3)
    return bool(gold_cache and pred_cache and verify(gold_cache, pred_cache, timeout_seconds=3)), answer


