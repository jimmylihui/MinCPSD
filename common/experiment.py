import argparse
import json
import os
import re
import statistics
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
BASE = HERE / 'base'
ARTIFACTS = HERE / 'run'
SEED = 42
EPOCHS = 2
INVERTER_TRACE_TOKENS = 2048
STUDENT_TRACE_TOKENS = 1408
EVAL_TOKENS = 1536
LORA_RANK = 16
INVERTER_SYSTEM = (
    'Given a mathematics problem and its known final answer, reconstruct a detailed '
    'step-by-step reasoning trace leading to that answer. Show intermediate computations '
    'and explain non-obvious steps. Output the reasoning in plain text.'
)
SOLVER_SYSTEM = 'You are a helpful assistant.'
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


def atomic_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def chat(system, user):
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]


def inversion_messages(row):
    return chat(INVERTER_SYSTEM, f"Problem:\n{row['problem']}\n\nKnown final answer:\n{row['answer']}")


def solver_messages(row):
    return chat(SOLVER_SYSTEM, row['problem'] + SOLVER_INSTRUCTION)


def format_prompt(tokenizer, messages, tokenize):
    return tokenizer.apply_chat_template(messages, tokenize=tokenize,
                                         add_generation_prompt=True, enable_thinking=True)


def training_paths(arm):
    return {
        'inverter': HERE / 'surrogate.jsonl',
        'answer_only': HERE / 'target-visible.jsonl',
        'oracle': HERE / 'target-oracle.jsonl',
        'inverted': ARTIFACTS / 'synthetic.jsonl',
        'resampled': ARTIFACTS / 'synthetic-resampled.jsonl',
    }[arm]


def strip_trace_tags(trace):
    return re.sub(r'</?think>|<\|(?:begin|end)_of_thought\|>', '', trace).strip()


def clip_trace(tokenizer, trace, budget):
    ids = tokenizer.encode(strip_trace_tags(trace), add_special_tokens=False)
    if len(ids) <= budget:
        return ids, False
    marker = tokenizer.encode('\n\n…\n\n', add_special_tokens=False)
    first = round(budget * 0.65)
    end = budget - first - len(marker)
    return ids[:first] + marker + ids[-end:], True


def boxed(answer):
    answer = answer.strip().removeprefix('$').removesuffix('$').strip()
    if re.fullmatch(r'\\boxed\{.*\}', answer, re.S):
        return answer
    return f'\\boxed{{{answer}}}'


def encoded_records(tokenizer, arm):
    rows = read_jsonl(training_paths(arm))
    assert len(rows) == len({r['id'] for r in rows}) == (238 if arm == 'inverter' else 239)
    records, clipped = [], 0
    stop = tokenizer.convert_tokens_to_ids('<|im_end|>')
    assert stop != tokenizer.unk_token_id
    for row in rows:
        messages = inversion_messages(row) if arm == 'inverter' else solver_messages(row)
        prompt = format_prompt(tokenizer, messages, tokenize=True)
        completion = []
        if arm != 'answer_only':
            cap = INVERTER_TRACE_TOKENS if arm == 'inverter' else STUDENT_TRACE_TOKENS
            completion, truncated = clip_trace(tokenizer, row['trace'], cap)
            assert completion, row['id']
            clipped += truncated
        if arm != 'inverter':
            suffix = ('\n\n' if completion else '') + boxed(row['answer'])
            completion.extend(tokenizer.encode(suffix, add_special_tokens=False))
        completion.append(stop)
        records.append({'input_ids': prompt + completion,
                        'labels': [-100] * len(prompt) + completion})
    return records, clipped


def train(arm, encode_records=encoded_records):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed
    from transformers.trainer_utils import get_last_checkpoint

    out = ARTIFACTS / arm
    adapter = out / 'adapter'
    if (adapter / 'adapter_model.safetensors').is_file() and (out / 'training.json').is_file():
        print(f'{arm} adapter already complete', flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    records, clipped = encode_records(tokenizer, arm)
    tokens = sum(sum(label != -100 for label in r['labels']) for r in records)
    print(f'{arm}: {len(records)} rows, {tokens} supervised tokens per epoch, '
          f'{clipped} clipped, max sequence {max(len(x["input_ids"]) for x in records)}', flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        BASE, torch_dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True,
    )
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        task_type='CAUSAL_LM', r=LORA_RANK, lora_alpha=32, lora_dropout=0.0,
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
    ))
    model.print_trainable_parameters()

    def collate(batch):
        length = (max(len(r['input_ids']) for r in batch) + 7) // 8 * 8
        ids, masks, labels = [], [], []
        for row in batch:
            n = len(row['input_ids'])
            padding = length - n
            ids.append(row['input_ids'] + [tokenizer.pad_token_id] * padding)
            masks.append([1] * n + [0] * padding)
            labels.append(row['labels'] + [-100] * padding)
        return {'input_ids': torch.tensor(ids), 'attention_mask': torch.tensor(masks),
                'labels': torch.tensor(labels)}

    args = TrainingArguments(
        output_dir=str(out / 'checkpoints'), num_train_epochs=EPOCHS,
        per_device_train_batch_size=2, gradient_accumulation_steps=4,
        learning_rate=1e-4, lr_scheduler_type='cosine', warmup_ratio=0.05,
        bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False},
        group_by_length=True, save_strategy='epoch', save_total_limit=1,
        logging_steps=2, logging_first_step=True, disable_tqdm=True,
        report_to=[], seed=SEED, data_seed=SEED,
    )
    trainer = Trainer(model=model, args=args, train_dataset=Dataset.from_list(records),
                      processing_class=tokenizer, data_collator=collate)
    checkpoints = out / 'checkpoints'
    resume = get_last_checkpoint(str(checkpoints)) if checkpoints.is_dir() else None
    result = trainer.train(resume_from_checkpoint=resume)
    model.save_pretrained(adapter)
    atomic_json(out / 'training.json', {'arm': arm, 'rows': len(records),
                                        'clipped': clipped, 'supervised_tokens_per_epoch': tokens,
                                        'epochs': EPOCHS, 'metrics': result.metrics})


def engine():
    from vllm import LLM
    return LLM(model=str(BASE), tokenizer=str(BASE), dtype='bfloat16',
               max_model_len=4096, max_num_seqs=64, gpu_memory_utilization=0.73,
               enable_lora=True, max_lora_rank=LORA_RANK, max_loras=1, max_cpu_loras=3,
               enforce_eager=True, disable_log_stats=True, seed=SEED)


def sampling_params(max_tokens):
    from vllm import SamplingParams
    return SamplingParams(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0,
                          max_tokens=max_tokens, seed=SEED, stop=['<|im_end|>'])


def generate(llm, prompts, arm, max_tokens):
    from vllm.lora.request import LoRARequest
    adapter_id = {'inverter': 1, 'answer_only': 2, 'oracle': 3, 'inverted': 4, 'resampled': 5, 'luna_final': 6}
    lora = None if arm == 'base' else LoRARequest(arm, adapter_id[arm], str(ARTIFACTS / arm / 'adapter'))
    params = sampling_params(max_tokens)
    outputs = llm.generate(prompts, params, lora_request=lora, use_tqdm=True)
    assert len(outputs) == len(prompts)
    return [entry.outputs[0] for entry in outputs]


def synthesize():
    from transformers import AutoTokenizer
    result = ARTIFACTS / 'synthetic.jsonl'
    if result.is_file():
        assert len(read_jsonl(result)) == 239
        return
    # This stage can only read the target split's problem and answer file.
    inputs = read_jsonl(HERE / 'target-visible.jsonl')
    assert len(inputs) == 239 and all(set(r) == {'id', 'problem', 'answer'} for r in inputs)
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    prompts = [format_prompt(tokenizer, inversion_messages(r), tokenize=False) for r in inputs]
    outputs = generate(engine(), prompts, 'inverter', STUDENT_TRACE_TOKENS)
    rows = [dict(r, trace=strip_trace_tags(g.text), generated_tokens=len(g.token_ids),
                 finish_reason=g.finish_reason) for r, g in zip(inputs, outputs, strict=True)]
    assert all(r['trace'] for r in rows), 'An inverter output was empty'
    write_jsonl(result, rows)
    atomic_json(ARTIFACTS / 'synthesis.json', {
        'rows': len(rows), 'length_limited': sum(r['finish_reason'] == 'length' for r in rows),
        'median_generated_tokens': statistics.median(r['generated_tokens'] for r in rows),
        'generation_cap': STUDENT_TRACE_TOKENS,
    })


def quality(row):
    words = re.findall(r'[a-z]+|\d+', row['trace'].lower())
    grams = list(zip(words, words[1:], words[2:], words[3:]))
    repetition = 1 - len(set(grams)) / max(len(grams), 1)
    ignored = set('that this there then from have with which would should into when same some number answer need'.split())
    terms = lambda text: {x for x in re.findall(r'[a-z]{4,}|\d+', text.lower()) if x not in ignored}
    overlap = len(terms(row['problem']) & terms(row['trace']))
    grounded = min(overlap, 12) / 12
    too_short = len(words) < 45 and overlap < 3
    return (not too_short and repetition < 0.52 and overlap >= 2,
            grounded - repetition - (0.12 if row['finish_reason'] == 'length' else 0.0),
            min(len(words), 125))


def resample():
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest

    original = read_jsonl(ARTIFACTS / 'synthetic.jsonl')
    output = ARTIFACTS / 'synthetic-resampled.jsonl'
    stats = ARTIFACTS / 'synthesis-resampled.json'
    if output.is_file() and stats.is_file():
        assert len(read_jsonl(output)) == 239
        return
    frequencies = Counter(r['trace'] for r in original)
    flagged = [r for r in original if (frequencies[r['trace']] > 1
              or r['finish_reason'] == 'length' or not quality(r)[0])]
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    prompts = [format_prompt(tokenizer, inversion_messages(r), tokenize=False) for r in flagged]
    params = SamplingParams(n=2, temperature=0.6, top_p=0.9, repetition_penalty=1.15,
                            max_tokens=STUDENT_TRACE_TOKENS, seed=SEED, stop=['<|im_end|>'])
    request = LoRARequest('inverter', 1, str(ARTIFACTS / 'inverter' / 'adapter'))
    responses = engine().generate(prompts, params, lora_request=request, use_tqdm=True) if prompts else []
    replacement = {}
    for row, response in zip(flagged, responses, strict=True):
        candidates = [dict(row, trace=strip_trace_tags(g.text), generated_tokens=len(g.token_ids),
                           finish_reason=g.finish_reason) for g in response.outputs if g.text.strip()]
        best = max([row] + [r for r in candidates if r['trace']], key=quality)
        replacement[row['id']] = best
    final = [replacement.get(r['id'], r) for r in original]
    write_jsonl(output, final)
    atomic_json(stats, {
        'rows': len(final), 'flagged': len(flagged),
        'changed': sum(a['trace'] != b['trace'] for a, b in zip(original, final, strict=True)),
        'unique_original': len(frequencies), 'unique_after': len({r['trace'] for r in final}),
        'length_limited': sum(r['finish_reason'] == 'length' for r in final),
        'median_generated_tokens': statistics.median(r['generated_tokens'] for r in final),
        'generation_cap': STUDENT_TRACE_TOKENS,
    })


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


def evaluate(arms):
    from transformers import AutoTokenizer
    bench = read_jsonl(HERE / 'math500.jsonl')
    assert len(bench) == len({r['unique_id'] for r in bench}) == 500
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    prompts = [format_prompt(tokenizer, solver_messages(r), tokenize=False) for r in bench]
    llm = None
    for arm in arms:
        name = ARTIFACTS / f'math500-{arm}'
        score = name.with_suffix('.json')
        if score.is_file():
            assert json.loads(score.read_text())['total'] == 500
            continue
        predictions = ARTIFACTS / f'math500-{arm}-predictions.jsonl'
        if predictions.is_file():
            generated = read_jsonl(predictions)
        else:
            if llm is None:
                llm = engine()
            outputs = generate(llm, prompts, arm, EVAL_TOKENS)
            generated = [dict(id=r['unique_id'], output=g.text,
                              finish_reason=g.finish_reason, tokens=len(g.token_ids))
                         for r, g in zip(bench, outputs, strict=True)]
            write_jsonl(predictions, generated)
        assert [r['id'] for r in generated] == [r['unique_id'] for r in bench]
        grades = []
        for r, g in zip(bench, generated, strict=True):
            ok, answer = grade(r['answer'], g['output'])
            grades.append(dict(id=g['id'], correct=ok, extracted_answer=answer,
                               finish_reason=g['finish_reason'], tokens=g['tokens']))
        write_jsonl(name.with_suffix('.jsonl'), grades)
        correct = sum(r['correct'] for r in grades)
        metrics = dict(arm=arm, dataset='HuggingFaceH4/MATH-500', total=len(grades), correct=correct,
                       accuracy=correct / len(grades), max_new_tokens=EVAL_TOKENS,
                       length_limited=sum(r['finish_reason'] == 'length' for r in grades),
                       boxed_answers=sum(last_box(g['output']) is not None for g in generated))
        atomic_json(score, metrics)
        print(json.dumps(metrics), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['train', 'invert', 'resample', 'eval'])
    parser.add_argument('arms', nargs='*')
    args = parser.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)
    if args.mode == 'train':
        assert len(args.arms) == 1
        train(args.arms[0])
    elif args.mode == 'invert':
        synthesize()
    elif args.mode == 'resample':
        resample()
    else:
        assert args.arms
        evaluate(args.arms)


if __name__ == '__main__':
    main()
