"""Train and evaluate the Qwen3 student in thinking mode on Luna's public solutions."""
import argparse
import hashlib
import json

import experiment as prior


ARM = "luna_final"
TESTS = ("math500", "aime24", "aime25")
MAX_AIME_OUTPUT = 30000


def encode_luna_records(tokenizer, arm):
    assert arm == ARM
    data = prior.HERE / "train.jsonl"
    info = json.loads((prior.HERE / "corpus.json").read_text())
    assert hashlib.sha256(data.read_bytes()).hexdigest() == info["train_sha256"]
    rows = prior.read_jsonl(data)
    assert len(rows) == len({row["id"] for row in rows}) == info["rows"] > 456
    stop = tokenizer.convert_tokens_to_ids("<|im_end|>")
    assert stop != tokenizer.unk_token_id
    template = prior.format_prompt(tokenizer, prior.solver_messages(rows[0]), tokenize=False)
    assert template.endswith("<|im_start|>assistant\n"), "Expected the native Qwen3 thinking prompt"

    records = []
    for row in rows:
        prompt = prior.format_prompt(tokenizer, prior.solver_messages(row), tokenize=True)
        target = f'<think>\n{row["trace"]}\n</think>\n\n{row["response"]}'
        completion = tokenizer.encode(target, add_special_tokens=False) + [stop]
        records.append({"input_ids": prompt + completion, "labels": [-100] * len(prompt) + completion})
    config = json.loads((prior.BASE / "config.json").read_text())
    longest = max(len(row["input_ids"]) for row in records)
    assert config["model_type"] == "qwen3" and longest <= config["max_position_embeddings"]
    return records, 0


def visible_answer(text):
    close = text.lower().rfind("</think>")
    if close >= 0:
        text = text[close + len("</think>"):]
    if "<think>" in text.lower():
        return ""
    return text.strip()


def load_inputs(tokenizer, evaluate_math):
    inputs = {name: evaluate_math.load_benchmark(evaluate_math.BENCHMARKS[name], tokenizer) for name in TESTS}
    longest = max(len(ids) for _, prompts, _ in inputs.values()
                  for ids in tokenizer(prompts, add_special_tokens=True)["input_ids"])
    context = MAX_AIME_OUTPUT + longest + 8
    config = json.loads((prior.BASE / "config.json").read_text())
    assert context <= config["max_position_embeddings"]
    return inputs, context


def add_output_format_metrics(output, name):
    prefix = output / f"{name}-{ARM}"
    prediction_file = output / f"{name}-{ARM}-predictions.jsonl"
    predictions = prior.read_jsonl(prediction_file)
    texts = [row["output"] for row in predictions]
    lower = [text.lower() for text in texts]
    score_file = prefix.with_suffix(".json")
    summary = json.loads(score_file.read_text())
    summary.update(
        closed_think_blocks=sum(0 <= text.find("<think>") < text.rfind("</think>") for text in lower),
        unclosed_think_blocks=sum(
            text.rfind("<think>") > text.rfind("</think>") for text in lower
        ),
        predictions_with_visible_text=sum(bool(visible_answer(text)) for text in texts),
        boxed_answers=sum(prior.last_box(visible_answer(text)) is not None for text in texts),
    )
    prior.atomic_json(score_file, summary)
    print(json.dumps(summary), flush=True)


def evaluate(benchmarks, check_only):
    from transformers import AutoTokenizer
    import evaluate_qwen25 as evaluate_aime
    import reevaluate_4096 as evaluate_math

    tokenizer = AutoTokenizer.from_pretrained(prior.BASE, local_files_only=True)
    inputs, context = load_inputs(tokenizer, evaluate_math)
    print(f"Evaluation context: {context}", flush=True)
    if check_only:
        rows, _ = encode_luna_records(tokenizer, ARM)
        print(f"Checked {len(rows)} training rows, largest {max(len(r['input_ids']) for r in rows)} tokens")
        return

    assert (prior.ARTIFACTS / ARM / "adapter" / "adapter_model.safetensors").is_file()
    grade = prior.grade
    prior.grade = lambda gold, text: grade(gold, visible_answer(text))
    llm = evaluate_math.prepare_engine(context)
    if "math500" in benchmarks:
        evaluate_math.evaluate("math500", ARM, inputs["math500"], llm)
        add_output_format_metrics(evaluate_math.RESULTS, "math500")
    evaluate_aime.AIME_TESTS = tuple(name for name in ("aime24", "aime25") if name in benchmarks)
    if evaluate_aime.AIME_TESTS:
        evaluate_aime.generate_aime(llm, ARM, inputs)
        for name in evaluate_aime.AIME_TESTS:
            add_output_format_metrics(evaluate_aime.AIME_OUTPUT, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "check", "evaluate"))
    parser.add_argument("--benchmarks", nargs="+", choices=TESTS, default=list(TESTS))
    args = parser.parse_args()
    if args.mode == "train":
        prior.train(ARM, encode_records=encode_luna_records)
    else:
        evaluate(args.benchmarks, check_only=args.mode == "check")


if __name__ == "__main__":
    main()
