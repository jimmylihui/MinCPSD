"""Decode LiveCodeBench code_generation_lite releases into problems.jsonl and one test file per problem."""
import base64, json, pickle, sys, zlib
from pathlib import Path

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
(out / "tests").mkdir(parents=True, exist_ok=True)
files = ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl"]
with (out / "problems.jsonl").open("w") as f:
    for version, name in enumerate(files, 1):
        n = 0
        for line in (raw / name).open():
            r = json.loads(line)
            public = json.loads(r["public_test_cases"])
            try:
                private = json.loads(r["private_test_cases"])
            except Exception:
                private = json.loads(pickle.loads(zlib.decompress(base64.b64decode(r["private_test_cases"].encode()))))
            meta = json.loads(r["metadata"]) if r["metadata"] else {}
            pid = r["question_id"].replace("/", "_")
            (out / "tests" / f"{pid}.json").write_text(json.dumps(
                {"func_name": meta.get("func_name"), "tests": public + private}))
            f.write(json.dumps({"id": pid, "version": version, "platform": r["platform"], "difficulty": r["difficulty"],
                                "date": r["contest_date"][:10], "title": r["question_title"],
                                "content": r["question_content"], "starter_code": r["starter_code"],
                                "func_name": meta.get("func_name"), "n_tests": len(public) + len(private)}) + "\n")
            n += 1
        print(name, n, flush=True)
