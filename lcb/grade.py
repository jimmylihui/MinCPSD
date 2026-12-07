"""Run every rollout's program on the public+private tests. Verdict per rollout: pass, wrong_answer, runtime_error,
timeout, no_code (finished without a code block) or truncated (token limit before the answer)."""
import argparse, glob, json, os, re, subprocess, sys, tempfile
from decimal import Decimal, InvalidOperation
from multiprocessing import Pool
from pathlib import Path

TIMEOUT = 6
HEADER = ("import sys, os, re, math, json, heapq, bisect, itertools, functools, collections, string, random, operator\n"
          "from typing import *\nfrom collections import *\nfrom itertools import *\nfrom functools import *\nfrom heapq import *\n"
          "from bisect import *\nfrom math import *\nsys.setrecursionlimit(1000000)\n")
CALL = ("\nif __name__ == '__main__':\n    import json as _j, sys as _s\n"
        "    _a = [_j.loads(l) for l in _s.stdin.read().split('\\n') if l.strip() != '']\n"
        "    _r = getattr(Solution(), {name!r})(*_a)\n"
        "    if isinstance(_r, tuple): _r = list(_r)\n"
        "    print('\\n@@RESULT@@' + _j.dumps(_r))\n")


def extract(text, limit):
    if "</think>" not in text:
        return None, "truncated" if limit else "no_code"
    answer = text.split("</think>")[-1]
    blocks = re.findall(r"```(?:python|py|Python)?\s*\n(.*?)```", answer, re.S)
    if not blocks:
        return None, "truncated" if limit else "no_code"
    return blocks[-1], None


def same_stdout(got, want):
    g, w = [l.strip() for l in got.strip().split("\n")], [l.strip() for l in want.strip().split("\n")]
    if len(g) != len(w):
        return False
    for a, b in zip(g, w):
        if a == b:
            continue
        ta, tb = a.split(), b.split()
        if len(ta) != len(tb) or not all(same_token(x, y) for x, y in zip(ta, tb)):
            return False
    return True


TOL = 1e-5


def same_token(x, y):
    """Equal strings, equal numbers, or (when either is written as a non-integer) numbers within TOL."""
    if x == y:
        return True
    try:
        dx, dy = Decimal(x), Decimal(y)
    except InvalidOperation:
        return False
    if dx == dy:
        return True
    if not (re.search(r"[.eE]", x) or re.search(r"[.eE]", y)) or not (dx.is_finite() and dy.is_finite()):
        return False
    return abs(dx - dy) <= Decimal(TOL) * max(Decimal(1), abs(dy))


def same_value(got, want):
    if isinstance(got, bool) or isinstance(want, bool):
        return got == want
    if isinstance(got, (int, float)) and isinstance(want, (int, float)):
        if isinstance(got, float) or isinstance(want, float):
            return got == want or abs(got - want) <= TOL * max(1.0, abs(want))
        return got == want
    if isinstance(got, list) and isinstance(want, list):
        return len(got) == len(want) and all(same_value(g, w) for g, w in zip(got, want))
    return got == want


def run(job):
    rid, sample, code, verdict, test_file = job
    out = {"id": rid, "sample": sample, "verdict": verdict, "failed_test": None, "detail": ""}
    if code is None:
        return out
    spec = json.loads(Path(test_file).read_text())
    functional = spec["tests"][0]["testtype"] == "functional"
    source = HEADER + code + (CALL.format(name=spec["func_name"]) if functional else "")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "sol.py")
        Path(path).write_text(source)
        for i, t in enumerate(spec["tests"]):
            try:
                p = subprocess.run([sys.executable, path], input=t["input"], capture_output=True, text=True,
                                   timeout=TIMEOUT, cwd=d)
            except subprocess.TimeoutExpired:
                out.update(verdict="timeout", failed_test=i)
                return out
            if p.returncode != 0:
                out.update(verdict="runtime_error", failed_test=i, detail=p.stderr[-600:])
                return out
            if functional:
                ok = False
                if "@@RESULT@@" in p.stdout:
                    try:
                        ok = same_value(json.loads(p.stdout.split("@@RESULT@@")[-1]), json.loads(t["output"]))
                    except Exception:
                        ok = False
                got = p.stdout.split("@@RESULT@@")[-1]
            else:
                ok, got = same_stdout(p.stdout, t["output"]), p.stdout
            if not ok:
                out.update(verdict="wrong_answer", failed_test=i,
                           detail=json.dumps({"input": t["input"][:400], "expected": t["output"][:200], "got": got[:200]}))
                return out
    out["verdict"] = "pass"
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--tests", type=Path, required=True)
    p.add_argument("--max-tokens", type=int, default=30000)
    p.add_argument("--workers", type=int, default=48)
    a = p.parse_args()
    graded = a.run / "graded.jsonl"
    done = set()
    if graded.is_file():
        done = {(r["id"], r["sample"]) for r in map(json.loads, graded.open())}
    jobs, meta = [], {}
    for f in sorted(glob.glob(str(a.run / "rollouts_*.jsonl"))):
        for r in map(json.loads, open(f)):
            if (r["id"], r["sample"]) in done:
                continue
            code, verdict = extract(r["output"], r["tokens"] >= a.max_tokens or r["finish_reason"] == "length")
            jobs.append((r["id"], r["sample"], code, verdict, str(a.tests / f"{r['id']}.json")))
            meta[(r["id"], r["sample"])] = {"version": r["version"], "tokens": r["tokens"]}
    print(len(done), "graded,", len(jobs), "to grade", flush=True)
    with Pool(a.workers) as pool, graded.open("a") as f:
        for n, res in enumerate(pool.imap_unordered(run, jobs, chunksize=1), 1):
            res.update(meta[(res["id"], res["sample"])])
            f.write(json.dumps(res) + "\n")
            if n % 200 == 0:
                f.flush(); print(n, flush=True)
    print("grading done", flush=True)


if __name__ == "__main__":
    main()
