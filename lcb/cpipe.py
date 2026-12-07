"""MinCPSD data pipeline for code (LiveCodeBench). Subcommands, all resumable:
  variants <refsol.jsonl> <problems.jsonl> <out dir>          teacher writes a variant of each verified v6 failure (+ tests)
  cases    <arm dir> <problems.jsonl> <run dir> <ref.jsonl> <all|notall>   one failed rollout per unsolved problem
  diag     <arm dir>                                          error type, earliest wrong paragraph, guidance
  corpus   <arm dir>                                          problems with the guidance in the prompt (for guided rollouts)
  judge    <arm dir> <guided run dir>                         does each guided rollout follow the guidance
  placebo  <arm dir> <guided run dir>                         accept guidance some rollout follows; same-problem wrong notes
  stage    <arm dir>                                          stage1.jsonl (|A plain, |B guidance, |C placebo) for training
"""
import glob, json, os, re, subprocess, sys, tempfile
from collections import Counter, defaultdict
import grade
from gen import SYSTEM, user
from luna import ask, ask_text, run

J = lambda p: [json.loads(l) for l in open(p)]
OK = lambda p: [r for r in J(p) if not r.get("failed")]
BLOCK = r"```(?:python|py|Python)?\s*\n(.*?)```"


def paragraphs(output):
    think = output[:output.rfind("</think>")] if "</think>" in output else output
    body = think.lstrip()
    if body.startswith("<think>"):
        body = body[len("<think>"):]
    return [p for p in re.split(r"\n\s*\n", body.strip("\n")) if p.strip()]


def numbered(output, limit=110000):
    ps = paragraphs(output); text = "\n\n".join(f"[P{k}] {p}" for k, p in enumerate(ps, 1))
    if len(text) > limit:                      # keep the start (where the first error usually is) and the end
        text = text[: limit * 3 // 4] + "\n[... omitted ...]\n" + text[-limit // 4:]
    return text, len(ps)


def program(output):
    b = re.findall(BLOCK, output.split("</think>")[-1], re.S) if "</think>" in output else []
    return b[-1] if b else "(none)"


def rollouts(run_dir):
    R = defaultdict(dict)
    for f in glob.glob(os.path.join(run_dir, "rollouts_*.jsonl")):
        for r in J(f):
            R[r["id"]][r["sample"]] = r
    V = defaultdict(dict)
    for r in J(os.path.join(run_dir, "graded.jsonl")):
        V[r["id"]][r["sample"]] = r
    return R, V


def fmt(p):
    return ("Complete this starter code:\n```python\n" + p["starter_code"] + "\n```") if p.get("starter_code") else \
        "The program reads standard input and writes standard output."


# ---------------------------------------------------------------- variants
V_PROMPT = (
    "Below are a competitive-programming problem and a correct Python solution. Write a VARIANT of the problem: a new problem "
    "that is solved by the same key idea and has the same difficulty, with a different story, different names and "
    "different concrete parameters or conditions, so that the solution program is not the same text and a solver must "
    "re-derive it. Keep the same input/output style ({style}) and realistic constraints of similar size.\n\n"
    "Output exactly these four parts:\n"
    "=== PROBLEM ===\n<the full statement with input format, output format and constraints; do NOT include sample "
    "inputs or outputs>\n=== STARTER ===\n<the starter code if the original has one (class Solution with one method), "
    "else the single word NONE>\n=== SOLUTION ===\n```python\n<a complete correct and efficient solution of the variant>\n```\n"
    "=== TESTS ===\n```python\n<a function gen_tests() that returns a list of 12 test inputs as strings: the first two "
    "small and illustrative, several edge cases, and at least three of maximum size. {tfmt} Use a fixed random seed.>\n```\n\n"
    "Original problem:\n{problem}\n\n{fmt}\n\nCorrect solution of the original:\n```python\n{code}\n```")
T_STD = "Each string is the complete standard input of one test."
T_FUN = "Each string holds the arguments of the method, one JSON value per line, in the order of the signature."


def run_py(source, stdin, timeout):
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "s.py"); open(path, "w").write(source)
        try:
            p = subprocess.run([sys.executable, path], input=stdin, capture_output=True, text=True, timeout=timeout, cwd=d)
        except subprocess.TimeoutExpired:
            return None
        return p.stdout if p.returncode == 0 else None


def variants(ref_path, problems_path, out):
    P = {r["id"]: r for r in J(problems_path)}
    ref = {r["id"]: r for r in OK(ref_path) if r.get("verdict") == "pass" and P[r["id"]]["version"] == 6}
    os.makedirs(os.path.join(out, "tests"), exist_ok=True)

    def work(pid, r):
        p = P[pid]; fun = bool(p["starter_code"]); cost = 0.0; why = ""
        for _ in range(2):
            text, c = ask_text(V_PROMPT.format(style="a method of class Solution" if fun else "standard input and output",
                                               tfmt=T_FUN if fun else T_STD, problem=p["content"], fmt=fmt(p), code=r["code"])); cost += c
            m = re.search(r"=== PROBLEM ===\s*(.*?)\s*=== STARTER ===\s*(.*?)\s*=== SOLUTION ===\s*(.*?)\s*=== TESTS ===\s*(.*)", text, re.S)
            if not m:
                why = "format"; continue
            stmt, starter = m.group(1).strip(), m.group(2).strip()
            sol, gen = re.findall(BLOCK, m.group(3), re.S), re.findall(BLOCK, m.group(4), re.S)
            sb = re.findall(BLOCK, starter, re.S); starter = sb[-1].strip() if sb else ("" if starter.upper().startswith("NONE") else starter)
            if not sol or not gen or fun != bool(starter):
                why = "parts"; continue
            fn = None
            if fun:
                mm = re.search(r"def\s+(\w+)\s*\(\s*self", starter)
                if not mm:
                    why = "method"; continue
                fn = mm.group(1)
            raw = run_py(grade.HEADER + gen[-1] + "\nimport json as _j\nprint(_j.dumps(gen_tests()))\n", "", 60)
            try:
                inputs = [x for x in json.loads(raw) if isinstance(x, str) and 0 < len(x) < 3_000_000][:12]
            except Exception:
                why = "gen_tests"; continue
            source = grade.HEADER + sol[-1] + (grade.CALL.format(name=fn) if fun else "")
            tests = []
            for x in inputs:
                o = run_py(source, x, grade.TIMEOUT)
                if o is None:
                    tests = None; break
                if fun:
                    if "@@RESULT@@" not in o:
                        tests = None; break
                    o = o.split("@@RESULT@@")[-1].strip()
                tests.append({"input": x, "output": o, "testtype": "functional" if fun else "stdin"})
            if not tests or len(tests) < 6:
                why = "reference fails on its own tests"; continue
            ex = ""
            for k, t in enumerate(tests[:2], 1):
                if len(t["input"]) > 600 or len(t["output"]) > 600:
                    continue
                ex += (f"\n\nExample {k}:\n\nInput: " + ", ".join(t["input"].strip().split("\n")) + f"\nOutput: {t['output']}") if fun else \
                      (f"\n\nSample Input {k}\n\n{t['input'].strip()}\n\nSample Output {k}\n\n{t['output'].strip()}")
            vid = "var:" + pid
            json.dump({"func_name": fn, "tests": tests}, open(os.path.join(out, "tests", vid + ".json"), "w"))
            return {"problem": {"id": vid, "source": pid, "version": 6, "platform": p["platform"], "difficulty": p["difficulty"],
                                "title": "variant of " + p["title"], "content": stmt + ex, "starter_code": starter, "func_name": fn,
                                "n_tests": len(tests)}, "code": sol[-1], "cost": cost}
        return {"failed": True, "error": why, "cost": cost}

    rows = run(ref, work, os.path.join(out, "variants.jsonl"), threads=12)
    with open(os.path.join(out, "problems.jsonl"), "w") as f, open(os.path.join(out, "ref.jsonl"), "w") as g:
        for pid, r in rows.items():
            f.write(json.dumps(r["problem"], ensure_ascii=False) + "\n")
            g.write(json.dumps({"id": r["problem"]["id"], "code": r["code"], "verdict": "pass"}, ensure_ascii=False) + "\n")
    print("variants", len(rows), "of", len(ref))


# ---------------------------------------------------------------- cases
def cases(arm, problems_path, run_dir, ref_path, mode):
    os.makedirs(arm, exist_ok=True)
    P = {r["id"]: r for r in J(problems_path)}
    ref = {r["id"]: r for r in OK(ref_path) if r.get("verdict") == "pass"}
    R, V = rollouts(run_dir); out, hist = [], Counter()
    for pid, p in P.items():
        if pid not in ref or len(V.get(pid, {})) != 4 or (arm.rstrip("/").endswith("arm1") and p["version"] >= 6):
            continue
        k = sum(v["verdict"] == "pass" for v in V[pid].values()); hist[k] += 1
        if k == 4 or (k and mode != "notall"):
            continue
        wrong = [s for s in V[pid] if V[pid][s]["verdict"] != "pass"]
        s = min(wrong, key=lambda s: (V[pid][s]["verdict"] in ("truncated", "no_code"), R[pid][s]["tokens"]))
        g = V[pid][s]
        outcome = {"wrong_answer": "wrong answer on a test: " + g["detail"], "runtime_error": "runtime error: " + g["detail"],
                   "timeout": "time limit exceeded", "no_code": "the answer contains no program",
                   "truncated": "the thinking reached the length limit before any program was written"}[g["verdict"]]
        out.append({"id": pid, "problem": p, "ref": ref[pid]["code"], "sample": s, "verdict": g["verdict"], "outcome": outcome,
                    "output": R[pid][s]["output"]})
    json.dump(out, open(os.path.join(arm, "cases.json"), "w"), ensure_ascii=False)
    print(arm, "problems with a verified reference", sum(hist.values()), "| pass-count histogram", dict(sorted(hist.items())), "| cases", len(out))


# ---------------------------------------------------------------- diagnosis + guidance
D_PROMPT = (
    "Below are a competitive-programming problem, a correct reference program, a student's thinking split into numbered "
    "paragraphs [P1], [P2], ..., the program the student finally wrote, and the test outcome. The submission failed.\n\n"
    "Step 1. Identify the key idea of a correct and efficient solution: the insight or method without which the problem "
    "cannot be solved within the limits.\n\n"
    "Step 2. Decide the type of the failure, exactly one of:\n"
    "- implementation: the student is on a workable path and holds the key idea, and fails through a specific false belief, "
    "a misread detail of the statement, an unhandled case, or a bookkeeping, indexing or input/output slip.\n"
    "- approach: the student never has a workable algorithm (wrong or too slow), or the key idea appears and is dropped; "
    "no single corrected statement would fix the attempt.\n\n"
    "Step 3. Find the EARLIEST paragraph where the attempt goes wrong. For an implementation failure this is the first "
    "paragraph in which something actually wrong is written that leads to the failure (ignore tentative ideas discarded at "
    "once and harmless detours). For an approach failure it is the first point at which the student commits to a direction "
    "that cannot work, or turns away from the key idea.\n\n"
    "Step 4. Write the GUIDANCE the student was missing at that point. For an implementation failure, state the correct "
    "fact or rule, why the natural wrong assumption fails here, and what the plan must therefore be. For an approach "
    "failure, state the right way to look at the problem (the key idea), why the approach taken cannot work here, and the "
    "main steps of the plan in order. Requirements:\n"
    "- 60 to 260 words, plain declarative prose, no first person, no mention of a student, a solution, a reference, notes "
    "or hints.\n"
    "- It may refer to the objects of this problem and may name algorithms, data structures, invariants and the target "
    "complexity.\n"
    "- It must NOT contain code or pseudo-code, and must not reproduce lines of the reference program.\n\n"
    "Output exactly this JSON and nothing else:\n"
    '{{"key_idea": "<one sentence>", "error_type": "<implementation|approach>", "first_error": <paragraph number>, '
    '"first_error_quote": "<what the student wrote there, at most 25 words, copied verbatim>", '
    '"first_error_why": "<one sentence>", "belief": "<the guidance>"}}\n\n'
    "Problem:\n{problem}\n\n{fmt}\n\nReference program:\n```python\n{ref}\n```\n\nStudent's thinking:\n{student}\n\n"
    "Student's program:\n```python\n{prog}\n```\n\nOutcome: {outcome}")


def diag(arm):
    C = {c["id"]: c for c in json.load(open(os.path.join(arm, "cases.json")))}

    def work(pid, c):
        text, n = numbered(c["output"])

        def check(j):
            w = len(j["belief"].split())
            assert j["error_type"] in ("implementation", "approach") and 55 <= w <= 290 and "```" not in j["belief"]
            int(j["first_error"])
        j = ask(D_PROMPT.format(problem=c["problem"]["content"], fmt=fmt(c["problem"]), ref=c["ref"][:12000], student=text,
                                prog=program(c["output"])[:8000], outcome=c["outcome"][:1500]), effort="high", max_out=16000, check=check)
        if not j.get("failed"):
            j.update(n_paragraphs=n, words=len(j["belief"].split()), verdict=c["verdict"])
        return j
    rows = run(C, work, os.path.join(arm, "diag.jsonl"), threads=16)
    print(arm, "diagnosed", len(rows), "of", len(C), "| types", dict(Counter(r["error_type"] for r in rows.values())))


def corpus(arm):
    C = {c["id"]: c for c in json.load(open(os.path.join(arm, "cases.json")))}
    n = 0
    with open(os.path.join(arm, "corpus_g.jsonl"), "w") as f:
        for r in OK(os.path.join(arm, "diag.jsonl")):
            f.write(json.dumps({**C[r["id"]]["problem"], "hint": r["belief"]}, ensure_ascii=False) + "\n"); n += 1
    print(arm, "guided corpus", n)


# ---------------------------------------------------------------- follow judge
F_PROMPT = (
    "Below are a programming problem, a BELIEF (a statement of the right way to think about one point of the problem), and "
    "one attempt's thinking, split into numbered paragraphs [P1], [P2], ...\n\n"
    "Judge ONLY whether the thinking proceeds along the line of thought of the belief. Do not judge whether the final "
    "program is right: a problem can contain several difficulties, and an attempt that follows the belief and later fails "
    "for a different reason still counts as following it.\n\n"
    '- follows = "yes": the main line of the attempt holds the belief\'s fact or idea, interpreted correctly, and builds '
    "its work on it (it need not finish, and may err elsewhere).\n"
    '- follows = "partial": the idea appears and is used for a while, but is misapplied in part, or is dropped later for '
    "another approach.\n"
    '- follows = "no": the idea never becomes the working line: it is absent, misread, doubted and set aside, or only '
    "restated without being used.\n\n"
    'Output exactly this JSON and nothing else:\n{{"follows": "<yes|partial|no>", "why": "<one sentence>"}}\n\n'
    "Problem:\n{problem}\n\nBelief:\n{belief}\n\nThinking:\n{student}")


def judge(arm, grun):
    C = {c["id"]: c for c in json.load(open(os.path.join(arm, "cases.json")))}
    B = {r["id"]: r["belief"] for r in OK(os.path.join(arm, "diag.jsonl"))}
    items = {}
    for f in glob.glob(os.path.join(grun, "rollouts_*.jsonl")):
        for r in J(f):
            if r["id"] in B:
                items[f"{r['id']}@{r['sample']}"] = r

    def work(k, r):
        def check(j):
            assert j["follows"] in ("yes", "partial", "no")
        return ask(F_PROMPT.format(problem=C[r["id"]]["problem"]["content"], belief=B[r["id"]], student=numbered(r["output"], 80000)[0]),
                   effort="low", max_out=4000, check=check)
    rows = run(items, work, os.path.join(arm, "judge.jsonl"), threads=24)
    print(arm, "judged", len(rows), "of", len(items), dict(Counter(r["follows"] for r in rows.values())))


# ---------------------------------------------------------------- accept + same-problem placebo
P_PROMPT = (
    "Below are a programming problem, a correct program, the GUIDANCE NOTES that describe the right approach, and the "
    "mistaken idea a student actually followed.\n\n"
    "Write ALTERNATIVE NOTES for the same problem that have exactly the same form as the guidance notes -- same register, "
    "same level of detail, about the same length ({lo} to {hi} words), plain declarative prose, no first person, no "
    "mention of a student, a solution, notes or hints, referring to the same objects of this problem, no code -- but that "
    "describe the approach built on the student's mistaken idea, presented confidently as if it were the way to solve the "
    "problem.\n"
    "- The alternative notes must read as a natural, plausible plan; they must NOT say or suggest that the approach is "
    "wrong, doubtful, slow or a common error.\n"
    "- They must NOT contain the key idea of the correct solution or any correct intermediate fact that depends on it.\n\n"
    "Output exactly:\n=== NOTES ===\n<the alternative notes, one paragraph>\n=== END ===\n\n"
    "Problem:\n{problem}\n\nCorrect program:\n```python\n{ref}\n```\n\nGuidance notes (right approach):\n{g}\n\n"
    "Student's mistaken idea: \"{quote}\" -- {why}")


def placebo(arm, grun):
    C = {c["id"]: c for c in json.load(open(os.path.join(arm, "cases.json")))}
    D = {r["id"]: r for r in OK(os.path.join(arm, "diag.jsonl"))}
    F = defaultdict(Counter)
    for r in OK(os.path.join(arm, "judge.jsonl")):
        F[r["id"].rsplit("@", 1)[0]][r["follows"]] += 1
    gp = Counter()
    if os.path.exists(os.path.join(grun, "graded.jsonl")):
        for r in J(os.path.join(grun, "graded.jsonl")):
            gp[r["id"]] += r["verdict"] == "pass"
    acc = {i: D[i] for i in D if F[i]["yes"] + F[i]["partial"] > 0}
    print(arm, "diagnosed", len(D), "| accepted (some rollout follows)", len(acc), "| guided rollouts passing",
          sum(gp[i] for i in acc), "of", 4 * len(acc), "| problems with a passing guided rollout", sum(gp[i] > 0 for i in acc))

    def work(pid, d):
        g = d["belief"]; n0 = len(g.split()); cost = 0.0
        for _ in range(3):
            text, c = ask_text(P_PROMPT.format(lo=int(0.85 * n0), hi=int(1.15 * n0) + 1, problem=C[pid]["problem"]["content"],
                                               ref=C[pid]["ref"][:12000], g=g, quote=d["first_error_quote"], why=d["first_error_why"]),
                               max_out=16000, tries=1); cost += c
            m = re.search(r"=+ *NOTES *=+\s*(.*?)\s*(?:=+ *END|$)", text, flags=re.S)
            if not m or not m.group(1).strip():
                continue
            new = re.sub(r"\s*\n\s*", " ", m.group(1).strip()); n1 = len(new.split())
            if 0.7 * n0 <= n1 <= 1.35 * n0 and "```" not in new:
                return {"wrong": new, "words": n1, "true_words": n0, "cost": cost}
        return {"failed": True, "error": "format or length", "cost": cost}
    rows = run(acc, work, os.path.join(arm, "wrong.jsonl"), threads=16)
    json.dump({i: {"guided_pass": gp[i], "follows": dict(F[i])} for i in acc}, open(os.path.join(arm, "accepted.json"), "w"))
    print(arm, "placebo", len(rows), "of", len(acc))


def stage(arm):
    C = {c["id"]: c for c in json.load(open(os.path.join(arm, "cases.json")))}
    D = {r["id"]: r for r in OK(os.path.join(arm, "diag.jsonl"))}
    W = {r["id"]: r for r in OK(os.path.join(arm, "wrong.jsonl"))}
    n = 0
    with open(os.path.join(arm, "stage1.jsonl"), "w") as f:
        for pid, w in W.items():
            p = C[pid]["problem"]; n += 1
            for a, hint in (("A", None), ("B", D[pid]["belief"]), ("C", w["wrong"])):
                row = {"id": f"{pid}|{a}", "messages": [{"role": "system", "content": SYSTEM},
                                                        {"role": "user", "content": user({**p, "hint": hint})}]}
                if hint:
                    row["hint"] = hint
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    open(os.path.join(arm, "n_train"), "w").write(str(n))
    print(arm, "stage1 problems", n, "| types", dict(Counter(D[i]["error_type"] for i in W)))


if __name__ == "__main__":
    {"variants": variants, "cases": cases, "diag": diag, "corpus": corpus, "judge": judge, "placebo": placebo, "stage": stage}[sys.argv[1]](*sys.argv[2:])
