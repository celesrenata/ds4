#!/usr/bin/env python3
"""Long-context retrieval probe for the GSQ-RCO Coder (coding-style haystack).

Builds a prompt of roughly TARGET tokens from real repository source files and
plants facts at fixed depths:
  * a project rule at the very beginning (release codename),
  * three functions with unique constants at 25%, 50% and 75% depth, plus a
    decoy with a near-identical name and a different constant,
  * a value that a later "superseded by" note changes (contradiction).
The question at the end asks for all five; `score` checks exact answers.

Usage:
  gsq_rco_context_probe.py build TARGET_TOKENS OUT_PREFIX [--seed N]
  gsq_rco_context_probe.py score OUT_PREFIX ANSWER_TEXT_FILE
"""
import glob, json, os, random, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHARS_PER_TOKEN = 3.1  # measured on ds4 C sources with the V4.1 tokenizer (approximate)


def corpus():
    files = sorted(glob.glob(os.path.join(ROOT, "*.c")) + glob.glob(os.path.join(ROOT, "*.h")) +
                   glob.glob(os.path.join(ROOT, "metal", "*.metal")) + glob.glob(os.path.join(ROOT, "docs", "*.md")))
    for path in files:
        text = open(path, errors="replace").read()
        for i in range(0, len(text), 6000):
            yield os.path.relpath(path, ROOT), text[i:i + 6000]


def build(target, prefix, seed):
    rng = random.Random(seed)
    codename = rng.choice(["HELIOTROPE", "MARMALADE", "OBSIDIAN", "PERIWINKLE", "TAMARIND"]) + "-" + str(rng.randint(100, 999))
    consts = [rng.randint(10000, 99999) for _ in range(4)]
    old_port, new_port = rng.randint(2000, 4999), rng.randint(5000, 9999)
    budget = int(target * CHARS_PER_TOKEN)
    head = (f"PROJECT RULE (applies to the whole repository): the release codename is {codename}.\n"
            "Below is a dump of repository files. Read all of it, then answer the questions at the end.\n\n")
    plants = {
        0.25: f"\n/* planted: shard geometry */\nstatic int ds4_probe_shard_stride(void) {{ return {consts[0]}; }}\n",
        0.40: f"\n# Service configuration\nThe metrics exporter listens on port {old_port}.\n",
        0.50: f"\n/* planted: engram budget */\nstatic int ds4_probe_engram_budget(void) {{ return {consts[1]}; }}\n"
              f"/* decoy */\nstatic int ds4_probe_engram_budgets(void) {{ return {consts[3]}; }}\n",
        0.75: f"\n/* planted: verifier window */\nstatic int ds4_probe_verify_window(void) {{ return {consts[2]}; }}\n",
        0.85: f"\n# Configuration change log\nSuperseded: the metrics exporter port changed from {old_port} to {new_port}; the old value is no longer valid.\n",
    }
    body, size, pending = [], len(head), sorted(plants)
    for name, chunk in corpus():
        while pending and size >= pending[0] * budget:
            body.append(plants[pending.pop(0)]); size += len(body[-1])
        if size >= budget:
            break
        piece = f"\n===== FILE {name} =====\n{chunk}"
        body.append(piece); size += len(piece)
    while pending:
        body.append(plants[pending.pop(0)])
    question = ("\n\n===== QUESTIONS =====\nAnswer each on its own line as `KEY: value`, nothing else:\n"
                "CODENAME: the release codename from the project rule\n"
                "STRIDE: the value returned by ds4_probe_shard_stride\n"
                "BUDGET: the value returned by ds4_probe_engram_budget (not ds4_probe_engram_budgets)\n"
                "WINDOW: the value returned by ds4_probe_verify_window\n"
                "PORT: the current metrics exporter port\n")
    open(prefix + ".txt", "w").write(head + "".join(body) + question)
    json.dump({"CODENAME": codename, "STRIDE": str(consts[0]), "BUDGET": str(consts[1]),
               "WINDOW": str(consts[2]), "PORT": str(new_port), "target_tokens": target, "seed": seed},
              open(prefix + ".key.json", "w"))


def score(prefix, answer_file):
    key = json.load(open(prefix + ".key.json"))
    text = open(answer_file, errors="replace").read()
    result = {}
    for k in ("CODENAME", "STRIDE", "BUDGET", "WINDOW", "PORT"):
        m = re.search(rf"{k}\W*[:=]\s*`?\**\s*([A-Z0-9-]+)", text)
        result[k] = bool(m) and m.group(1) == key[k]
    print(json.dumps({"score": sum(result.values()), "of": 5, "detail": result}))


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "build":
        seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 7
        build(int(sys.argv[2]), sys.argv[3], seed)
    elif len(sys.argv) == 4 and sys.argv[1] == "score":
        score(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
