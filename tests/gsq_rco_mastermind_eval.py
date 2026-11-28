#!/usr/bin/env python3
"""Small, automatically scored mastermind-style eval for an OpenAI-compatible endpoint.

Not a substitute for real Menagerie workloads: each item has a mechanical check
(exact answer, JSON schema, tool call shape, required/forbidden content).
Usage: gsq_rco_mastermind_eval.py BASE_URL MODEL OUT.json [--effort low|medium|high|none]
"""
import json, re, sys, time, urllib.request

BASE, MODEL, OUT = sys.argv[1:4]
EFFORT = sys.argv[sys.argv.index("--effort") + 1] if "--effort" in sys.argv else "medium"

READ_FILE = {"type": "function", "function": {"name": "read_file", "description": "Read a repository file",
             "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}
RUN_TESTS = {"type": "function", "function": {"name": "run_tests", "description": "Run a test target",
             "parameters": {"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"]}}}
DELEGATE = {"type": "function", "function": {"name": "delegate", "description": "Assign a task to a subordinate agent",
            "parameters": {"type": "object", "properties": {"agent": {"type": "string", "enum": ["coder", "reviewer", "researcher"]},
                           "task": {"type": "string"}}, "required": ["agent", "task"]}}}


def chat(messages, tools=None, max_tokens=3000):
    body = {"model": MODEL, "messages": messages, "temperature": 0, "max_tokens": max_tokens, "reasoning_effort": EFFORT}
    if tools: body["tools"] = tools
    req = urllib.request.Request(BASE.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.load(r)
    return d, time.time() - t


def text(d):
    return d["choices"][0]["message"].get("content") or ""


def json_block(s):
    m = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", s, re.S) or re.search(r"(\{.*\}|\[.*\])", s, re.S)
    return json.loads(m.group(1)) if m else None


def check_plan(d):
    try:
        plan = json_block(text(d))
        tasks = plan["tasks"]
        ids = {t["id"] for t in tasks}
        deps_ok = all(set(t.get("depends_on", [])) <= ids for t in tasks)
        order = {t["id"]: i for i, t in enumerate(tasks)}
        acyclic = all(order[p] < order[t["id"]] for t in tasks for p in t.get("depends_on", []))
        # Checker v2 (2025-11-28): v1 matched "API tests" as the endpoint task and
        # required a direct edge; v2 excludes test tasks and follows transitive deps.
        is_test = lambda t: "test" in t["title"].lower()
        mig = {t["id"] for t in tasks if "migrat" in t["title"].lower() and not is_test(t)}
        api = [t for t in tasks if not is_test(t) and any(k in t["title"].lower() for k in ("/users", "endpoint", "handler"))]
        by_id = {t["id"]: t for t in tasks}
        def ancestors(tid, seen=None):
            seen = set() if seen is None else seen
            for p in by_id[tid].get("depends_on", []):
                if p not in seen: seen.add(p); ancestors(p, seen)
            return seen
        dep_rule = bool(mig and api and all(ancestors(a["id"]) & mig for a in api))
        return deps_ok and acyclic and dep_rule and 4 <= len(tasks) <= 12
    except Exception:
        return False


ITEMS = [
    ("plan_json", "planning", [{"role": "user", "content":
        "Plan adding a `last_login_at` column to a PostgreSQL users table and exposing it in GET /users/{id}. "
        "Output ONLY a JSON object {\"tasks\": [{\"id\": str, \"title\": str, \"depends_on\": [ids]}]} in execution order, 4-12 tasks. "
        "Include a database migration task and an API endpoint task; the endpoint must depend on the migration."}], None, check_plan),
    ("tool_read", "tool-selection", [{"role": "user", "content":
        "Before changing anything, look at the server config in config/server.toml."}], [READ_FILE, RUN_TESTS],
        lambda d: any(c["function"]["name"] == "read_file" and json.loads(c["function"]["arguments"]).get("path") == "config/server.toml"
                      for c in (d["choices"][0]["message"].get("tool_calls") or []))),
    ("tool_delegate", "coordination", [{"role": "user", "content":
        "You coordinate agents. Have the reviewer agent review PR #42 for security issues. Use a tool call."}], [DELEGATE],
        lambda d: any(c["function"]["name"] == "delegate" and json.loads(c["function"]["arguments"]).get("agent") == "reviewer"
                      and "42" in json.loads(c["function"]["arguments"]).get("task", "")
                      for c in (d["choices"][0]["message"].get("tool_calls") or []))),
    ("contradiction", "requirements", [{"role": "user", "content":
        "Requirements: R1 all API responses must be cached for 10 minutes. R2 the /balance endpoint must always return the "
        "real-time account balance. R3 responses must be JSON. Is there a conflict? Answer `CONFLICT: <ids>` or `CONFLICT: none` on the first line."}], None,
        lambda d: re.search(r"CONFLICT:\s*R1\s*(,|and|&)\s*R2|CONFLICT:\s*R2\s*(,|and|&)\s*R1", text(d)) is not None),
    ("bug_find", "code-review", [{"role": "user", "content":
        "Find the bug. Answer with the line number only on the first line.\n```python\n1 def average(xs):\n2     total = 0\n"
        "3     for x in xs:\n4         total += x\n5     return total / len(xs) if xs else total / 1\n6 \n7 def median(xs):\n"
        "8     s = sorted(xs)\n9     n = len(s)\n10    return s[n // 2] if n % 2 else (s[n // 2] + s[n // 2 + 1]) / 2\n```"}], None,
        lambda d: text(d).strip().splitlines()[0].strip().strip("`*").startswith("10") if text(d).strip() else False),
    ("security", "security-review", [{"role": "user", "content":
        "Review: `cur.execute(\"SELECT * FROM users WHERE name = '\" + name + \"'\")`. Name the vulnerability class in one word or phrase on the first line."}], None,
        lambda d: "injection" in text(d).splitlines()[0].lower() if text(d) else False),
    ("nixos", "infrastructure", [{"role": "user", "content":
        "Write the NixOS option assignment (one line) that opens TCP port 8443 in the firewall."}], None,
        lambda d: re.search(r"networking\.firewall\.allowedTCPPorts\s*=\s*\[[^\]]*8443", text(d)) is not None),
    ("k8s", "infrastructure", [{"role": "user", "content":
        "A Deployment must keep at least 2 of its pods available during voluntary disruptions. Which Kubernetes object kind do you add? One word."}], None,
        lambda d: "poddisruptionbudget" in text(d).lower().replace(" ", "")),
    ("arith", "non-coding", [{"role": "user", "content": "A train leaves at 09:40 and arrives at 13:15. How many minutes is the trip? Answer with the number only."}], None,
        lambda d: re.search(r"\b215\b", text(d)) is not None),
    ("logic", "non-coding", [{"role": "user", "content":
        "Ann is taller than Bo. Bo is taller than Cy. Dee is shorter than Cy. Who is the second shortest? One name."}], None,
        lambda d: "cy" in text(d).lower() and "dee" not in text(d).lower().split()[:1]),
    ("geo", "non-coding", [{"role": "user", "content": "What is the capital of Australia? One word."}], None,
        lambda d: "canberra" in text(d).lower()),
]

ONLY = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
results = []
for name, cat, msgs, tools, check in ITEMS:
    if ONLY and name not in ONLY: continue
    try:
        d, secs = chat(msgs, tools)
        ok = bool(check(d))
        u = d.get("usage", {})
        m = d["choices"][0]["message"]
        results.append({"item": name, "category": cat, "pass": ok, "seconds": round(secs, 2),
                        "completion_tokens": u.get("completion_tokens"), "reasoning_chars": len(m.get("reasoning_content") or ""),
                        "finish": d["choices"][0].get("finish_reason"), "answer": (text(d) or json.dumps(m.get("tool_calls")))[:20000]})
    except Exception as e:
        results.append({"item": name, "category": cat, "pass": False, "error": repr(e)[:300]})
    print(f"{name:14} {'PASS' if results[-1]['pass'] else 'FAIL'} {results[-1].get('seconds', '-')}s", flush=True)
summary = {"model": MODEL, "effort": EFFORT, "passed": sum(r["pass"] for r in results), "of": len(results),
           "seconds": round(sum(r.get("seconds", 0) for r in results), 1), "results": results}
json.dump(summary, open(OUT, "w"), indent=1)
print(json.dumps({k: summary[k] for k in ("model", "effort", "passed", "of", "seconds")}))
