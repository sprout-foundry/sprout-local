#!/usr/bin/env python3
"""Model benchmark for sprout-local on llama-server.

Two phases, each writing JSON into --out:

  speed    llama-bench sweep per model (CPU thread counts, flash attention,
           Vulkan GPU offload) -> speed.json with each model's best config.
  quality  starts llama-server per model (best config from speed.json when
           present), drives the real sprout-local REPL through a task set
           with tools on, grades each run -> quality.json. --thinking runs
           the same tasks with thinking on, stored as <model>+think.
  report   renders both into report.md.

The port must be free: stop any server already on it first
(systemctl --user stop llm-server).
"""

import argparse
import datetime
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

HOME = Path.home()
LLAMA_BIN = HOME / "dev/llama.cpp/build-vulkan/bin"
PORT = 8399
URL = f"http://127.0.0.1:{PORT}"
REPO = Path(__file__).resolve().parents[2]

MODELS = {
    "qwen36-35b-iq3": HOME / "dev/models/downloads/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf",
    "qwen36-35b-q4": HOME / "dev/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
    "qwen35-9b": HOME / "dev/models/downloads/Qwen3.5-9B-Q4_K_M.gguf",
    "qwen35-4b": HOME / "dev/models/Qwen3.5-4B-Q4_K_M.gguf",
    "lfm3-2b-q8": HOME / "dev/models/downloads/LFM3-VL-2B-Q8_0.gguf",
    "lfm3-2b-q4": HOME / "dev/models/downloads/LFM3-VL-2B-Q4_K_M.gguf",
    "qwen25-3b": HOME / "dev/models/Qwen2.5-3B-Instruct-Q4_K_M.gguf",
    "llama32-3b": HOME / "dev/models/Llama-3.2-3B-Instruct-Q4_0.gguf",
    "llama32-1b": HOME / "dev/models/Llama-3.2-1B-Instruct-Q4_0.gguf",
    "qwen25-0.5b": HOME / "dev/models/qwen2.5-0.5b-instruct-q4_0.gguf",
}
# Too large to run next to a working context in 32 GB; opt in by name.
OPT_IN = {"qwen36-35b-q4"}

ANSI = re.compile(r"\x1b\[[0-9;]*m")
# The REPL prints reasoning in grey italics after the answer; graders must not see it.
REASONING = re.compile(r"\x1b\[90m\x1b\[3m.*?\x1b\[0m\x1b\[0m", re.S)


# ---------------------------------------------------------------- speed


def speed_configs(model_id):
    cfgs = [{"backend": "cpu", "threads": t, "fa": fa} for t in (4, 6, 8, 10, 12) for fa in ("off", "on")]
    if not model_id.startswith("qwen36-35b"):
        cfgs.append({"backend": "vulkan", "threads": 4, "fa": "off"})
    return cfgs


def llama_bench(model, cfg, reps):
    cmd = [str(LLAMA_BIN / "llama-bench"), "-m", str(model), "-p", "256", "-n", "64",
           "-r", str(reps), "-o", "json", "-fa", cfg["fa"], "-t", str(cfg["threads"])]
    if cfg["backend"] == "cpu":
        cmd += ["-ngl", "0", "-dev", "none"]
    else:
        cmd += ["-ngl", "99", "-dev", "Vulkan0"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        return {"error": "timeout"}
    if out.returncode != 0:
        return {"error": (out.stderr.strip().splitlines() or ["failed"])[-1][:200]}
    rows = json.loads(out.stdout)
    res = {}
    for r in rows:
        key = "pp" if r.get("n_prompt", 0) > 0 else "tg"
        res[key] = round(r["avg_ts"], 2)
    return res


def cmd_speed(args):
    out = Path(args.out)
    path = out / "speed.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    for mid in args.models:
        rows = []
        for cfg in speed_configs(mid):
            r = llama_bench(MODELS[mid], cfg, args.reps)
            rows.append({**cfg, **r})
            print(f"speed {mid:16} {cfg['backend']:6} t={cfg['threads']:<2} fa={cfg['fa']:3} -> {r}", flush=True)
        ok = [r for r in rows if "tg" in r]
        best = max(ok, key=lambda r: r["tg"]) if ok else None
        data[mid] = {"runs": rows, "best": best}
        path.write_text(json.dumps(data, indent=2))


# ---------------------------------------------------------------- server


def server_up():
    try:
        with urllib.request.urlopen(URL + "/health", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def start_server(model, cfg, log):
    cmd = [str(LLAMA_BIN / "llama-server"), "-m", str(model), "--host", "127.0.0.1",
           "--port", str(PORT), "-c", "32768", "--parallel", "1", "--reasoning", "off",
           "-t", str(cfg["threads"]), "-fa", cfg.get("fa", "auto")]
    if cfg["backend"] == "cpu":
        cmd += ["-ngl", "0", "--device", "none"]
    else:
        cmd += ["-ngl", "99", "-dev", "Vulkan0"]
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(300):
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with {proc.returncode}")
        if server_up():
            return proc
        time.sleep(1)
    stop_server(proc)
    raise RuntimeError("llama-server did not become healthy in 300s")


def stop_server(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


# ---------------------------------------------------------------- tasks


def words(s):
    return re.findall(r"[A-Za-z0-9']+", s.lower())


def distinct_trigram_ratio(text):
    w = words(text)
    grams = [tuple(w[i:i + 3]) for i in range(len(w) - 2)]
    return len(set(grams)) / len(grams) if grams else 1.0


def fixture_facts(fx):
    go = sum(1 for p in (fx / "internal").rglob("*.go"))
    md = sorted(p.name for p in fx.iterdir() if p.is_file() and p.suffix == ".md")
    return {"go_files_internal": go, "top_md": md}


def has(text, *pats):
    return all(re.search(p, text, re.I) for p in pats)


def final_minutes_is(text, n):
    """The last 'N minutes' in the answer's closing lines is n."""
    found = re.findall(r"\b(\d+|five)\s*min", text[-300:], re.I)
    return bool(found) and found[-1].lower() in (str(n), "five" if n == 5 else str(n))


def states_number(text, n):
    """n appears as a stated quantity: not a decimal, and not a list-item
    number at the start of a line ("52. foo")."""
    for m in re.finditer(rf"(?<![\d.]){n}(?!\d)", text):
        after = text[m.end():m.end() + 2]
        if after[:1] == "." and after[1:2].isdigit():
            continue
        line_start = text.rfind("\n", 0, m.start()) + 1
        if after[:1] in ".)" and not text[line_start:m.start()].strip():
            continue
        return True
    return False


TASKS = [
    {
        "id": "chat_fact", "kind": "chat",
        "turns": ["In two or three sentences, what is the difference between TCP and UDP?"],
        "check": lambda r, fx, f: has(r["answer"], r"connection", r"reliab|order|guarantee|deliver")
        and len(r["answer"]) < 1500,
    },
    {
        "id": "reason_bat", "kind": "reasoning",
        "turns": ["A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. "
                  "How much does the ball cost?"],
        "check": lambda r, fx, f: has(r["answer"], r"\$?0?\.05\b|\b5 cents|five cents"),
    },
    {
        "id": "reason_widgets", "kind": "reasoning",
        "turns": ["If 5 machines take 5 minutes to make 5 widgets, how long would it take "
                  "100 machines to make 100 widgets?"],
        "check": lambda r, fx, f: final_minutes_is(r["answer"], 5),
    },
    {
        "id": "tool_read", "kind": "tools",
        "turns": ["Read the README.md in this directory and tell me in one sentence what the project is."],
        "check": lambda r, fx, f: r["tool_calls"] >= 1 and has(r["answer"], r"local", r"chat|model|LLM"),
    },
    {
        "id": "tool_count", "kind": "tools",
        "turns": ["How many .go files are there under the internal/ directory, including all "
                  "subdirectories? Use the tools to check and give me the number."],
        "check": lambda r, fx, f: r["tool_calls"] >= 1 and states_number(r["answer"][-400:], f["go_files_internal"]),
    },
    {
        "id": "tool_write", "kind": "tools",
        "turns": ["Create a file named notes.txt in this directory that lists the names of the "
                  ".md files in this top-level directory (not subdirectories), one per line, "
                  "and nothing else."],
        "check": lambda r, fx, f: (fx / "notes.txt").is_file()
        and sorted(l.strip() for l in (fx / "notes.txt").read_text().splitlines() if l.strip()) == f["top_md"],
    },
    {
        "id": "multiturn", "kind": "chat",
        "turns": ["I'm planning a trip to Lisbon in May with my sister.",
                  "Suggest two neighborhoods to stay in, one sentence each.",
                  "Which city and which month did I mention?"],
        "check": lambda r, fx, f: has(r["answer"], r"lisbon", r"\bmay\b"),
    },
    {
        "id": "long_write", "kind": "chat",
        "turns": ["Explain how a hash map works in about 150 words."],
        "check": lambda r, fx, f: 80 <= len(words(r["answer"])) <= 320
        and distinct_trigram_ratio(r["answer"]) >= 0.85,
    },
]

METRICS = re.compile(r"(?:pp ([\d.]+) t/s · )?(?:cache (\d+)/(\d+) · )?(\d+) tok · ([\d.]+) t/s · ctx (\d+)/(\d+)")
DEBUG_PREFIXES = ("[", "tool →", "← result", ">>>", "chatllm —", "Type /help", "Bye!")
TIMESTAMP = re.compile(r"^\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2} ")
INLINE_DEBUG = re.compile(r"\[(validate|~|ok|tool|warn|!|seed|finish)\].*$")
TURN_ERROR = re.compile(r"^Error: ", re.M)
SEED_TROUBLE = re.compile(r"repetitive|consecutive blank|blank or repetitive|BlankResponse|\[stopped:", re.I)


def parse_turns(raw):
    text = ANSI.sub("", REASONING.sub("", raw))
    parts = text.split(">>> ")
    turns = []
    for seg in parts[1:]:
        lines = seg.splitlines()
        answer, metrics, calls = [], None, 0
        for line in lines:
            s = line.strip()
            m = METRICS.search(s)
            if m and "tok ·" in s:
                metrics = {"pp": float(m.group(1) or 0), "cached": int(m.group(2) or 0),
                           "prompt": int(m.group(3) or 0), "gen_tokens": int(m.group(4)),
                           "tps": float(m.group(5)), "ctx": int(m.group(6))}
                continue
            if s.startswith("tool →"):
                calls += 1
            if s.startswith(DEBUG_PREFIXES) or TIMESTAMP.match(s):
                continue
            answer.append(INLINE_DEBUG.sub("", line))
        if metrics or calls or "".join(answer).strip():
            turns.append({"answer": "\n".join(answer).strip(), "metrics": metrics, "tool_calls": calls})
    return turns


def run_task(binary, model, task, fixture_src, facts, timeout, keep_dir, thinking=False):
    work = Path(tempfile.mkdtemp(prefix="modelbench-"))
    fx = work / "repo"
    shutil.copytree(fixture_src, fx)
    state = work / "state"
    env = {**os.environ, "SINTER_LLM_URL": URL, "SPROUT_LOCAL_STATE_ROOT": str(state),
           "SPROUT_LOCAL_SEED_DEBUG": "1"}
    stdin = "".join(t + "\n" for t in task["turns"])
    t0 = time.time()
    try:
        cmd = [binary, "-m", str(model), "-no-log", "-tools", "yolo", "-max-steps", "12",
               "-max-tokens", "8192" if thinking else "4096"]
        if thinking:
            cmd += ["-thinking", "on"]
        p = subprocess.run(cmd, input=stdin, capture_output=True, text=True, cwd=fx, env=env, timeout=timeout)
        raw, timed_out = p.stdout + p.stderr, False
    except subprocess.TimeoutExpired as e:
        raw = (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        timed_out = True
    secs = round(time.time() - t0, 1)
    turns = parse_turns(raw)
    last = turns[-1] if turns else {"answer": "", "metrics": None, "tool_calls": 0}
    r = {"answer": last["answer"], "tool_calls": sum(t["tool_calls"] for t in turns)}
    try:
        passed = not timed_out and not TURN_ERROR.search(r["answer"]) and bool(task["check"](r, fx, facts))
    except Exception:
        passed = False
    gen = sum((t["metrics"] or {}).get("gen_tokens", 0) for t in turns)
    tps = [t["metrics"]["tps"] for t in turns if t["metrics"]]
    result = {
        "task": task["id"], "kind": task["kind"], "pass": passed, "secs": secs, "timed_out": timed_out,
        "tool_calls": r["tool_calls"], "gen_tokens": gen,
        "tps": round(sum(tps) / len(tps), 1) if tps else None,
        "seed_trouble": len(SEED_TROUBLE.findall(ANSI.sub("", raw))),
        "trigram_ratio": round(distinct_trigram_ratio(r["answer"]), 3),
        "answer": r["answer"][-1500:],
    }
    if keep_dir:
        d = Path(keep_dir)
        d.mkdir(parents=True, exist_ok=True)
        (d / "output.txt").write_text(raw)
    shutil.rmtree(work, ignore_errors=True)
    return result


def cmd_quality(args):
    out = Path(args.out)
    if server_up():
        sys.exit(f"something already answers on {URL}; stop it first (systemctl --user stop llm-server)")
    speed = json.loads((out / "speed.json").read_text()) if (out / "speed.json").exists() else {}
    fixture = out / "fixture"
    if not fixture.exists():
        fixture.mkdir(parents=True)
        arc = subprocess.run(["git", "-C", str(REPO), "archive", "HEAD"], capture_output=True, check=True)
        subprocess.run(["tar", "-x", "-C", str(fixture)], input=arc.stdout, check=True)
    facts = fixture_facts(fixture)
    path = out / "quality.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    tasks = [t for t in TASKS if not args.tasks or t["id"] in args.tasks]
    for mid in args.models:
        key = mid + ("+think" if args.thinking else "")
        best = (speed.get(mid) or {}).get("best")
        cfg = {k: best[k] for k in ("backend", "threads", "fa")} if best else {"backend": "cpu", "threads": 10, "fa": "auto"}
        with open(out / f"server-{key}.log", "w") as log:
            try:
                proc = start_server(MODELS[mid], cfg, log)
            except RuntimeError as e:
                print(f"quality {key}: {e}", flush=True)
                data[key] = {"config": cfg, "error": str(e), "runs": []}
                path.write_text(json.dumps(data, indent=2))
                continue
            runs = [r for r in (data.get(key) or {}).get("runs", []) if args.fresh is False and r["task"] not in {t["id"] for t in tasks}]
            try:
                for task in tasks:
                    for rep in range(args.reps):
                        keep = out / "runs" / key / f"{task['id']}-{rep}"
                        r = run_task(args.binary, MODELS[mid], task, fixture, facts, args.timeout, keep, args.thinking)
                        r["rep"] = rep
                        runs.append(r)
                        print(f"quality {key:22} {task['id']:14} rep{rep} {'PASS' if r['pass'] else 'fail'} "
                              f"{r['secs']:6}s tps={r['tps']} tools={r['tool_calls']} trouble={r['seed_trouble']}", flush=True)
                        data[key] = {"config": cfg, "facts": facts, "thinking": args.thinking, "runs": runs}
                        path.write_text(json.dumps(data, indent=2))
            finally:
                stop_server(proc)


def cmd_regrade(args):
    """Re-run the checks on saved transcripts. tool_write keeps its original
    grade: its check reads the workspace, which is gone."""
    out = Path(args.out)
    path = out / "quality.json"
    data = json.loads(path.read_text())
    checks = {t["id"]: t["check"] for t in TASKS}
    changed = 0
    for key, d in data.items():
        for r in d.get("runs", []):
            raw_path = out / "runs" / key / f"{r['task']}-{r['rep']}" / "output.txt"
            if not raw_path.exists():
                continue
            turns = parse_turns(raw_path.read_text())
            ans = turns[-1]["answer"] if turns else ""
            if r["task"] == "tool_write":
                if r["pass"] and TURN_ERROR.search(ans):
                    print(f"regrade {key:22} tool_write     rep{r['rep']} True -> False")
                    r["pass"], changed = False, changed + 1
                continue
            res = {"answer": ans, "tool_calls": sum(t["tool_calls"] for t in turns)}
            try:
                ok = (not r["timed_out"] and not TURN_ERROR.search(ans)
                      and bool(checks[r["task"]](res, None, d.get("facts", {}))))
            except Exception:
                ok = False
            if ok != r["pass"]:
                changed += 1
                print(f"regrade {key:22} {r['task']:14} rep{r['rep']} {r['pass']} -> {ok}")
            r["pass"], r["answer"] = ok, ans[-1500:]
    path.write_text(json.dumps(data, indent=2))
    print(f"{changed} grades changed")


# ---------------------------------------------------------------- report


def cmd_report(args):
    out = Path(args.out)
    speed = json.loads((out / "speed.json").read_text()) if (out / "speed.json").exists() else {}
    quality = json.loads((out / "quality.json").read_text()) if (out / "quality.json").exists() else {}
    lines = ["# sprout-local model benchmark", ""]
    if speed:
        lines += ["## Speed (llama-bench, pp256 / tg64, tokens/s)", "",
                  "| model | best config | decode | prefill | default cpu t=10 fa=auto decode |", "|---|---|---|---|---|"]
        for mid, d in speed.items():
            b = d.get("best") or {}
            base = [r for r in d["runs"] if r["backend"] == "cpu" and r["threads"] == 10 and "tg" in r]
            base_tg = max((r["tg"] for r in base), default=None)
            lines.append(f"| {mid} | {b.get('backend')} t={b.get('threads')} fa={b.get('fa')} | {b.get('tg')} | {b.get('pp')} | {base_tg} |")
        lines.append("")
    if quality:
        task_ids = [t["id"] for t in TASKS]
        lines += ["## Quality (sprout-local REPL, tools on; passes / runs)", "",
                  "| model | " + " | ".join(task_ids) + " | total | median s | trouble |",
                  "|---|" + "---|" * (len(task_ids) + 3)]
        for mid, d in quality.items():
            runs = d.get("runs", [])
            cells = []
            for tid in task_ids:
                rs = [r for r in runs if r["task"] == tid]
                cells.append(f"{sum(r['pass'] for r in rs)}/{len(rs)}" if rs else "-")
            secs = sorted(r["secs"] for r in runs)
            med = secs[len(secs) // 2] if secs else "-"
            lines.append(f"| {mid} | " + " | ".join(cells) +
                         f" | {sum(r['pass'] for r in runs)}/{len(runs)} | {med} | {sum(r['seed_trouble'] for r in runs)} |")
        lines.append("")
    (out / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["speed", "quality", "regrade", "report"])
    ap.add_argument("--out", default=str(HOME / ".sprout-local/bench" / datetime.date.today().isoformat()))
    ap.add_argument("--models", nargs="*", help="model ids (default: every installed model not opt-in)")
    ap.add_argument("--tasks", nargs="*", help="task ids (default: all)")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=900, help="seconds per quality task")
    ap.add_argument("--binary", default=str(REPO / "sprout-local"))
    ap.add_argument("--thinking", action="store_true",
                    help="run sprout-local with -thinking on; results are stored as <model>+think")
    ap.add_argument("--fresh", action="store_true", help="drop a model's earlier quality runs")
    args = ap.parse_args()
    if not args.models:
        args.models = [m for m, p in MODELS.items() if p.exists() and m not in OPT_IN]
    unknown = [m for m in args.models if m not in MODELS or not MODELS[m].exists()]
    if unknown:
        sys.exit(f"unknown or missing models: {unknown}")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    {"speed": cmd_speed, "quality": cmd_quality, "regrade": cmd_regrade, "report": cmd_report}[args.phase](args)


if __name__ == "__main__":
    main()
