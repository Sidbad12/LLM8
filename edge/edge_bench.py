#!/usr/bin/env python3
"""On-device benchmark for the student GGUF: Android phone (Termux) or NVIDIA Jetson (tegrastats). Python 3.6+.

Standard library only. Talks to a local llama-server, and measures on the phone itself:
  - accuracy on the official PubMedQA test set (must match the Kaggle numbers -> proves same model)
  - per-query latency: prompt processing, generation, end-to-end (n, mean, std, p50, p95)
  - generation speed (tokens/s) on a longer-generation run
  - peak RAM of llama-server, device + SoC info, max temperature
  - battery power draw IF the phone exposes it (approximate; run unplugged)

Prompts are built exactly like the training/eval notebooks (abstract truncated to 400 GPT-2
tokens, question to 64), using llama-server's own tokenizer.

Jetson Nano: same commands (llama-server from a JetPack build of llama.cpp); power/temp/RAM come from tegrastats
automatically - run `sudo nvpmodel -m 0 && sudo jetson_clocks` first and note the power mode.

Usage (inside Termux; -np 1 = one slot, so RAM reflects a single-user deployment):
  pkg install termux-api          # optional + install the Termux:API app (F-Droid) for battery/temp
  llama-server -m student_norag-Q4_K_M.gguf -c 1024 -t 4 -np 1 --port 8080 > server.log 2>&1 &
  python phone_bench.py --model-file student_norag-Q4_K_M.gguf --quant Q4_K_M --server-pid $!
  # student v2 (answer + reason):
  python phone_bench.py --model-file student_v2-Q4_K_M.gguf --quant v2_Q4_K_M --server-pid $! --reasons
Run unplugged, screen on at fixed brightness, no other apps, for the battery numbers.
"""
import argparse, json, math, os, re, statistics, subprocess, threading, time, urllib.request

RAW = "https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/"
LABELS = ["yes", "no", "maybe"]
ABS_TOK, Q_TOK = 400, 64


def post(url, body, timeout=300):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read().decode())


def get_json(url, timeout=5):
    try:
        return json.loads(urllib.request.urlopen(url, timeout=timeout).read().decode())
    except Exception:
        return None


def load_data(cache="pubmedqa_data"):
    os.makedirs(cache, exist_ok=True)
    out = []
    for f in ["ori_pqal.json", "test_ground_truth.json"]:
        p = os.path.join(cache, f)
        if not os.path.exists(p):
            print("downloading", f)
            urllib.request.urlretrieve(RAW + f, p)
        out.append(json.load(open(p)))
    return out


def stats(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    n = len(xs)
    pct = lambda q: xs[min(n - 1, int(round(q * (n - 1))))]
    return {"n": n, "mean": round(statistics.mean(xs), 2), "std": round(statistics.stdev(xs), 2) if n > 1 else 0.0,
            "p50": round(pct(0.5), 2), "p95": round(pct(0.95), 2), "min": round(xs[0], 2), "max": round(xs[-1], 2)}


def sh(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, stderr=subprocess.DEVNULL, universal_newlines=True).strip()
    except Exception:
        return None


def read_int(path):
    try:
        return int(open(path).read().strip())
    except Exception:
        return None


def device_info():
    mem = sh("grep MemTotal /proc/meminfo")
    jet = sh("cat /proc/device-tree/model 2>/dev/null | tr -d '\\0'")
    if jet:
        return {"model": jet, "jetson_release": sh("cat /etc/nv_tegra_release 2>/dev/null | head -n 1"),
                "nvpmodel": sh("nvpmodel -q 2>/dev/null | head -n 2"), "cpu_cores": os.cpu_count(), "mem_total": mem,
                "kernel": sh("uname -r"), "llama_cpp": sh("llama-server --version 2>&1 | head -n 3")}
    return {"model": sh("getprop ro.product.model"), "manufacturer": sh("getprop ro.product.manufacturer"),
            "soc": sh("getprop ro.soc.model") or sh("getprop ro.board.platform"),
            "android": sh("getprop ro.build.version.release"), "cpu_cores": os.cpu_count(),
            "mem_total": mem, "kernel": sh("uname -r"), "llama_cpp": sh("llama-server --version 2>&1 | head -n 3")}


def termux_battery():
    """termux-battery-status (needs `pkg install termux-api` + Termux:API app). None if unavailable."""
    out = sh("timeout 10 termux-battery-status")
    try:
        return json.loads(out) if out else None
    except Exception:
        return None


def _amps(x):   # vendors report uA or mA
    return abs(x) / (1e6 if abs(x) > 10000 else 1e3)


def _volts(x):  # uV, mV or V
    return x / 1e6 if x > 100000 else (x / 1e3 if x > 100 else float(x))


class Tegra(object):
    """NVIDIA Jetson: parses tegrastats (board input power in mW, CPU/GPU temperature, RAM)."""
    def __init__(self, interval_ms=500):
        self.power = self.temp = self.ram = None
        self.proc = subprocess.Popen(["tegrastats", "--interval", str(interval_ms)], stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, universal_newlines=True)
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        for line in self.proc.stdout:
            m = re.search(r"(?:POM_5V_IN|VDD_IN)\s+(\d+)/", line)
            if m: self.power = float(m.group(1))
            ts = [float(x) for x in re.findall(r"(?:CPU|GPU)@([\d.]+)C", line)]
            if ts: self.temp = max(ts)
            r = re.search(r"RAM (\d+)/(\d+)MB", line)
            if r: self.ram = int(r.group(1))

    def stop(self):
        try: self.proc.terminate()
        except Exception: pass


def which(cmd):
    for d in os.environ.get("PATH", "").split(os.pathsep):
        if os.access(os.path.join(d, cmd), os.X_OK): return True
    return False


class Sampler(object):
    """Samples whole-phone power and temperature. Sources, in order:
    /sys power_supply (often blocked on Android 10+), then termux-battery-status."""
    BAT = "/sys/class/power_supply/battery/"

    def __init__(self, period, pid=None):
        self.samples, self.phase, self.stop_flag, self.period, self.pid = [], "idle", False, period, pid
        self.rss = []   # (time, phase, VmRSS MiB), sampled fast to catch transient peaks
        self.sources = {"power": None, "temp": None}
        self.tegra = Tegra() if which("tegrastats") else None
        self.use_tx = (self.tegra is None) and termux_battery() is not None
        self.sys_ram = []

    def _read(self):
        if self.tegra is not None:
            self.sources = {"power": "tegrastats board input (POM_5V_IN / VDD_IN)", "temp": "tegrastats max(CPU, GPU)"}
            if self.tegra.ram is not None: self.sys_ram.append((time.time(), self.phase, self.tegra.ram))
            return self.tegra.power, self.tegra.temp
        power = temp = None
        cur, volt = read_int(self.BAT + "current_now"), read_int(self.BAT + "voltage_now")
        if cur is not None and volt is not None and cur != 0:
            power = round(_amps(cur) * _volts(volt) * 1000, 1); self.sources["power"] = "sysfs"
        ts = []
        for z in range(40):
            t = read_int("/sys/class/thermal/thermal_zone%d/temp" % z)
            if t is not None and 0 < t < 150000:
                ts.append(t / 1000.0 if t > 200 else float(t))
        if ts:
            temp = max(ts); self.sources["temp"] = "sysfs thermal_zone max (SoC)"
        if (power is None or temp is None) and self.use_tx:
            b = termux_battery() or {}
            if power is None and b.get("current") and b.get("voltage"):
                power = round(_amps(b["current"]) * _volts(b["voltage"]) * 1000, 1); self.sources["power"] = "termux-battery-status"
            if temp is None and b.get("temperature") is not None:
                temp = float(b["temperature"]); self.sources["temp"] = "termux-battery-status (battery, not SoC)"
        return power, temp

    def run(self):
        while not self.stop_flag:
            p, t = self._read()
            self.samples.append((time.time(), self.phase, p, t))
            time.sleep(self.period)

    def run_rss(self):
        while not self.stop_flag and self.pid:
            m = proc_mem_mb(self.pid)
            if m and "VmRSS" in m:
                self.rss.append((time.time(), self.phase, m["VmRSS"]))
            time.sleep(0.2)

    def start(self):
        threading.Thread(target=self.run, daemon=True).start()
        threading.Thread(target=self.run_rss, daemon=True).start()

    def window(self, phase):
        return [s for s in self.samples if s[1] == phase]


def proc_mem_mb(pid):
    """VmHWM = peak resident, VmRSS = current resident (MiB)."""
    out = {}
    try:
        for line in open("/proc/%d/status" % pid):
            k = line.split(":")[0]
            if k in ("VmHWM", "VmRSS"):
                out[k] = round(int(line.split()[1]) / 1024.0, 1)
    except Exception:
        return None
    return out or None


def battery_pct():
    b = termux_battery()
    if b and b.get("percentage") is not None:
        return {"pct": b["percentage"], "plugged": b.get("plugged"), "t": time.time()}
    p = read_int("/sys/class/power_supply/battery/capacity")
    return {"pct": p, "plugged": None, "t": time.time()} if p is not None else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8080")
    ap.add_argument("--server-pid", type=int)
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--quant", default="unspecified")
    ap.add_argument("--n", type=int, default=500, help="test items for accuracy + latency (500 = full test set)")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--gen-n", type=int, default=30, help="prompts for the long-generation tokens/s run")
    ap.add_argument("--gen-tokens", type=int, default=64)
    ap.add_argument("--idle-seconds", type=int, default=60)
    ap.add_argument("--reasons", action="store_true", help="student v2: after the decision, generate the one-sentence reason")
    ap.add_argument("--reason-tokens", type=int, default=48)
    ap.add_argument("--sample-period", type=float, default=2.0, help="seconds between power/temp samples")
    ap.add_argument("--out", default="phone_bench_results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    base = a.server.rstrip("/")

    for _ in range(120):
        h = get_json(base + "/health")
        if h and h.get("status") == "ok":
            break
        time.sleep(1)
    else:
        raise SystemExit("llama-server not reachable at " + base)

    def ntok(text):
        return post(base + "/tokenize", {"content": text})["tokens"]

    def cut(text, n):
        t = ntok(text)
        return text if len(t) <= n else post(base + "/detokenize", {"tokens": t[:n]})["content"]

    def make_prompt(q, ctx):   # identical format to the training notebook (no-RAG)
        return "Abstract: " + cut(" ".join(ctx), ABS_TOK) + "\n" + "Question: " + cut(q.strip(), Q_TOK) + "\nAnswer (yes, no or maybe):"

    props = get_json(base + "/props") or {}
    slots = props.get("total_slots")
    n_ctx = (props.get("default_generation_settings") or {}).get("n_ctx") or props.get("n_ctx")
    print("server: total_slots=%s n_ctx=%s" % (slots, n_ctx))
    if slots and slots > 1:
        print("WARNING: %d slots -> RAM is inflated by extra KV cache. Restart llama-server with -np 1." % slots)

    pqal, gold = load_data()
    test = sorted(gold)[: a.n]
    print("building %d prompts ..." % len(test))
    prompts = [make_prompt(pqal[p]["QUESTION"], pqal[p]["CONTEXTS"]) for p in test]

    samp = Sampler(a.sample_period, a.server_pid); samp.start()
    info = device_info(); info.update(model_file=os.path.basename(a.model_file), quant=a.quant,
                                      model_size_mib=round(os.path.getsize(a.model_file) / 2**20, 1))
    print(json.dumps(info, indent=1))

    mem_idle = proc_mem_mb(a.server_pid) if a.server_pid else None
    bat0 = battery_pct()
    if a.idle_seconds:
        print("idle sampling %ds (model loaded) ..." % a.idle_seconds)
        samp.phase = "idle"; time.sleep(a.idle_seconds)

    def label(resp):
        best = {}
        for c in (resp.get("completion_probabilities") or [])[:1]:
            for t in (c.get("top_logprobs") or c.get("probs") or []):
                s = (t.get("token") or t.get("tok_str") or "").strip().lower()
                v = math.exp(t["logprob"]) if "logprob" in t else t.get("prob", 0)
                if s in LABELS:
                    best[s] = max(best.get(s, 0), v)
        if best:
            return max(best, key=best.get), False
        m = re.search(r"\b(yes|no|maybe)\b", resp.get("content", "").lower())
        return (m.group(1), False) if m else ("maybe", True)

    # ---- warm-up (not measured) ----
    for p in prompts[: a.warmup]:
        post(base + "/completion", {"prompt": p, "n_predict": 1, "temperature": 0, "cache_prompt": False})

    # ---- classification run: accuracy + latency ----
    samp.phase = "classify"; rows = []; t_cls0 = time.time()
    for i, (pm, p) in enumerate(zip(test, prompts)):
        t0 = time.time()
        r = post(base + "/completion", {"prompt": p, "n_predict": 1, "temperature": 0, "n_probs": 20, "cache_prompt": False})
        e2e = (time.time() - t0) * 1000
        lab, bad = label(r); tm = r.get("timings", {})
        row = {"pmid": pm, "gold": gold[pm], "pred": lab, "unparsed": bad, "prompt_tokens": tm.get("prompt_n"),
               "prompt_ms": tm.get("prompt_ms"), "prompt_tok_per_s": tm.get("prompt_per_second"), "e2e_ms": round(e2e, 1)}
        if a.reasons:   # second call: decision token appended, reason generated greedily (same as the Kaggle notebook)
            r2 = post(base + "/completion", {"prompt": p + " " + lab, "n_predict": a.reason_tokens, "temperature": 0,
                                             "stop": ["\n"], "cache_prompt": False})
            t2 = r2.get("timings", {})
            row.update(reason=r2.get("content", "").strip(" .").strip(), reason_tokens=t2.get("predicted_n"),
                       reason_tok_per_s=t2.get("predicted_per_second"), total_ms=round((time.time() - t0) * 1000, 1))
        rows.append(row)
        if (i + 1) % 50 == 0:
            acc = sum(x["pred"] == x["gold"] for x in rows) / len(rows)
            print("%d/%d  acc %.3f  last e2e %.0f ms" % (i + 1, len(test), acc, e2e))

    t_cls = time.time() - t_cls0
    # ---- long-generation run: tokens/s ----
    samp.phase = "generate"; gen = []
    for p in prompts[: a.gen_n]:
        r = post(base + "/completion", {"prompt": p, "n_predict": a.gen_tokens, "temperature": 0, "cache_prompt": False,
                                        "ignore_eos": True})
        tm = r.get("timings", {})
        gen.append({"gen_tokens": tm.get("predicted_n"), "gen_ms": tm.get("predicted_ms"), "gen_tok_per_s": tm.get("predicted_per_second")})
    samp.stop_flag = True
    if samp.tegra is not None: samp.tegra.stop()
    bat1 = battery_pct()
    mem_end = proc_mem_mb(a.server_pid) if a.server_pid else None

    acc = sum(x["pred"] == x["gold"] for x in rows) / len(rows)
    win = lambda ph, k: [s[k] for s in samp.window(ph)]
    pw = {ph: stats(win(ph, 2)) for ph in ("idle", "classify", "generate")}
    energy = None
    if pw["classify"] and pw["idle"]:
        mj_q = pw["classify"]["mean"] * (t_cls / len(rows))   # mW * s = mJ, whole phone
        energy = {"whole_phone_mJ_per_query": round(mj_q, 1),
                  "above_idle_mJ_per_query": round((pw["classify"]["mean"] - pw["idle"]["mean"]) * (t_cls / len(rows)), 1)}
    bat_drop = None
    if bat0 and bat1 and bat0["pct"] is not None and bat1["pct"] is not None:
        bat_drop = {"start_pct": bat0["pct"], "end_pct": bat1["pct"], "drop_pct": bat0["pct"] - bat1["pct"],
                    "minutes": round((bat1["t"] - bat0["t"]) / 60, 1), "plugged": bat1["plugged"],
                    "note": "1% resolution; crude. Valid only if unplugged."}
    summary = {
        "measured_on_device": True, "device": info, "n_test": len(rows),
        "accuracy": round(100 * acc, 1), "unparsed": sum(x["unparsed"] for x in rows),
        "pred_counts": {l: sum(x["pred"] == l for x in rows) for l in LABELS},
        "classification_latency": {"e2e_ms": stats([x["e2e_ms"] for x in rows]), "prompt_ms": stats([x["prompt_ms"] for x in rows]),
                                   "prompt_tokens": stats([x["prompt_tokens"] for x in rows]),
                                   "prompt_tok_per_s": stats([x["prompt_tok_per_s"] for x in rows])},
        "decision_plus_reason": ({"total_ms": stats([x.get("total_ms") for x in rows]),
                                  "reason_tokens": stats([x.get("reason_tokens") for x in rows]),
                                  "reason_tok_per_s": stats([x.get("reason_tok_per_s") for x in rows]),
                                  "examples": [{"pmid": x["pmid"], "pred": x["pred"], "reason": x.get("reason")} for x in rows[:5]]}
                                 if a.reasons else None),
        "generation": {"tokens_per_run": a.gen_tokens, "runs": len(gen), "gen_tok_per_s": stats([x["gen_tok_per_s"] for x in gen]),
                       "gen_ms": stats([x["gen_ms"] for x in gen])},
        "server": {"total_slots": slots, "n_ctx": n_ctx},
        "llama_server_mem_mb": {"after_load_idle": mem_idle, "end_of_run": mem_end,
                                "rss_by_phase": {ph: stats([r[2] for r in samp.rss if r[1] == ph]) for ph in ("idle", "classify", "generate")},
                                "note": "VmHWM = peak resident set. Must be measured with -np 1."} if a.server_pid else "pid not given",
        "battery_power_mw": dict(pw, source=samp.sources["power"],
                                 note="Whole-phone draw (battery current x voltage), unplugged. null = not exposed."),
        "energy_per_query": energy,
        "battery_drop": bat_drop,
        "temp_c": {"idle_max": max([t for t in win("idle", 3) if t is not None] or [None]),
                   "load_max": max([t for t in win("classify", 3) + win("generate", 3) if t is not None] or [None]),
                   "source": samp.sources["temp"]},
        "run_seconds": {"classify": round(t_cls, 1)},
        "system_ram_used_mb_tegrastats": ({ph: stats([r[2] for r in samp.sys_ram if r[1] == ph]) for ph in ("idle", "classify", "generate")}
                                          if samp.sys_ram else None),
        "settings": {"warmup": a.warmup, "temperature": 0, "batch_size": 1, "n_probs": 20, "cache_prompt": False,
                     "abs_tok": ABS_TOK, "q_tok": Q_TOK, "ctx": n_ctx, "slots": slots, "threads": "see llama-server -t"},
    }
    with open(os.path.join(a.out, "rss_trace_%s.csv" % a.quant), "w") as f:
        f.write("t_s,phase,rss_mb\n")
        t0 = samp.rss[0][0] if samp.rss else 0
        for t, ph, m in samp.rss:
            f.write("%.1f,%s,%s\n" % (t - t0, ph, m))
    with open(os.path.join(a.out, "per_query.jsonl"), "w") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")
    json.dump(summary, open(os.path.join(a.out, "summary_%s.json" % a.quant), "w"), indent=1)
    print(json.dumps(summary, indent=1))
    print("\nsaved ->", a.out)


if __name__ == "__main__":
    main()
