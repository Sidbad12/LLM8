#!/data/data/com.termux/files/usr/bin/bash
# Phone run for the MethodsX revision: the three GGUF files from Kaggle Part D, one after another.
#   bash run_phone.sh                  # all three: distil8 qwen4 qwen8
#   bash run_phone.sh distil8 qwen4    # only the two required ones
# Needs in this folder: edge_bench.py, results_part_D.json and the .gguf files below.
set -u
LS=${LS:-$HOME/llama.cpp/build/bin/llama-server}   # llama-server built at commit 5e2a182
REF=${REF:-results_part_D.json}
OUT=${OUT:-phone_results_v3}
T=${T:-4}          # threads: same as the earlier phone run and Kaggle Part D
COOL=${COOL:-180}  # seconds of cool-down between models, so throttling from one run doesn't slow the next
REASON_N=${REASON_N:-100}  # Qwen writes its one-sentence reason for the first N items (0 = all 500); decisions are scored on all 500

run () {  # file  tag  key-in-results_part_D.json  context  [extra args]
  local file=$1 tag=$2 key=$3 ctx=$4; shift 4
  if [ ! -f "$file" ]; then echo "!! missing $file - skipped"; return; fi
  echo; echo "=== $tag  start $(date +%H:%M) ==="
  pkill -f llama-server 2>/dev/null; sleep 2     # never benchmark a leftover server
  "$LS" -m "$file" -c "$ctx" -t "$T" -np 1 --port 8080 --cache-ram 0 > "server_$tag.log" 2>&1 &
  local pid=$!
  python edge_bench.py --model-file "$file" --quant "$tag" --server-pid "$pid" \
         --ref "$REF" --ref-key "$key" --out "$OUT" "$@" 2>&1 | tee "bench_$tag.log"
  kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
  echo "=== $tag  done $(date +%H:%M); cooling ${COOL}s ==="; sleep "$COOL"
}

[ -x "$LS" ] || { echo "llama-server not found at $LS (set LS=...)"; exit 1; }
export LLAMA_SERVER="$LS"   # so the summary records the version of the binary actually used
"$LS" --version 2>&1 | head -n 2
termux-wake-lock 2>/dev/null   # keep the CPU awake with the screen off

WHICH=${*:-"distil8 qwen4 qwen8"}
for w in $WHICH; do
  case $w in
    distil8) run distilgpt2_student-Q8_0.gguf   distil_Q8_0 distilgpt2-Q8_0          1024 ;;  # replaces the failing Q4 file
    qwen4)   run qwen35_08b_probe-Q4_K_M.gguf   qwen_Q4_K_M qwen35_08b_probe-Q4_K_M  1088 --reasons --reason-n "$REASON_N" ;;  # the paper's deployed model
    qwen8)   run qwen35_08b_probe-Q8_0.gguf     qwen_Q8_0   qwen35_08b_probe-Q8_0    1088 --reasons --reason-n "$REASON_N" ;;  # optional extra row
    *) echo "unknown: $w (use distil8, qwen4, qwen8)" ;;
  esac
done
termux-wake-unlock 2>/dev/null

# ---- one table for Table 7 ----
python - "$OUT" <<'EOF'
import glob, json, sys
rows = []
for f in sorted(glob.glob(sys.argv[1] + "/summary_*.json")):
    s = json.load(open(f)); d = s["device"]; lat = s["classification_latency"]["e2e_ms"] or {}
    mem = s.get("llama_server_mem_mb"); mem = mem.get("end_of_run") if isinstance(mem, dict) else None
    same = s.get("same_answer_as_kaggle_pct") or {}
    e = s.get("energy_per_query") or {}
    dr = s.get("decision_plus_reason") or {}; tot = dr.get("total_ms") or {}
    rows.append([d["quant"], d["model_size_mib"], s["accuracy"], "%s-%s" % tuple(s["accuracy_95ci"]),
                 same.get("pct"), same.get("kaggle_accuracy"), s["no_label_in_topk"],
                 round(lat.get("p50", 0) / 1000, 2), round(lat.get("p95", 0) / 1000, 2),
                 round(tot["p50"] / 1000, 2) if tot else None, dr.get("n_with_reason"), dr.get("empty_reasons"), dr.get("mean_words"),
                 (mem or {}).get("VmHWM"), e.get("whole_phone_mJ_per_query"), s["temp_c"]["load_max"]])
hdr = ["file", "MiB", "acc%", "95% CI", "same as Kaggle %", "Kaggle acc%", "no label",
       "median s", "p95 s", "median s +reason", "n reasons", "empty", "words", "peak RAM MiB", "mJ/query", "max temp C"]
print("\n" + " | ".join(hdr)); print(" | ".join("---" for _ in hdr))
for r in rows: print(" | ".join("-" if v is None else str(v) for v in r))
EOF
echo; echo "Send me: the table above + the folder $OUT (zip it) + server_*.log if anything failed."
