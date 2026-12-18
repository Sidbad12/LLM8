# ==== PubMedQA test-set leakage check: paste into ONE Kaggle cell, Internet ON, CPU is fine ====
# Checks every dataset used to train the teacher against the 500 official PubMedQA test items.
#   - PubMedQA subsets: PMID overlap + exact question match
#   - Other datasets (MedReason, medical-o1, Medical-R1-Distill): does any row contain a
#     test QUESTION (>=80% of its 5-grams) or a test ABSTRACT (>=30% of its 13-grams)?
import json, re, zlib, urllib.request, collections

RAW = "https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/"
pqal = json.loads(urllib.request.urlopen(RAW + "ori_pqal.json").read())
test = json.loads(urllib.request.urlopen(RAW + "test_ground_truth.json").read())
TEST = set(test)
print("test items:", len(TEST))

TOK = re.compile(r"[a-z0-9]+")
def toks(s): return TOK.findall(str(s).lower())
def grams(t, n): return [zlib.crc32(" ".join(t[i:i+n]).encode()) for i in range(max(1, len(t)-n+1))]

q_index, c_index = collections.defaultdict(set), collections.defaultdict(set)
q_len, c_len, q_norm = {}, {}, {}
for p in TEST:
    qt = toks(pqal[p]["QUESTION"]); ct = toks(" ".join(pqal[p]["CONTEXTS"]))
    q_norm[" ".join(qt)] = p
    nq = min(5, len(qt))                      # short questions (3-4 words) use their own length
    qg, cg = {(nq, g) for g in grams(qt, nq)}, set(grams(ct, 13))
    q_len[p], c_len[p] = len(qg), len(cg)
    for g in qg: q_index[g].add(p)
    for g in cg: c_index[g].add(p)

Q_SIZES = sorted({k[0] for k in q_index})

def row_text(r):
    out = []
    def walk(v):
        if isinstance(v, str): out.append(v)
        elif isinstance(v, dict): [walk(x) for x in v.values()]
        elif isinstance(v, (list, tuple)): [walk(x) for x in v]
    walk(r); return " ".join(out)

def check_text_rows(name, rows, show=5):
    hits, n = [], 0
    for i, r in enumerate(rows):
        n += 1
        t = toks(row_text(r))
        qc, cc = collections.Counter(), collections.Counter()
        for qn in Q_SIZES:
            for g in set(grams(t, qn)):
                for p in q_index.get((qn, g), ()): qc[p] += 1
        for g in set(grams(t, 13)):
            for p in c_index.get(g, ()): cc[p] += 1
        found = {p for p, k in qc.items() if k >= 0.8 * q_len[p]} | \
                {p for p, k in cc.items() if k >= 0.3 * c_len[p]}
        if found: hits.append((i, sorted(found)))
    test_hit = sorted({p for _, ps in hits for p in ps})
    print(f"{name:22s} rows={n:<7d} rows_with_test_content={len(hits):<5d} distinct_test_items_leaked={len(test_hit)}")
    for i, ps in hits[:show]: print(f"    row {i}: test PMIDs {ps}")
    return test_hit

def check_pubmedqa(name, ds):
    pm = [str(r["pubid"]) for r in ds]
    pm_hit = sorted(set(pm) & TEST)
    q_hit = sorted({q_norm[" ".join(toks(r["question"]))] for r in ds if " ".join(toks(r["question"])) in q_norm})
    print(f"{name:22s} rows={len(pm):<7d} pmid_overlap={len(pm_hit):<5d} question_overlap={len(q_hit)}")
    return sorted(set(pm_hit) | set(q_hit))

if __name__ == "__main__":
    from datasets import load_dataset
    results = {}
    # sanity check: this MUST report 500 (proves the check works)
    results["pqa_labeled"] = check_pubmedqa("pqa_labeled (sanity)", load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train"))
    results["pqa_artificial"] = check_pubmedqa("pqa_artificial", load_dataset("qiaojin/PubMedQA", "pqa_artificial", split="train"))
    results["pqa_unlabeled"] = check_pubmedqa("pqa_unlabeled", load_dataset("qiaojin/PubMedQA", "pqa_unlabeled", split="train"))
    results["MedReason"] = check_text_rows("MedReason", load_dataset("UCSC-VLAA/MedReason", split="train"))
    results["medical-o1"] = check_text_rows("medical-o1-reasoning", load_dataset("FreedomIntelligence/medical-o1-reasoning-SFT", "en", split="train"))
    results["Medical-R1"] = check_text_rows("Medical-R1-Distill", load_dataset("FreedomIntelligence/Medical-R1-Distill-Data", split="train"))
    json.dump(results, open("leakage_results.json", "w"), indent=1)
    print("\nsaved leakage_results.json  (lists of leaked test PMIDs per dataset)")
