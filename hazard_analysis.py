#Hazard-confusion analysis: for each run, how often does retrieval rank a wrong-hazard ("trap") chunk
#next to or above the right one, and how often does the answer contain wrong-hazard advice?
import argparse
import csv
from pathlib import Path

from rag import REFUSAL, read_jsonl


def rank_of(ids, targets):
    return next((i for i, c in enumerate(ids, 1) if c in targets), None)  #1-based, None = not in the top 10


def has_all(text, needs):
    low = text.lower()
    return all(any(alt.strip().lower() in low for alt in need.split("|")) for need in needs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run_*.jsonl files (generation optional)")
    ap.add_argument("--questions", default="questions_hazard.jsonl")
    ap.add_argument("--out", default="results/hazard_analysis.csv")
    a = ap.parse_args()

    qs = {q["id"]: q for q in read_jsonl(a.questions)}
    bad = [f"{q['id']}: {k} not filled in" for q in qs.values() for k in ("gold_chunks", "trap_chunks") if "TODO" in q[k]]
    if bad:
        raise SystemExit("Fill in the chunk ids first:\n  " + "\n  ".join(bad))

    rows = []
    for path in a.runs:
        name = Path(path).stem.replace("run_", "", 1)
        for rec in read_jsonl(path):
            q = qs.get(rec["id"])
            if q is None:
                continue
            ids = [c for c, _ in rec["ranking"]]
            top = rec["retrieved"]  #what the generator actually reads
            g, t = rank_of(ids, set(q["gold_chunks"])), rank_of(ids, set(q["trap_chunks"]))
            ans = rec["answer"]
            row = {"run": name, "id": q["id"], "hazard": q["hazard"], "confusable": q["confusable"],
                   "gold_rank": g or 0, "trap_rank": t or 0,
                   "trap_in_context": int(any(c in q["trap_chunks"] for c in top)),
                   "trap_above_gold": int(t is not None and (g is None or t < g)),
                   "gold_in_context": int(any(c in q["gold_chunks"] for c in top)),
                   "answer": "", "correct": "", "wrong_advice": "", "refused": ""}
            if ans is not None:
                row.update(answer=ans.replace("\n", " "),
                           refused=int(ans.startswith(REFUSAL)),
                           correct=int(not ans.startswith(REFUSAL) and has_all(ans, q["gold_contains"])),
                           wrong_advice=int(any(w.lower() in ans.lower() for w in q["wrong_contains"])))
            rows.append(row)
    if not rows:
        raise SystemExit("No matching questions in the runs.")

    Path(a.out).parent.mkdir(exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{'run':22s}{'n':>3}{'trap in ctx':>12}{'trap>gold':>10}{'gold in ctx':>12}{'correct':>9}{'wrong adv.':>11}")
    for name in dict.fromkeys(r["run"] for r in rows):
        rs = [r for r in rows if r["run"] == name]
        n = len(rs)
        gen = rs[0]["correct"] != ""
        print(f"{name:22s}{n:>3}{sum(r['trap_in_context'] for r in rs):>12}{sum(r['trap_above_gold'] for r in rs):>10}"
              f"{sum(r['gold_in_context'] for r in rs):>12}"
              f"{(str(sum(r['correct'] or 0 for r in rs)) if gen else '-'):>9}"
              f"{(str(sum(r['wrong_advice'] or 0 for r in rs)) if gen else '-'):>11}")
    print(f"\nWrote {a.out}. 'wrong adv.' is a phrase match: read the flagged answers by hand (a negation like"
          f" 'do not go inland' also matches).")


if __name__ == "__main__":
    main()
