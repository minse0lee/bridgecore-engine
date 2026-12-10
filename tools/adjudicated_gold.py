"""조정 전체본(300문항 · 1,800칸의 최종판정) → 정답 jsonl, 기존 정답과의 대조, 기존 실행 재채점. 2026-12-11.

    python tools/adjudicated_gold.py data/golden/labels/조정_전체본_2026-12-11.xlsx

- 정답: 최종판정이 '훼손'인 칸. 엔진을 다시 돌리지 않고 기록된 실행만 다시 채점한다.
- 기존 정답: 시험 200 = consensus_test_2026-11-24_확정.jsonl(final), 개발 100 = consensus_dev_2026-11-22.jsonl(최초판정 다수결).
"""
import json, re, sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "tools"))
from eval_test200 import AX, counts, load_run, prf, sent_counts  # noqa: E402
from openpyxl import load_workbook

def read_adj(x):
    ws = load_workbook(x, data_only=True)["평가"]; out = []
    for r in ws.iter_rows(min_row=9, values_only=True):
        if r[0] and re.match(r"P\d{3}$", str(r[0])):
            out.append({"item_id": r[0], "axis": r[1], "first": r[2], "first_severity": r[3], "final": r[8], "final_severity": r[9],
                        "reason": r[10], "opinion": r[11], "type": r[12], "split": r[13], "in_189": r[14] == "대상"})
    return out

def jl(p): return [json.loads(l) for l in open(p, encoding="utf-8")]
def f(x): return "—" if x is None else f"{x:.3f}"

def main(x):
    adj = read_adj(x); assert len(adj) == 1800 and len({(a["item_id"], a["axis"]) for a in adj}) == 1800
    out = ROOT / "data/golden/gold_adjudicated_2026-12-11.jsonl"
    with open(out, "w", encoding="utf-8") as fh:
        for a in adj: fh.write(json.dumps(dict(a, violated="훼손" if a["final"] == "훼손" else "훼손 아님"), ensure_ascii=False) + "\n")
    new = {(a["item_id"], a["axis"]): a for a in adj}
    gnew = {k: a["final"] == "훼손" for k, a in new.items()}
    test = {(c["item_id"], c["axis"]): c for c in jl(ROOT / "data/golden/consensus_test_2026-11-24_확정.jsonl")}
    dev = {(c["item_id"], c["axis"]): c for c in jl(ROOT / "data/golden/consensus_dev_2026-11-22.jsonl")}
    gold_old = {**{k: (None if c["violated"] is None else c["violated"] == "훼손") for k, c in dev.items()},
                **{k: c["final"] == "훼손" for k, c in test.items()}}
    print(f"저장: {out.relative_to(ROOT)} · 최종판정 {dict(Counter(a['final'] for a in adj))}")
    for name, old, fld in (("시험 200(11/24 확정본의 final)", test, "final"), ("개발 100(11/22 다수결)", dev, "majority3")):
        keys = sorted(old); diff = [(k, old[k].get(fld), new[k]["final"]) for k in keys if old[k].get(fld) != new[k]["final"]]
        vio = [(k, o, n) for k, o, n in diff if (o == "훼손") != (n == "훼손")]
        print(f"\n[{name}] {len(keys)}칸 · 훼손: 기존 {sum(gold_old[k] is True for k in keys)} → 새 {sum(gnew[k] for k in keys)}"
              f" · 판정이 다른 칸 {len(diff)} · 그중 훼손 여부가 바뀐 칸 {len(vio)}")
        print("   바뀐 방향:", Counter((o, n) for _, o, n in diff).most_common(8))
        if name.startswith("시험"):
            in189 = [k for k in keys if new[k]["in_189"]]
            print(f"   11/24에 합의한 189칸 중 새 파일과 판정이 다른 칸: {sum(1 for k in in189 if test[k]['final'] != new[k]['final'])}")
            sev = [k for k in keys if test[k]["final"] == "훼손" and new[k]["final"] == "훼손" and test[k].get("final_severity") != new[k]["final_severity"]]
            print(f"   둘 다 훼손인데 심각도가 다른 칸: {len(sev)}")
        for k, o, n in vio[:60]: print("    ", k[0], k[1], o, "→", n, "|", (new[k]["type"] or ""), "|", str(new[k]["reason"] or "")[:70])
    against = Counter()
    for a in adj:
        m = re.match(r"(\S+) 2 · (\S+) 1", str(a["first"]))
        if m and a["final"] != m.group(1): against[(a["split"], a["first"], a["final"])] += 1
    print("\n다수 의견과 다르게 정한 칸:", sum(against.values()), dict(against))
    print("논의 필요 표시:", [(a["item_id"], a["axis"], a["final"], a["opinion"]) for a in adj if a["opinion"]])
    split = {a["item_id"]: a["split"] for a in adj}
    runs = [("시험 200 · v1.1", ["golden_test200_v1_1_r1", "golden_test200_v1_1_r2"], "시험"), ("시험 200 · v2", ["golden_test200_v2_r1", "golden_test200_v2_r2"], "시험"),
            ("시험 200 · 일반 지시(축별)", ["golden_test200_genericaxes_r1", "golden_test200_genericaxes_r2"], "시험"),
            ("개발 100 · v1.1", ["golden_dev100_v1_1_r1", "golden_dev100_v1_1_r2"], "개발"), ("개발 100 · v2e", [f"golden_dev100_v2e_r{i}" for i in range(1, 6)], "개발"),
            ("개발 100 · Gemma", ["golden_dev100_gemma4_bf16_r1"], "개발")]
    print("\n재채점(실행 평균) — 축 단위 P / R / F1 · 문장 단위 P / R / F1")
    for name, rs, sp in runs:
        items = sorted(i for i, s in split.items() if s == sp); row = []
        for gold in (gold_old, gnew):
            ax, se = [], []
            for r in rs:
                if not (ROOT / "runs" / r / "outputs.jsonl").exists(): continue
                e, _ = load_run(ROOT / "runs" / r); ax.append(prf(*counts(gold, e, items))); se.append(prf(*sent_counts(gold, e, items)))
            mean = lambda xs, j: sum(v[j] for v in xs) / len(xs) if xs else None
            row.append("축 " + " / ".join(f(mean(ax, j)) for j in range(3)) + " · 문장 " + " / ".join(f(mean(se, j)) for j in range(3)))
        print(f"  {name} (실행 {len(rs)}개)\n     기존 정답: {row[0]}\n     새 정답:   {row[1]}")

if __name__ == "__main__":
    main(sys.argv[1])
