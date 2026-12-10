"""12/11 GPU 실행(1장 310문장) 분석: 선별을 쓴 경우(work_a)와 뺀 경우(work_a_all), 한국어 편집, 형식 실패, 비용.
    python tools/gpu_day_2026_12_11_analysis.py
"""
import json, os
from collections import Counter
from pathlib import Path
R = Path(__file__).resolve().parents[1] / "runs/gpu_day_2026-12-11"
jl = lambda p: [json.loads(l) for l in open(R / p, encoding="utf-8") if l.strip()]
A = {r["id"]: r for r in jl("work_a/out/6_final.jsonl")}; B = {r["id"]: r for r in jl("work_a_all/out/6_final.jsonl")}
fa = {r["id"]: r for r in jl("work_a/out/2_flags.jsonl")}; fb = {r["id"]: r for r in jl("work_a_all/out/2_flags.jsonl")}
sel = {r["id"] for r in jl("work_a/out/3_selected.jsonl")}
tri = {r["id"]: r for r in jl("work_a/out/3_triage/outputs.jsonl")}
print(f"문장 {len(A)} · 짚임 {len(fa)} ({len(fa)/len(A):.1%}) · 심각도 {dict(Counter(r['top_severity'] for r in fa.values()))}")
print(f"축별 지적 수 {dict(Counter(f['axis'] for r in fa.values() for f in r['flags']))}")
print(f"선별: 고침 {len(sel)} · 유지 {len(fa) - len(sel)} · 고침 비율 {len(sel)/len(fa):.0%} · 심각도별 고침 "
      + str({s: f"{sum(1 for i in sel if fa[i]['top_severity'] == s)}/{sum(1 for r in fa.values() if r['top_severity'] == s)}" for s in ('minor', 'major', 'critical')}))
print("\n[선별을 쓴 경우] 재번역 22 →", dict(Counter(A[i]["status"] for i in sel)), "| 되돌린 이유", dict(Counter(A[i]["why"] for i in sel if A[i]["status"] == "되돌림")))
allf = [i for i in fb]
print("[선별을 뺀 경우] 재번역", len(allf), "→", dict(Counter(B[i]["status"] for i in allf)), "| 되돌린 이유", dict(Counter(B[i]["why"][:22] for i in allf if B[i]["status"] == "되돌림")))
common = [i for i in fa if i in fb]
for name, ids in (("선별 고침", [i for i in common if i in sel]), ("선별 유지", [i for i in common if i not in sel])):
    print(f"  {name} {len(ids)}문장이 '전부 재번역'에서 받은 결과: {dict(Counter(B[i]['status'] for i in ids))}")
same = sum(1 for i in sel if i in B and A[i]["mt"] == B[i]["mt"])
print(f"  선별 고침 22문장 중 두 실행의 최종 번역이 글자까지 같은 문장 {same}")
print("  최종적으로 남은 지적(재검증 기준):", "선별 씀", dict(Counter(A[i]["severity_now"] for i in fa)), "| 선별 뺌", dict(Counter(B[i]["severity_now"] for i in fb)))
print("\n[한국어 편집] 바뀐 문장", sum(1 for r in A.values() if r["edit"]), dict(Counter(r["edit"] for r in A.values() if r["edit"])), "| 되돌린 이유", dict(Counter(r["edit_why"][:24] for r in A.values() if r["edit"] == "되돌림")))
ed = {r["id"]: r for r in jl("work_a/out/5_edit.jsonl")}
import difflib
sizes = []
for i, r in A.items():
    if r["edit"]:
        a, b = ed[i]["mt_prev"], ed[i]["mt"]; sizes.append(1 - difflib.SequenceMatcher(None, a, b).ratio())
sizes.sort(); print(f"  바뀐 정도(글자 기준 달라진 비율): 중앙값 {sizes[len(sizes)//2]:.1%} · 가장 큰 것 {sizes[-1]:.1%} · 10% 넘게 바뀐 문장 {sum(s > 0.1 for s in sizes)}")
print("  편집이 손댄 문장 중 엔진이 처음에 짚었던 문장:", sum(1 for i, r in A.items() if r["edit"] and i in fa), "/", sum(1 for r in A.values() if r["edit"]))
print("\n[형식 실패] 판정을 끝내 못 받은 문장")
for w, d in (("work_a", "2_verify"), ("work_a", "6_recheck"), ("work_a", "6b_recheck_edit"), ("work_a_all", "2_verify"), ("work_a_all", "6_recheck")):
    rows = jl(f"{w}/out/{d}/outputs.jsonl"); last = {}
    for r in rows: last[r["item_id"]] = r
    bad = [i for i, r in last.items() if r.get("errors") or not r.get("output")]
    retried = len(rows) - len(last)
    print(f"  {w}/{d}: 문항 {len(last)} · 다시 물은 횟수 {retried} · 끝내 실패 {len(bad)} {bad}")
tot = Counter()
for w, d in (("work_smoke", "2_verify"), ("work_smoke", "3_triage"), ("work_smoke", "6_recheck"), ("work_smoke", "6b_recheck_edit"), ("work_a", "2_verify"), ("work_a", "3_triage"), ("work_a", "6_recheck"), ("work_a", "6b_recheck_edit"), ("work_a_all", "6_recheck")):
    for r in jl(f"{w}/out/{d}/outputs.jsonl"):
        for k, v in (r.get("usage") or {}).items():
            if isinstance(v, (int, float)): tot[k] += v
cost = (tot["input_tokens"] * 2 + tot["cache_creation_input_tokens"] * 2.5 + tot["cache_read_input_tokens"] * 0.2 + tot["output_tokens"] * 10) / 1e6
print(f"\n[API] 기록된 응답 기준 약 {cost:.2f}달러(선별 뺀 실행의 검증은 a의 것을 복사해 중복 제외, 그 실행에서 새로 판정한 3문장은 빠짐) · 토큰 {dict(tot)}")
