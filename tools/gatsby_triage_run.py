"""개츠비: 엔진이 짚은 문장(방침+뒤 문맥 조건, 146문장)에 선별 단계를 돌린다. 2026-12-09.

    python tools/gatsby_triage_run.py --pool unseen --name v0_unseen            # 요청만 만들고 비용 가늠
    python tools/gatsby_triage_run.py --pool unseen --name v0_unseen --live     # 실제 호출(API 비용)
    python tools/gatsby_triage_run.py --pool seen --check-render                # 12/3 시험 입력과 글자가 같은지 확인

pool
  seen    사람이 재번역 전후를 고른 80문장(human_check_80)
  unseen  재번역으로 실제 바뀐 142문장 가운데 사람이 아직 안 본 62문장
  all     짚인 146문장 전부
선별은 재번역 결과를 보지 않는다. 입력은 원문, 앞뒤 5문장, 재번역 전 번역, 엔진의 지적뿐이다.
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bridgecore import triage  # noqa: E402
from bridgecore.runner import USAGE_KEYS, get_client  # noqa: E402

D = ROOT / "data/book/gatsby"
N_CTX = 5


def jl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8")]


def load():
    flags = {r["id"]: r for r in jl(D / "retrans/flags_pipe_policy_next5.jsonl")}
    re_ = {r["id"]: r for r in jl(D / "retrans/retrans_reason_pipe_policy_next5.jsonl")}
    mt = {r["id"]: r["mt"] for r in jl(D / "mt/policy_policy_next5.jsonl")}
    body = [s for s in jl(D / "sentences.jsonl") if s["kind"] == "body" and s.get("translate")]
    pos = {s["id"]: n for n, s in enumerate(body)}
    seen = [r["id"] for r in jl(D / "retrans/human_check_80_2026-12-02.jsonl")]
    return flags, re_, mt, body, pos, seen


def neighbors(i, body, pos, mt, lo, hi):
    ch = body[pos[i]]["chapter"]
    return [{"en": body[k]["en"], "mt": mt.get(body[k]["id"])} for k in range(pos[i] + lo, pos[i] + hi)
            if 0 <= k < len(body) and k != pos[i] and body[k]["chapter"] == ch]


def item_text(i, flags, body, pos, mt, with_tr):
    return triage.render_item(flags[i], neighbors(i, body, pos, mt, -N_CTX, 0),
                              neighbors(i, body, pos, mt, 1, N_CTX + 1), with_tr)


def pool_ids(name, flags, re_, seen):
    changed = sorted(i for i in flags if re_[i]["changed"])
    if name == "seen":
        return sorted(seen)
    if name == "unseen":
        return [i for i in changed if i not in set(seen)]
    return sorted(flags)


def check_render(flags, body, pos, mt, seen):
    d = D / "retrans/triage_test_2026-12-03"
    old = (d / "batch_0.txt").read_text(encoding="utf-8") + "\n" + (d / "batch_1.txt").read_text(encoding="utf-8")
    blocks = {b.split("\n")[0][1:]: b.strip() for b in re.split(r"\n(?=#S\d+)", old) if b.strip()}
    same = sum(item_text(i, flags, body, pos, mt, False).strip() == blocks.get(i) for i in seen)
    print(f"12/3 시험 입력과 글자가 같은 문장: {same}/{len(seen)}")
    for i in seen:
        if item_text(i, flags, body, pos, mt, False).strip() != blocks.get(i):
            print("다름:", i); break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="v0"); ap.add_argument("--pool", default="unseen", choices=["seen", "unseen", "all"])
    ap.add_argument("--name"); ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--out-root", default=str(ROOT / "runs")); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int); ap.add_argument("--live", action="store_true")
    ap.add_argument("--check-render", action="store_true")
    a = ap.parse_args()
    flags, re_, mt, body, pos, seen = load()
    if a.check_render:
        return check_render(flags, body, pos, mt, seen)
    spec = triage.load_spec(a.spec)
    intro = (D / "triage/book_intro.txt").read_text(encoding="utf-8")
    people = (D / "triage/people.txt").read_text(encoding="utf-8")
    ids = pool_ids(a.pool, flags, re_, seen)[: a.limit]
    fp = triage.fingerprint(spec, intro, people)
    out = Path(a.out_root) / f"triage_{a.name or spec['name'] + '_' + a.pool}"
    texts = {i: item_text(i, flags, body, pos, mt, bool(spec.get("with_translations"))) for i in ids}
    chars = sum(len(t) for t in texts.values()) + len(triage.system_text(spec, intro, people)) * len(ids)
    print(f"사양 {spec['name']} ({fp}) · {a.pool} {len(ids)}문장 · 모델 {a.model} · 입력 글자 수 합계 {chars:,}")
    done = triage.run_items(get_client() if a.live else None, spec, intro, people, texts, a.model, out, a.workers,
                             extra_meta={"pool": a.pool, "n_ctx": N_CTX, "flags_file": "flags_pipe_policy_next5.jsonl"})
    if not a.live:
        print(f"요청만 만들었습니다({out}). 실제 호출은 --live. 남은 문장 {len(ids) - len(done)}"); return
    tot = {k: sum((r.get("usage") or {}).get(k, 0) for r in jl(out / "outputs.jsonl")) for k in USAGE_KEYS}
    print(f"끝: 판정 {len(done)}/{len(ids)} · 다시 번역 {sum(bool(r['fix']) for r in done.values())} · 토큰 {tot}")


if __name__ == "__main__":
    main()
