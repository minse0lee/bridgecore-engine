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
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bridgecore import triage  # noqa: E402
from bridgecore.runner import USAGE_KEYS, _dump, _get, get_client  # noqa: E402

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


def call_one(client, spec, i, req, out):
    t0 = time.time()
    try:
        resp = client.messages.create(**req)
    except Exception as e:
        return {"id": i, "output": None, "errors": [f"API 오류 {e.__class__.__name__}: {e}"], "usage": None}
    (out / "raw" / f"{i}.json").write_text(_dump(resp), encoding="utf-8")
    texts = [_get(b, "text") or "" for b in (_get(resp, "content") or []) if _get(b, "type") == "text"]
    output, errs = triage.parse_output(spec, "".join(texts)) if texts else (None, ["text 블록 없음"])
    if _get(resp, "stop_reason") == "max_tokens":
        errs.append("max_tokens에서 잘림")
    u = _get(resp, "usage")
    usage = {k: (_get(u, k) or 0) for k in USAGE_KEYS} if u is not None else None
    return {"id": i, "model": _get(resp, "model"), "output": output, "fix": triage.is_fix(spec, output),
            "errors": errs, "usage": usage, "seconds": round(time.time() - t0, 1)}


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
    (out / "raw").mkdir(parents=True, exist_ok=True)
    meta = {"spec": spec["name"], "fingerprint": fp, "model": a.model, "pool": a.pool, "n": len(ids),
            "n_ctx": N_CTX, "effort": "medium", "flags_file": "flags_pipe_policy_next5.jsonl"}
    mp = out / "meta.json"
    if mp.exists() and json.loads(mp.read_text(encoding="utf-8")).get("fingerprint") != fp:
        sys.exit(f"같은 실행 이름에 다른 사양이 섞입니다: {out.name}. --name을 바꾸세요.")
    mp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    reqs = {i: triage.build_request(spec, intro, people, item_text(i, flags, body, pos, mt, bool(spec.get("with_translations"))), a.model)
            for i in ids}
    with open(out / "requests.jsonl", "w", encoding="utf-8") as f:
        for i in ids:
            f.write(json.dumps({"id": i, "request": reqs[i]}, ensure_ascii=False) + "\n")
    chars = sum(len(r["system"]) + len(r["messages"][0]["content"]) for r in reqs.values())
    print(f"사양 {spec['name']} ({fp}) · {a.pool} {len(ids)}문장 · 모델 {a.model} · 입력 글자 수 합계 {chars:,}")
    op = out / "outputs.jsonl"
    done = {}
    if op.exists():
        for r in jl(op):
            if r.get("output") and not r.get("errors"):
                done[r["id"]] = r
    todo = [i for i in ids if i not in done]
    if not a.live:
        print(f"요청만 만들었습니다({out}). 실제 호출은 --live. 남은 문장 {len(todo)}"); return
    client = get_client()
    with ThreadPoolExecutor(a.workers) as ex, open(op, "a", encoding="utf-8") as f:
        for n, rec in enumerate(ex.map(lambda i: call_one(client, spec, i, reqs[i], out), todo), 1):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            u = rec.get("usage") or {}
            print(f"[{n}/{len(todo)}] {rec['id']} {'오류 ' + rec['errors'][0][:80] if rec['errors'] else (rec['output'] or {}).get(spec['decision_key'])}"
                  f" · in {u.get('input_tokens', 0)} out {u.get('output_tokens', 0)}", flush=True)
            done[rec["id"]] = rec if not rec["errors"] else done.get(rec["id"])
    ok = [r for r in done.values() if r]
    tot = {k: sum((r.get("usage") or {}).get(k, 0) for r in jl(op)) for k in USAGE_KEYS}
    print(f"끝: 판정 {len(ok)}/{len(ids)} · 다시 번역 {sum(bool(r['fix']) for r in ok)} · 토큰 {tot}")


if __name__ == "__main__":
    main()
