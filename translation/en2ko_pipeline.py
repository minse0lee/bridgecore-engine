"""영→한 번역 파이프라인(시험판): 번역 → 검증 → 선별 → 재번역 → 최종 확인 → 산출을 한 명령으로 잇는다.

    python translation/en2ko_pipeline.py --work WORK --init-gatsby          # 작업 폴더를 개츠비 자료로 채움
    python translation/en2ko_pipeline.py --work WORK --chapters I           # 실제 실행(GPU 서버 + API 키)
    python translation/en2ko_pipeline.py --work WORK --chapters I --mt fake --api fake   # 모델·API 없이 연결만 확인

작업 폴더(WORK)
    sentences.jsonl        책 문장(필수)
    book.json              {"conf": {자료명, 저자·기관, 장르, 출처, 목적, 매체 ...}}
    policy_translate.txt   번역 지침에 붙일 방침(없어도 됨)
    policy_engine.md       검증엔진에 줄 방침(없어도 됨)
    triage/book_intro.txt, triage/people.txt   선별 단계에 줄 책 소개와 인물 관계
    terms.tsv              원문 낱말<TAB>정한 번역어 (없어도 됨, 최종 확인의 용어 점검용)
    decide.md              사람이 정해야 할 것(없어도 됨, 산출물에 그대로 실림)
    out/                   단계별 결과. 중간에 끊겨도 같은 명령으로 이어서 한다.

단계와 결과 파일
    1 번역        Gemma, 문단 단위, 앞 5문단·뒤 5문단 문맥, 방침        out/1_translation.jsonl
    2 검증        6축 엔진(v1.1), 앞뒤 5문장, 방침                     out/2_verify/  out/2_flags.jsonl
    3 선별        짚인 문장을 다시 번역시킬지 정함(재번역은 보지 않음)   out/3_triage/  out/3_selected.jsonl
    4 재번역      고른 문장만. 지적한 부분만 고치고 따옴표를 지키게 함   out/4_retrans.jsonl
    6 최종 확인   코드 점검(따옴표·용어) + 엔진 재검증 → 채택/되돌림     out/6_recheck/ out/6_final.jsonl
    7 산출        번역본, 검증 보고서, 정해야 할 것, 요약              out/7_*
  (0 준비는 작업 폴더의 방침 파일을 읽는 것으로 대신한다. 5 한국어 편집은 아직 없다.)

지금 한계
- 번역 지침의 책 소개 문장(gemma_translate.SYSTEM)은 개츠비로 고정돼 있다. 다른 책은 그 부분을 바꿔야 한다.
- 재번역 지침에 더한 따옴표 문장과 최종 확인의 채택 규칙은 GPU에서 돌려 본 적이 없다(연결만 확인).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "translation", ROOT / "tools" / "engine_kit"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import gatsby_full_gpu as G  # noqa: E402
import gatsby_policy_gpu as P  # noqa: E402
import gatsby_retranslate_gpu as R  # noqa: E402
import gemma_translate as gt  # noqa: E402
import verify as V  # noqa: E402
from bridgecore import triage  # noqa: E402
from bridgecore.constants import AXES, VIOLATED  # noqa: E402

N_CTX, N_NEXT, N_SENT_CTX = 5, 5, 5
MODEL = "claude-sonnet-5-5"
RANK = {None: 0, "minor": 1, "major": 2, "critical": 3}
QUOTES = "\"“”„‟«»「」『』"
KEEP_QUOTES = ("- 원문에 따옴표가 있으면 번역에도 따옴표를 둡니다. 현재 번역에 있는 따옴표를 없애지 않습니다.\n")
STAGES = ["translate", "verify", "triage", "retranslate", "final", "output"]


def jl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()] if Path(p).exists() else []


def wl(p, rows):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def say(*a):
    print(time.strftime("[%H:%M]"), *a, flush=True)


def read_opt(p: Path) -> str:
    return p.read_text(encoding="utf-8").strip() if p.exists() else ""


# ───────────────────────── 번역 모델 쪽 ─────────────────────────
class GemmaMT:
    """GPU의 Gemma. gatsby_policy_gpu.gen과 같은 방식으로 생성하되 system 글을 밖에서 받는다."""
    def __init__(self, allb, bs):
        self.m = G.Gemma(gt, allb, bs)
        self.bs, self.meta = bs, self.m.meta

    def gen(self, system, packs, sample=False, kind="translate"):
        m, torch = self.m, self.m.torch
        with torch.inference_mode():
            texts = [m.processor.apply_chat_template(
                [{"role": "system", "content": system}, {"role": "user", "content": u}],
                tokenize=False, add_generation_prompt=True, enable_thinking=G.CFG["thinking"]) for _, u in packs]
            enc = m.processor(text=texts, return_tensors="pt", padding=True).to(m.model.device)
            n_in = enc["input_ids"].shape[1]
            need = max(len(p[0]) for p in packs) * 200 + 300
            out = m.model.generate(**enc, max_new_tokens=need, **(G.SAMPLE if sample else dict(do_sample=False)))
            res = []
            for (sents, _), ids in zip(packs, out[:, n_in:]):
                raw, content, think = m.split_answer(ids)
                res.append(G._check(gt, sents, content, raw, len(think), int((ids != m.processor.tokenizer.pad_token_id).sum())))
            return res

    def is_oom(self, e):
        return self.m.is_oom(e)

    def free(self):
        self.m.free()


class FakeMT:
    """모델 없이 연결만 확인: '번역:'·'재번역:'을 원문 앞에 붙인다. 따옴표는 원문 그대로 남는다."""
    def __init__(self, allb=None, bs=4):
        self.bs, self.meta = bs, {"model": "fake", "runtime": "fake"}

    def gen(self, system, packs, sample=False, kind="translate"):
        tag = "번역:" if kind == "translate" else "재번역:"
        res = []
        for sents, _ in packs:
            content = json.dumps({"translations": [{"id": s["id"], "ko": tag + s["en"]} for s in sents]}, ensure_ascii=False)
            res.append(G._check(gt, sents, content, content, 0, 10))
        return res

    def is_oom(self, e):
        return False

    def free(self):
        pass


class ReplayMT(FakeMT):
    """기록된 번역·재번역을 그대로 돌려준다(연결 확인용). 기록에 없는 문장은 형식 오류로 처리된다."""
    def __init__(self, translations: dict, retrans: dict, bs=4):
        super().__init__(bs=bs)
        self.t, self.r, self.meta = translations, retrans, {"model": "replay", "runtime": "replay"}

    def gen(self, system, packs, sample=False, kind="translate"):
        src = self.t if kind == "translate" else self.r
        res = []
        for sents, _ in packs:
            content = json.dumps({"translations": [{"id": s["id"], "ko": src.get(s["id"], "")} for s in sents]}, ensure_ascii=False)
            res.append(G._check(gt, sents, content, content, 0, 10))
        return res


def _generate(mt, system, packs: dict, kind: str, on_ok, raw_log: Path):
    """packs: 문단 번호 → (문장들, user 글). 짧은 것부터 묶어 생성하고, 형식이 깨진 문단은 샘플링으로 한 번 더."""
    order = sorted(packs, key=lambda k: len(packs[k][1]))
    bs, i, fails, t0 = mt.bs, 0, [], time.time()
    with open(raw_log, "a", encoding="utf-8") as log:
        while i < len(order):
            chunk = order[i:i + bs]
            try:
                res = mt.gen(system, [packs[k] for k in chunk], kind=kind)
            except Exception as e:
                if not mt.is_oom(e) or bs == 1:
                    raise
                mt.free(); bs = max(1, bs // 2); say("메모리 부족 → 묶음", bs); continue
            for k, r in zip(chunk, res):
                if r["err"]:
                    fails.append(k); log.write(json.dumps({"k": k, "err": r["err"], "raw": r["raw"]}, ensure_ascii=False) + "\n")
                else:
                    on_ok(r, False)
            i += len(chunk)
            if (i // bs) % 5 == 0 or i >= len(order):
                el = time.time() - t0
                say(f"  {i}/{len(order)} 문단 · {el / 60:.1f}분 · 실패 {len(fails)}")
        left = []
        for k in fails:
            r = mt.gen(system, [packs[k]], sample=True, kind=kind)[0]
            if r["err"]:
                left.append(k); log.write(json.dumps({"k": k, "err": r["err"], "raw": r["raw"], "sampling": True}, ensure_ascii=False) + "\n")
            else:
                on_ok(r, True)
    return left


def translate_system(policy: str) -> str:
    return gt.SYSTEM + (("\n" + policy + "\n") if policy else "") + gt.FORMAT


def retrans_system(policy: str) -> str:
    return gt.SYSTEM + (("\n" + policy + "\n") if policy else "") + R.REVISE["reason"] + KEEP_QUOTES + gt.FORMAT


# ───────────────────────── 1 번역 ─────────────────────────
def stage_translate(W: Path, make_mt, allb, idx, policy: str, limit: int = 0):
    out = W / "out/1_translation.jsonl"
    done = {r["id"]: r for r in jl(out)}
    ks = idx[:limit] if limit else idx
    want = [s["id"] for k in ks for s in allb[k]["sents"] if s["translate"]]
    todo = [k for k in ks if any(s["translate"] and s["id"] not in done for s in allb[k]["sents"])]
    system = translate_system(policy)
    say(f"1 번역: 문단 {len(ks)}(문장 {len(want)}) · 이미 한 문장 {len(set(want) & set(done))} · 이번에 할 문단 {len(todo)}"
        f" · 방침 {'있음' if policy else '없음'} · 지침 지문 {hashlib.sha256(system.encode()).hexdigest()[:12]}")
    if todo:
        mt = make_mt()
        packs = {k: P.user_text(gt, allb, k, N_CTX, N_NEXT) for k in todo}

        def ok(r, sampled):
            with open(out, "a", encoding="utf-8") as f:
                for s in r["sents"]:
                    if s["id"] not in done:
                        rec = {"id": s["id"], "en": s["en"], "mt": r["got"][s["id"]],
                               "decoding": "sampling_retry" if sampled else "greedy"}
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n"); done[s["id"]] = rec
        out.parent.mkdir(parents=True, exist_ok=True)
        left = _generate(mt, system, packs, "translate", ok, W / "out/1_raw_fail.jsonl")
        if left:
            say(f"  형식이 끝내 깨진 문단 {len(left)}개 — 같은 명령으로 다시 실행하면 그 문단만 다시 합니다")
    miss = [i for i in want if i not in done]
    return {i: done[i]["mt"] for i in want if i in done}, miss


# ───────────────────────── 2 검증 ─────────────────────────
def sentence_table(allb, idx, mt: dict) -> list[dict]:
    """엔진 문항을 만드는 표(verify.build_items 입력). 번역이 있는 문장만 넣는다."""
    rows, n = [], 1
    for k in idx:
        for s in allb[k]["sents"]:
            if s["translate"] and s["id"] in mt:
                n += 1
                rows.append({"row": n, "id": s["id"], "chapter": allb[k]["chapter"], "para": f"B{k}",
                             "src": s["en"], "tgt": mt[s["id"]], "skip": False})
    return rows


def run_engine(W: Path, name: str, items: list[dict], client, workers: int, live: bool = True):
    from bridgecore.runner import latest_records, run
    with V._quiet():
        out = run(items, model=MODEL, version="v1_1", run_name=name, live=live, out_root=W / "out", max_tokens=16000,
                  client=client, extra_meta={"pipeline": "en2ko"}, effort="medium", thinking=True, workers=workers, retries=2)
    return out, latest_records(out)


def flags_from(items: list[dict], recs: dict) -> tuple[list[dict], list[str]]:
    """엔진 결과 → 짚인 문장 목록(tools/gatsby_make_retrans_input.py와 같은 내용). 판정이 없는 문장 id도 돌려준다."""
    out, noj = [], []
    for it in items:
        g = recs.get(it["item_id"])
        if not g or not g.get("output") or g.get("errors"):
            noj.append(it["item_id"]); continue
        o = g["output"]
        bad = [x for x in AXES if o["axes"].get(x, {}).get("judgment") == VIOLATED]
        if not bad:
            continue
        sev = [o["axes"][x].get("severity") for x in bad]
        used = {e for x in bad for e in o["axes"][x].get("error_ids") or []}
        out.append({"id": it["item_id"], "item_id": it["item_id"], "en": it["src"], "mt": it["tgt"],
                    "top_severity": "critical" if "critical" in sev else "major" if "major" in sev else "minor",
                    "flags": [{"axis": x, "severity": o["axes"][x].get("severity"), "reason": o["axes"][x].get("reason")} for x in bad],
                    "errors": [{k: e.get(k) for k in ("src_span", "tgt_span", "description")} for e in o.get("errors") or [] if e.get("id") in used]})
    return out, noj


def confirm_cost(n: int, per: float, what: str, yes: bool, client=None):
    if not n or getattr(client, "free", False):
        return
    say(f"  {what}: {n}문장 × 문장당 약 {per * 100:.1f}센트 = 약 {n * per:.2f}달러")
    if not yes and input("  진행할까요? (y 입력 후 Enter) ").strip().lower() not in ("y", "yes", "ㅛ", "네", "예"):
        sys.exit("실행하지 않았습니다.")


def stage_verify(W: Path, table, conf, policy_engine, client, workers, yes):
    from bridgecore.runner import _ok, latest_records
    items = V.build_items(table, conf, policy_engine, N_SENT_CTX)
    wl(W / "out/2_items.jsonl", items)
    have = latest_records(W / "out/2_verify")
    todo = sum(1 for it in items if not _ok(have.get(it["item_id"])))
    say(f"2 검증: 문장 {len(items)} · 새로 판정할 문장 {todo} · 방침 {'줌' if policy_engine else '없음'}")
    confirm_cost(todo, V.USD_PER_SENTENCE, "검증 비용", yes, client)
    out, recs = run_engine(W, "2_verify", items, client, workers)
    flags, noj = flags_from(items, recs)
    wl(W / "out/2_flags.jsonl", flags)
    sev = {s: sum(f["top_severity"] == s for f in flags) for s in ("minor", "major", "critical")}
    say(f"  짚인 문장 {len(flags)} {sev} · 판정 못 한 문장 {len(noj)}")
    return items, flags, noj


# ───────────────────────── 3 선별 ─────────────────────────
def stage_triage(W: Path, table, flags, client, workers, spec_name, yes, enabled=True):
    if not enabled:
        say(f"3 선별: 끔 — 짚인 {len(flags)}문장을 모두 다시 번역합니다")
        wl(W / "out/3_selected.jsonl", flags)
        return flags, {}
    spec = triage.load_spec(spec_name)
    intro, people = read_opt(W / "triage/book_intro.txt"), read_opt(W / "triage/people.txt") or "(없음)"
    pos = {r["id"]: n for n, r in enumerate(table)}

    def near(i, lo, hi):
        ch = table[pos[i]]["chapter"]
        return [{"en": table[k]["src"], "mt": table[k]["tgt"]} for k in range(pos[i] + lo, pos[i] + hi)
                if 0 <= k < len(table) and k != pos[i] and table[k]["chapter"] == ch]
    texts = {f["id"]: triage.render_item(f, near(f["id"], -N_SENT_CTX, 0), near(f["id"], 1, N_SENT_CTX + 1),
                                         bool(spec.get("with_translations"))) for f in flags}
    done0 = triage.run_items(None, spec, intro, people, texts, MODEL, W / "out/3_triage")
    say(f"3 선별: 짚인 문장 {len(flags)} · 새로 판정할 문장 {len(texts) - len(done0)} · 사양 {spec['name']}")
    confirm_cost(len(texts) - len(done0), 0.006, "선별 비용", yes, client)
    done = triage.run_items(client, spec, intro, people, texts, MODEL, W / "out/3_triage", workers, log=lambda *a: None)
    sel = [f for f in flags if done.get(f["id"], {}).get("fix")]
    nodec = [f["id"] for f in flags if f["id"] not in done]
    wl(W / "out/3_selected.jsonl", sel)
    say(f"  다시 번역할 문장 {len(sel)} · 그대로 둘 문장 {len(flags) - len(sel) - len(nodec)} · 판정 못 한 문장 {len(nodec)}")
    return sel, done


# ───────────────────────── 4 재번역 ─────────────────────────
def stage_retranslate(W: Path, make_mt, allb, idx, cur: dict, selected, policy: str):
    out = W / "out/4_retrans.jsonl"
    flags = {f["id"]: f for f in selected}
    done = {r["id"]: r for r in jl(out) if r["id"] in flags and r["mt_prev"] == cur.get(r["id"])}
    todo_f = {i: f for i, f in flags.items() if i not in done}
    ks = [k for k in idx if any(s["translate"] and s["id"] in todo_f for s in allb[k]["sents"])]
    system = retrans_system(policy)
    say(f"4 재번역: 고른 문장 {len(flags)} · 이미 한 문장 {len(done)} · 이번에 할 문단 {len(ks)}")
    if ks:
        mt = make_mt()
        packs = {k: R.user_text(gt, allb, k, cur, todo_f, "reason", N_CTX, N_NEXT) for k in ks}

        def ok(r, sampled):
            with open(out, "a", encoding="utf-8") as f:
                for s in r["sents"]:
                    new = r["got"][s["id"]]
                    rec = {"id": s["id"], "en": s["en"], "mt_prev": cur[s["id"]], "mt": new, "changed": new != cur[s["id"]],
                           "top_severity": flags[s["id"]].get("top_severity"), "decoding": "sampling_retry" if sampled else "greedy"}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n"); done[s["id"]] = rec
        out.parent.mkdir(parents=True, exist_ok=True)
        _generate(mt, system, packs, "retranslate", ok, W / "out/4_raw_fail.jsonl")
    say(f"  재번역 {len(done)}문장 · 실제로 바뀐 문장 {sum(r['changed'] for r in done.values())} · 결과 없는 문장 {len(flags) - len(done)}")
    return done


# ───────────────────────── 6 최종 확인 ─────────────────────────
def quote_count(t: str) -> int:
    return sum(t.count(c) for c in QUOTES)


def code_checks(en: str, prev: str, new: str, terms: list[tuple[str, str]]) -> list[str]:
    """재번역이 기존 번역에 있던 것을 잃었는지 본다. 문제 설명 목록(비면 통과)."""
    out = []
    if quote_count(en) and quote_count(new) < quote_count(prev):
        out.append(f"따옴표가 줄어듦({quote_count(prev)}→{quote_count(new)})")
    for src, ko in terms:
        if re.search(r"(?<!\w)" + re.escape(src) + r"(?!\w)", en, re.I) and ko in prev and ko not in new:
            out.append(f"정한 번역어 '{ko}'({src})가 빠짐")
    if not new.strip():
        out.append("번역이 비어 있음")
    return out


def load_terms(p: Path) -> list[tuple[str, str]]:
    return [tuple(x.strip() for x in ln.split("\t")[:2]) for ln in read_opt(p).splitlines() if "\t" in ln and not ln.startswith("#")]


def stage_final(W: Path, table, conf, policy_engine, flags, retrans: dict, client, workers, yes):
    terms = load_terms(W / "terms.tsv")
    before = {f["id"]: f["top_severity"] for f in flags}
    cand, decided = {}, {}
    for i, r in retrans.items():
        if not r["changed"]:
            decided[i] = ("그대로", "모델이 번역을 바꾸지 않음")
            continue
        bad = code_checks(r["en"], r["mt_prev"], r["mt"], terms)
        if bad:
            decided[i] = ("되돌림", "코드 점검: " + "; ".join(bad))
        else:
            cand[i] = r
    say(f"6 최종 확인: 바뀐 문장 {sum(r['changed'] for r in retrans.values())} · 코드 점검에서 되돌림 {sum(v[0] == '되돌림' for v in decided.values())}"
        f" · 엔진으로 다시 볼 문장 {len(cand)}")
    if cand:
        t2 = [dict(r, tgt=cand[r["id"]]["mt"]) if r["id"] in cand else r for r in table]
        items = [it for it in V.build_items(t2, conf, policy_engine, N_SENT_CTX) if it["item_id"] in cand]
        wl(W / "out/6_items.jsonl", items)
        from bridgecore.runner import _ok, latest_records
        have = latest_records(W / "out/6_recheck")
        todo = sum(1 for it in items if not _ok(have.get(it["item_id"])))
        confirm_cost(todo, V.USD_PER_SENTENCE, "재검증 비용", yes, client)
        _, recs = run_engine(W, "6_recheck", items, client, workers)
        fl2, noj = flags_from(items, recs)
        after = {f["id"]: f for f in fl2}
        for i in cand:
            if i in noj:
                decided[i] = ("되돌림", "재검증에서 판정을 받지 못함")
            elif i not in after:
                decided[i] = ("채택", "재검증에서 짚인 것이 없음")
            elif RANK[after[i]["top_severity"]] < RANK[before.get(i)]:
                decided[i] = ("채택", f"재검증 심각도가 낮아짐({before.get(i)}→{after[i]['top_severity']})")
            else:
                decided[i] = ("되돌림", f"재검증에서도 짚임({before.get(i)}→{after[i]['top_severity']})")
    final = []
    for r in table:
        i = r["id"]
        st, why = decided.get(i, ("처음 번역", ""))
        use_new = st == "채택"
        final.append({"id": i, "chapter": r["chapter"], "en": r["src"], "mt": retrans[i]["mt"] if use_new else r["tgt"],
                      "status": st, "why": why, "flagged": i in before, "top_severity": before.get(i)})
    wl(W / "out/6_final.jsonl", final)
    from collections import Counter
    say("  결과:", dict(Counter(f["status"] for f in final)))
    return final


# ───────────────────────── 7 산출 ─────────────────────────
def stage_output(W: Path, conf, items, final, flags, tri: dict, noj, miss):
    from collections import Counter

    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    title = conf.get("자료명") or "번역"
    wb = Workbook(); ws = wb.active; ws.title = "번역본"
    ws.append(["번호", "장", "원문", "번역", "상태", "엔진 지적(처음 번역)", "선별", "비고"])
    fl = {f["id"]: f for f in flags}
    for r in final:
        f = fl.get(r["id"])
        note = "\n".join(triage.flag_lines(f)) if f else ""
        dec = (tri.get(r["id"], {}).get("output") or {}).get("decision", "") if f else ""
        ws.append([r["id"], r["chapter"], r["en"], r["mt"], r["status"], note, dec, r["why"]])
    for row in ws.iter_rows():
        for c in row:
            c.font, c.alignment = Font(name="Arial", size=10, bold=c.row == 1), Alignment(wrap_text=True, vertical="top")
    for c in ws[1]:
        c.fill = PatternFill("solid", start_color="D9E1F2")
    for col, w in zip("ABCDEFGH", (10, 6, 50, 50, 10, 46, 8, 30)):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "A2"
    wb.save(W / "out/7_번역본.xlsx")
    wl(W / "out/7_translation.jsonl", [{"id": r["id"], "en": r["en"], "mt": r["mt"], "status": r["status"]} for r in final])

    try:
        from bridgecore.poc_report import make_poc_report
        make_poc_report(W / "out/2_verify", items, W / "out", title=f"번역 검증 결과 — {title} (처음 번역)",
                        note="엔진 판정은 틀릴 수 있습니다. 같은 문장을 다시 돌리면 가벼운 지적은 바뀔 수 있습니다.", name="7_검증보고서")
    except Exception as e:                                  # 보고서는 부가 산출물이라 실패해도 나머지는 남긴다
        say("  검증 보고서를 만들지 못했습니다:", e)

    st = Counter(r["status"] for r in final)
    lines = [f"# {title}: 편집자나 출판사가 정해야 할 것", ""]
    dec = read_opt(W / "decide.md")
    lines += ["## 번역 방침에서 사람이 정할 항목", "", dec or "(작업 폴더에 decide.md가 없습니다)", ""]
    rev = [r for r in final if r["status"] == "되돌림"]
    lines += ["## 다시 번역했지만 되돌린 문장 (직접 확인 필요)", ""] + ([f"- {r['id']}: {r['why']}" for r in rev] or ["(없음)"]) + [""]
    lines += ["## 판정을 받지 못한 문장", ""] + ([f"- {i}" for i in noj] or ["(없음)"]) + [""]
    if miss:
        lines += ["## 번역되지 않은 문장", ""] + [f"- {i}" for i in miss] + [""]
    (W / "out/7_정해야_할_것.md").write_text("\n".join(lines), encoding="utf-8")
    summary = {"sentences": len(final), "flagged": len(flags), "selected": sum(1 for t in tri.values() if t.get("fix")) if tri else len(flags),
               "status": dict(st), "unjudged": len(noj), "untranslated": len(miss)}
    (W / "out/7_요약.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    say(f"7 산출: {W / 'out'} 의 7_번역본.xlsx · 7_검증보고서_poc.html · 7_정해야_할_것.md · 7_요약.json")
    return summary


# ───────────────────────── 모델·API 없이 연결 확인용 ─────────────────────────
class FakeAPI:
    """가짜 Claude. 검증: 원문에 숫자가 있으면 major, 'not'·'never'가 있으면 minor로 짚는다. 재번역('재번역:'으로 시작)은
    원문에 'never'가 없으면 통과시킨다. 선별: 지적 글에 'major'가 있으면 고침."""
    free = True

    def __init__(self):
        self.messages, self.calls = self, []

    @staticmethod
    def _field(text, name):
        m = re.search(r"\[" + re.escape(name) + r"\]\s*(.*?)(?=\n\[|\Z)", text, re.S)
        return m.group(1).strip() if m else ""

    def create(self, **req):
        schema = req["output_config"]["format"]["schema"]
        content = req["messages"][0]["content"]
        text = content if isinstance(content, str) else content[-1]["text"]
        if "axes" in schema.get("properties", {}):
            iid = text.split("[문항 ID] ")[1].split("\n")[0].strip()
            src, tgt = self._field(text, "평가대상 원문"), self._field(text, "평가대상 번역문")
            sev = "major" if re.search(r"\d", src) else "minor" if re.search(r"\b(not|never)\b", src) else None
            if tgt.startswith("재번역:") and "never" not in src:
                sev = None
            self.calls.append(("engine", iid))
            axes = {ax: {"judgment": "보존", "severity": None, "error_ids": [], "reason": "가짜 근거 문장입니다"} for ax in AXES}
            errors = []
            if sev:
                axes["Semantic"] = {"judgment": VIOLATED, "severity": sev, "error_ids": ["E001"], "reason": f"가짜 지적입니다 ({sev})"}
                errors = [{"id": "E001", "src_span": src[:12], "tgt_span": tgt[:12], "description": f"가짜 오류 설명입니다 ({sev})"}]
            out = {"item_id": iid, "evaluable": True, "evaluable_note": None, "errors": errors, "axes": axes}
        else:
            self.calls.append(("triage", text.split("\n")[0]))
            out = {"decision": "고침" if "major" in text.split("[검증엔진의 지적]")[-1] else "유지", "reason": "가짜 판정입니다"}
        return {"model": req["model"], "stop_reason": "end_turn",
                "content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}],
                "usage": {"input_tokens": 100, "output_tokens": 50, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}}


# ───────────────────────── 실행 ─────────────────────────
def init_gatsby(W: Path):
    """작업 폴더를 개츠비 자료로 채운다(11/28 시험과 같은 방침)."""
    import shutil
    D = ROOT / "data/book/gatsby"
    (W / "triage").mkdir(parents=True, exist_ok=True)
    shutil.copy(D / "sentences.jsonl", W / "sentences.jsonl")
    conf = {"자료명": "The Great Gatsby", "저자·기관": "F. Scott Fitzgerald", "장르": "출판 콘텐츠",
            "출처": "Project Gutenberg #64317 (1925, 퍼블릭 도메인)", "목적": "책의 내용과 서술의 기능을 이해", "매체": "출판물 본문"}
    (W / "book.json").write_text(json.dumps({"conf": conf}, ensure_ascii=False, indent=1), encoding="utf-8")
    (W / "policy_translate.txt").write_text(P.POLICY.strip() + "\n", encoding="utf-8")
    assert translate_system(read_opt(W / "policy_translate.txt")) == P.system_text(gt, "policy_next5")
    shutil.copy(D / "profile/gatsby_policy_for_engine_v0.md", W / "policy_engine.md")
    for f in ("book_intro.txt", "people.txt"):
        shutil.copy(D / "triage" / f, W / "triage" / f)
    say(f"작업 폴더를 채웠습니다: {W}")


def run(W: Path, chapters=None, limit=0, mt_kind="gemma", api_kind="live", bs=4, workers=4, yes=False,
        use_triage=True, spec="v0", stop_after=None, replay=None, client=None) -> dict:
    W = Path(W)
    rows = G.read_jsonl(W / "sentences.jsonl")
    allb, idx = gt.blocks(rows, set(chapters) if chapters else None)
    conf = json.loads(read_opt(W / "book.json") or "{}").get("conf", {})
    pol_t, pol_e = read_opt(W / "policy_translate.txt"), read_opt(W / "policy_engine.md")
    box = {}

    def make_mt():
        if "mt" not in box:
            box["mt"] = (FakeMT(allb, bs) if mt_kind == "fake" else ReplayMT(*replay, bs=bs) if mt_kind == "replay"
                         else GemmaMT(allb, bs))
        return box["mt"]
    if client is None:
        if api_kind == "fake":
            client = FakeAPI()
        else:
            from bridgecore.runner import get_client, load_env
            load_env(W / ".env"); load_env()
            client = get_client()

    def stop(name):
        if stop_after == name:
            say(f"--stop-after {name}: 여기서 멈춥니다")
            return True
        return False

    mt, miss = stage_translate(W, make_mt, allb, idx, pol_t, limit)
    if miss:
        say(f"  번역되지 않은 문장 {len(miss)}개 — 같은 명령으로 다시 실행하면 이어서 합니다")
    if stop("translate"):
        return {}
    ks = idx[:limit] if limit else idx
    table = sentence_table(allb, ks, mt)
    items, flags, noj = stage_verify(W, table, conf, pol_e, client, workers, yes)
    if stop("verify"):
        return {}
    selected, tri = stage_triage(W, table, flags, client, workers, spec, yes, use_triage)
    if stop("triage"):
        return {}
    retrans = stage_retranslate(W, make_mt, allb, ks, mt, selected, pol_t)
    if stop("retranslate"):
        return {}
    final = stage_final(W, table, conf, pol_e, flags, retrans, client, workers, yes)
    if stop("final"):
        return {}
    return stage_output(W, conf, items, final, flags, tri, noj, miss)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, help="작업 폴더")
    ap.add_argument("--init-gatsby", action="store_true", help="작업 폴더를 개츠비 자료로 채우고 끝냄")
    ap.add_argument("--chapters", help="번역할 장(쉼표로 구분, 예: I,III). 비우면 책 전체")
    ap.add_argument("--limit", type=int, default=0, help="앞에서부터 이 수만큼의 문단만(시험)")
    ap.add_argument("--mt", default="gemma", choices=["gemma", "fake"], help="번역 모델. fake는 모델 없이 연결만 확인")
    ap.add_argument("--api", default="live", choices=["live", "fake"], help="검증·선별 호출. fake는 API 없이 연결만 확인")
    ap.add_argument("--no-triage", action="store_true", help="선별을 건너뛰고 짚인 문장을 모두 다시 번역")
    ap.add_argument("--spec", default="v0", help="선별 사양(이름 또는 폴더)")
    ap.add_argument("--stop-after", choices=STAGES[:-1], help="이 단계까지만 실행")
    ap.add_argument("--bs", type=int, default=4); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--yes", action="store_true", help="비용 확인 질문 없이 진행")
    a = ap.parse_args(argv)
    W = Path(a.work)
    if a.init_gatsby:
        return init_gatsby(W)
    if not (W / "sentences.jsonl").exists():
        sys.exit(f"{W}/sentences.jsonl 이 없습니다. 개츠비라면 --init-gatsby 로 먼저 채우세요.")
    run(W, a.chapters.split(",") if a.chapters else None, a.limit, a.mt, a.api, a.bs, a.workers, a.yes,
        not a.no_triage, a.spec, a.stop_after)


if __name__ == "__main__":
    main()
