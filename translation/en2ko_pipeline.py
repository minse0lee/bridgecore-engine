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
    0 준비        Claude가 원문을 읽고 방침 초안과 사람이 정할 항목을 만듦  out/0_prepare.json (+ 작업 폴더에 없는 파일만 채움)
    1 번역        Gemma, 문단 단위, 앞 5문단·뒤 5문단 문맥, 방침        out/1_translation.jsonl
    2 검증        6축 엔진(v1.1), 앞뒤 5문장, 방침                     out/2_verify/  out/2_flags.jsonl
    3 선별        짚인 문장을 다시 번역시킬지 정함(재번역은 보지 않음)   out/3_triage/  out/3_selected.jsonl
    4 재번역      고른 문장만. 지적한 부분만 고치고 따옴표를 지키게 함   out/4_retrans.jsonl
    5 한국어 편집 원문 없이 한국어만 다듬음(--edit 를 줄 때만)          out/5_edit.jsonl
    6 최종 확인   코드 점검(따옴표·용어) + 엔진 재검증 → 채택/되돌림     out/6_recheck/ out/6b_recheck_edit/ out/6_final.jsonl
    7 산출        번역본, 검증 보고서, 정해야 할 것, 요약              out/7_*
  0 준비는 작업 폴더에 policy_translate.txt 가 없을 때만 실행한다. 사람이 고친 파일은 덮어쓰지 않는다.
  5 한국어 편집은 효과를 사람 확인으로 보기 전이라 기본으로는 꺼 둔다.

지금 한계
- 개츠비는 11/28에 시험한 번역 지침(gemma_translate.SYSTEM + 방침)을 그대로 쓴다. 다른 책은 일반 지침(GENERIC_SYSTEM)에
  준비 단계가 만든 방침을 붙여 쓰는데, 이 조합으로 번역해 본 적은 없다.
- 재번역 지침에 더한 따옴표 문장, 한국어 편집 지침, 최종 확인의 채택 규칙은 GPU에서 돌려 본 적이 없다(연결만 확인).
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
STAGES = ["prepare", "translate", "verify", "triage", "retranslate", "final", "output"]

GENERIC_SYSTEM = """당신은 문학·출판 전문 번역가입니다. {author}{title}을(를) 한국어 독자를 위한 출판용 번역으로 옮깁니다.

원칙
1. 의미 보존: 원문의 내용·뉘앙스·인물의 의도를 빠짐없이 옮기고, 원문에 없는 내용을 덧붙이지 않습니다.
2. 문체: 자연스러운 한국어 문장으로 씁니다. 영어 어순·구문을 그대로 따르는 직역투(예: "~하는 것은 ~이다", 과도한 대명사 "그것", 무생물 주어)를 피합니다.
3. 서술: 서술 문장의 문체는 아래 방침을 따르고, 방침에 없으면 '-다'체로 씁니다.
4. 대사: 인물의 관계·성격·상황에 맞는 구어체로 씁니다(친한 사이는 반말, 처음 만난 사이·격식 있는 자리는 존댓말 등). 대사에서 "~는가?", "~하라" 같은 문어체를 쓰지 않습니다.
5. 시대 어휘: 작품이 쓰인 시대와 장소의 뜻으로 옮깁니다.
6. 호칭: Miss ○○은 "○○ 양"으로, Mr. ○○은 "○○ 씨"로 옮깁니다. 직업 호칭(선생님 등)으로 바꾸지 않습니다. 아래 방침에 다른 규칙이 있으면 그것을 따릅니다.
7. 고유명사 표기: 아래 방침에 정한 표기를 따릅니다. 방침에 없는 이름은 외래어 표기법에 맞게 적고 작품 안에서 한 가지로 통일합니다.
8. 정렬: 입력의 각 문장(id)마다 번역을 정확히 하나씩 돌려줍니다. 문장을 합치거나 나누거나 순서를 바꾸지 않습니다. 한국어 어순에 맞게 한 문장 안에서 재배열하는 것은 괜찮습니다. 따옴표("…")와 대사 구분은 원문을 따릅니다.
"""

EDIT_SYSTEM = """당신은 한국어 문학 편집자입니다. 영어로 쓰인 글을 한국어로 옮긴 번역문을, 원문 없이 한국어만 보고 다듬습니다.

원칙
1. 뜻을 바꾸지 않습니다. 내용을 더하거나 빼지 않고, 사실·수량·인물·일의 순서를 그대로 둡니다. 뜻이 분명하지 않은 곳은 고치지 않습니다.
2. 고칠 것: 영어 어순을 그대로 따른 어색한 문장, 불필요한 대명사("그것", "그녀의" 등), 어색한 조사와 어미, 겹치는 표현, 앞뒤 문장과 맞지 않는 말투.
3. 고치지 않을 것: 고유명사 표기, 정해진 호칭과 말투(존댓말·반말), 따옴표와 대사 구분, 문장의 개수와 순서.
4. 이미 자연스러운 문장은 글자 하나 바꾸지 않고 그대로 냅니다.
5. 정렬: 입력의 각 문장(id)마다 문장을 정확히 하나씩 돌려줍니다. 문장을 합치거나 나누지 않습니다.
"""

PREPARE_SYSTEM = """영어로 쓰인 책을 한국어로 번역하기 전에, 번역 전체에 일관되게 적용할 방침의 초안을 만듭니다.
입력은 책의 원문입니다(문장마다 id가 붙어 있습니다). 번역자와 검증자가 이 방침을 그대로 받아 씁니다.

만들 것
- book_intro: 이 책이 어떤 글인지 한두 문장(저자, 장르, 시대, 서술 방식).
- narration: 서술 문장의 문체 방침 한 줄(예: 1인칭 회고 서술, '-다'체).
- names: 본문에 두 번 이상 나오는 인물·장소·기관 이름과 한국어 표기. 통용 표기가 있으면 그것을 씁니다.
- address: 호칭 규칙(Mr.·Miss·Mrs., 직함, 이름만 부를 때).
- relations: 번역어를 통일해야 하는 가족·친족·관계 표현(예: cousin, sister의 손위·손아래).
- catchphrases: 한 인물이 작품 전체에서 세 번 이상 되풀이하는 말버릇과 그 번역. 한두 번 나오는 대사는 넣지 않습니다.
- era_words: 오늘날과 뜻이 다른 시대 어휘와 그 번역.
- speech: 대화하는 주요 인물 쌍마다 누가 누구에게 어떤 말투를 쓰는지. 한 방향씩 적습니다.
  level은 반말 / -요 / -습니다 / 바뀜 중 하나입니다. 작품 대부분에서 쓰는 말투 하나를 고르고, 관계가 변해 도중에 말투가 달라지는 쌍만 '바뀜'으로 적습니다.
  note에는 덧붙일 말만 짧게 적습니다('바뀜'이면 언제 무엇에서 무엇으로 바뀌는지). 없으면 빈칸으로 둡니다.
  speaker·to에는 한국어 표기를, speaker_src·to_src에는 원문에서 그 인물을 가장 자주 부르는 영어 이름 하나를 적습니다(성과 이름 중 본문에 더 자주 나오는 쪽).
- people: 주요 인물과 관계를 한 줄씩(번역을 검토하는 사람이 읽을 인물 관계표).
- decide: 본문만으로 정할 수 없거나 여러 선택이 가능해서 편집자나 출판사가 정해야 하는 항목. 항목마다 선택지, 초안에서 고른 쪽, 그렇게 고른 이유, 근거가 되는 문장 id를 적습니다.

지킬 것
- 본문에 근거가 있는 것만 적습니다. 본문에 없는 인물이나 관계를 만들지 않습니다.
- 정할 수 없는 것을 억지로 정하지 않습니다. 초안에서는 한쪽을 고르되 decide에 올립니다.
- 말투는 인물의 관계와 원문의 어조에서 추정한 초안입니다. 확실하지 않은 쌍은 decide에도 올립니다.
- names·catchphrases·era_words의 ko 칸에는 번역어만 적습니다. 설명이나 괄호 풀이를 넣지 않습니다.
- 같은 내용을 두 항목에 겹쳐 적지 않습니다(예: 말버릇은 catchphrases에만).
- 모든 설명은 한국어로 씁니다.
"""

SPEECH_LEVELS = ["반말", "-요", "-습니다", "바뀜"]
PREPARE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["book_intro", "narration", "names", "address", "relations", "catchphrases", "era_words", "speech", "people", "decide"],
    "properties": {
        "book_intro": {"type": "string"}, "narration": {"type": "string"},
        "names": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["src", "ko"],
                                              "properties": {"src": {"type": "string"}, "ko": {"type": "string"}}}},
        "address": {"type": "array", "items": {"type": "string"}},
        "relations": {"type": "array", "items": {"type": "string"}},
        "catchphrases": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["who", "src", "ko"],
                                                     "properties": {"who": {"type": "string"}, "src": {"type": "string"}, "ko": {"type": "string"}}}},
        "era_words": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["src", "ko"],
                                                  "properties": {"src": {"type": "string"}, "ko": {"type": "string"}}}},
        "speech": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                               "required": ["speaker", "to", "speaker_src", "to_src", "level", "note"],
                                               "properties": {"speaker": {"type": "string"}, "to": {"type": "string"},
                                                              "speaker_src": {"type": "string"}, "to_src": {"type": "string"},
                                                              "level": {"type": "string", "enum": SPEECH_LEVELS}, "note": {"type": "string"}}}},
        "people": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["name", "desc"],
                                               "properties": {"name": {"type": "string"}, "desc": {"type": "string"}}}},
        "decide": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                               "required": ["item", "options", "draft_choice", "why", "evidence_ids"],
                                               "properties": {"item": {"type": "string"}, "options": {"type": "string"},
                                                              "draft_choice": {"type": "string"}, "why": {"type": "string"},
                                                              "evidence_ids": {"type": "array", "items": {"type": "string"}}}}},
    },
}
TRIAGE_TASK = ("문장마다 번역과, 검증엔진이 그 번역에 대해 지적한 내용이 있습니다. 지적받은 문장을 다시 번역시킬지 정하는 일입니다.\n"
               "다시 번역하면 지적한 부분은 고쳐지지만 문장의 다른 부분이 어색해질 수 있으므로, 고칠 가치가 있는 지적만 고릅니다.")
MAX_PREPARE_CHARS = 700_000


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
            if kind == "edit":                       # 번호 끝자리가 짝수인 문장은 그대로 두고, 나머지는 '편집:'을 붙인다
                tr = [{"id": s["id"], "ko": s["cur"] if int(s["id"][-1]) % 2 == 0 else "편집:" + s["cur"]} for s in sents]
            else:
                tr = [{"id": s["id"], "ko": tag + s["en"]} for s in sents]
            content = json.dumps({"translations": tr}, ensure_ascii=False)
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
        if kind == "edit":
            return super().gen(system, packs, sample, kind)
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


def base_system(book: dict | None = None) -> str:
    """번역 기본 지침. book.json에 base_prompt가 "gatsby"면 11/28에 시험한 글 그대로, 아니면 일반 지침."""
    book = book or {"base_prompt": "gatsby"}
    if book.get("base_prompt") == "gatsby":
        return gt.SYSTEM
    conf = book.get("conf", {})
    author = (conf.get("저자·기관") + "의 ") if conf.get("저자·기관") else ""
    return GENERIC_SYSTEM.format(author=author, title=f"『{conf.get('자료명') or '이 책'}』")


def _pol(policy: str) -> str:
    return ("\n" + policy + "\n") if policy else ""


def translate_system(policy: str, book: dict | None = None) -> str:
    return base_system(book) + _pol(policy) + gt.FORMAT


def retrans_system(policy: str, book: dict | None = None) -> str:
    return base_system(book) + _pol(policy) + R.REVISE["reason"] + KEEP_QUOTES + gt.FORMAT


def edit_system(policy: str) -> str:
    return EDIT_SYSTEM + _pol(policy) + gt.FORMAT


# ───────────────────────── 0 준비 ─────────────────────────
def render_policy(d: dict) -> str:
    """준비 단계의 초안(JSON) → 번역 지침에 붙일 방침 글. 번호는 기본 지침(1~8) 뒤를 잇는다."""
    out = ["이 작품에 한한 추가 방침 (기본 지침의 원칙 3·4·5·6·7을 보충합니다)"]
    n = 9

    def add(title, body):
        nonlocal n
        if body:
            out.append(f"{n}. {title}: {body}"); n += 1
    add("서술", d.get("narration", "").strip())
    add("고유명사 표기", ", ".join(f"{x['src']} {x['ko']}" for x in d.get("names", [])) + ("." if d.get("names") else ""))
    add("호칭", " ".join(d.get("address", [])))
    add("관계어", " ".join(d.get("relations", [])))
    add("말버릇", " ".join(f"{x['who']}의 {x['src']}는 언제나 \"{x['ko']}\"로 옮깁니다." for x in d.get("catchphrases", [])))
    add("시대 어휘", ", ".join(f"{x['src']} = {x['ko']}" for x in d.get("era_words", [])) + ("." if d.get("era_words") else ""))
    if d.get("speech"):
        out.append(f"{n}. 말투: 인물 사이의 말투를 아래대로 지키고 한 장면 안에서 바꾸지 않습니다.")
        out += [f" - {x['speaker']} → {x['to']}: {'도중에 바뀜' if x['level'] == '바뀜' else x['level']}"
                + (f" ({x['note'].strip()})" if (x.get("note") or "").strip() else "") for x in d["speech"]]
        out.append(" - 여기에 없는 관계는 원칙 4를 따릅니다.")
    return "\n".join(out)


def render_decide(d: dict) -> str:
    def block(xs):
        rows = []
        for x in xs:
            ev = ", ".join(x.get("evidence_ids") or [])
            rows.append(f"- **{x['item']}**" + (f"\n  - 선택지: {x['options']}" if x.get("options") else "")
                        + f"\n  - 초안에서 고른 쪽: {x['draft_choice']}\n  - 이유: {x['why']}" + (f"\n  - 근거 문장: {ev}" if ev else ""))
        return "\n".join(rows)
    review = d.get("review")
    if review is None:
        review = catch_review(d.get("catchphrases", []))
    out = ["## 1. 사람이 볼 항목 (초안끼리 갈린 말투, 말버릇)",
           block(review) or "(없습니다)",
           "\n## 2. 초안이 스스로 올린 항목 (참고)",
           block(d.get("decide", [])) or "(없습니다)"]
    if d.get("auto_voted"):
        out += ["\n## 3. 표기가 갈려 다수결로 정한 것 (참고, 보지 않아도 됩니다)", block(d["auto_voted"])]
    out.append("\n고칠 것이 있으면 policy_translate.txt와 policy_engine.md를 직접 고친 뒤 같은 명령으로 다시 실행합니다.")
    return "\n".join(out)


def _norm(t: str) -> str:
    t = re.sub(r"\s+", " ", (t or "").strip().lower())
    return re.sub(r"^(the|mr\.?|mrs\.?|miss|ms\.?|dr\.?) ", "", t)      # 관사·경칭만 다른 것은 같은 항목으로 센다


VOTED = {"names": (lambda x: _norm(x["src"]), "ko"), "era_words": (lambda x: _norm(x["src"]), "ko"),
         "catchphrases": (lambda x: _norm(x["src"]), "ko"),
         "speech": (lambda x: _norm(x.get("speaker_src") or x["speaker"]) + " → " + _norm(x.get("to_src") or x["to"]), "level")}
STATUS_KO = {"unanimous": "모두 일치", "majority": "다수결", "split": "갈림(과반 없음)", "single": "한 번만 나옴"}


def catch_review(catch: list, votes: dict | None = None) -> list:
    out = []
    for x in catch:
        v = (votes or {}).get(x["src"])
        out.append({"item": f"말버릇: {x['who']}의 {x['src']}", "options": " / ".join(v) if v and len(v) > 1 else "",
                    "draft_choice": x["ko"], "evidence_ids": [],
                    "why": "작품 전체에 되풀이되는 말이라 초안이 일치해도 사람이 확인합니다."
                           + (" 초안별: " + ", ".join(f"{a} {b}표" for a, b in v.items()) + "." if v else "")})
    return out


def merge_drafts(drafts: list) -> tuple:
    """초안 여러 개 → 다수결로 합친 초안 하나와 개표 기록.
    표를 셀 수 있는 것(이름·시대 어휘·말버릇의 번역어, 인물 쌍의 말투)만 센다. 글로 된 항목(책 소개, 서술, 호칭, 관계어,
    인물 관계, 사람이 정할 항목)은 셀 수 없어서 다수결 결과와 가장 많이 일치한 초안(기준 초안)의 것을 쓴다.
    한 초안에만 나온 항목: 이름·시대 어휘·말투는 넣고, 말버릇은 뺀다(잘못 잡은 말버릇은 번역을 고정시켜 해롭다).
    사람이 볼 것(review): 초안끼리 갈린 말투, 그리고 말버릇 전부(일치해도 — 작품 전체에 되풀이되는 말이라서).
    이름·시대 어휘는 갈려도 다수결로 정하고 참고로만 남긴다(auto_voted). 어느 쪽이든 책 전체에서 하나로 통일되면 된다."""
    from collections import Counter
    N = len(drafts)
    # 말하는 사람과 듣는 사람의 영어 이름이 같게 적힌 항목(모델의 실수)은 다른 항목에서 본 한국어→영어 이름 짝으로 바로잡는다
    ko2src = {}
    for d in drafts:
        for x in d.get("speech", []):
            if _norm(x.get("speaker_src")) != _norm(x.get("to_src")):
                for ko, src in ((x["speaker"], x.get("speaker_src")), (x["to"], x.get("to_src"))):
                    if src:
                        ko2src.setdefault(ko.strip(), Counter())[_norm(src)] += 1
    fixed = []
    for d in drafts:
        d = dict(d); sp = []
        for x in d.get("speech", []):
            if x.get("speaker_src") and _norm(x.get("speaker_src")) == _norm(x.get("to_src")) and x["speaker"].strip() != x["to"].strip():
                x = dict(x, **{k + "_src": ko2src[x[k].strip()].most_common(1)[0][0] if x[k].strip() in ko2src else x[k] for k in ("speaker", "to")})
            sp.append(x)
        d["speech"] = sp; fixed.append(d)
    drafts = fixed
    tally = {}
    for kind, (keyf, vf) in VOTED.items():
        seen = {}
        for i, d in enumerate(drafts):
            got = set()
            for x in d.get(kind, []):
                k = keyf(x)
                if not k or k in got:
                    continue
                got.add(k); seen.setdefault(k, []).append((i, x))
        rows = []
        for k, lst in seen.items():
            c = Counter((x[vf] or "").strip() for _, x in lst)
            top, n = c.most_common(1)[0]
            status = ("single" if len(lst) == 1 else "unanimous" if len(c) == 1 and len(lst) == N
                      else "majority" if n > N / 2 else "split")
            rows.append({"key": k, "listed": len(lst), "votes": dict(c), "top": top, "status": status, "items": lst})
        tally[kind] = rows
    agree = Counter()
    for kind, (_, vf) in VOTED.items():
        for r in tally[kind]:
            if r["status"] in ("unanimous", "majority"):
                for i, x in r["items"]:
                    agree[i] += (x[vf] or "").strip() == r["top"]
    base = max(range(N), key=lambda i: (agree[i], -i))
    out = {k: drafts[base].get(k) for k in ("book_intro", "narration", "address", "relations", "people")}
    out["decide"] = list(drafts[base].get("decide", []))
    out["review"], out["auto_voted"] = [], []          # 사람이 볼 것(갈린 말투) / 표기가 갈려 다수결로 정한 것(참고)
    report = {"n_runs": N, "base_run": base + 1, "agree_with_majority": {str(i + 1): agree[i] for i in range(N)}, "counts": {}, "items": {}}
    label = {"names": "이름 표기", "era_words": "시대 어휘", "catchphrases": "말버릇", "speech": "말투"}
    for kind, (keyf, vf) in VOTED.items():
        rows = sorted(tally[kind], key=lambda r: (min(i for i, _ in r["items"]) != base, min(i for i, _ in r["items"])))
        chosen, rep_rows = [], []
        for r in rows:
            by = {i: x for i, x in r["items"]}
            if r["status"] in ("unanimous", "majority"):
                val = r["top"]
            else:
                val = (by[base] if base in by else r["items"][0][1])[vf].strip()
            src = next((x for i, x in sorted(r["items"], key=lambda t: (t[0] != base, t[0])) if (x[vf] or "").strip() == val), r["items"][0][1])
            keep = not (kind == "catchphrases" and r["status"] == "single")
            if keep:
                chosen.append(dict(src, **{vf: val}))
            shown = f"{src['speaker']} → {src['to']}" if kind == "speech" else src["src"]
            rep_rows.append({"item": shown, "chosen": val if keep else None, "votes": r["votes"], "listed": r["listed"], "status": r["status"]})
            if r["status"] in ("majority", "split") and len(r["votes"]) > 1 and kind != "catchphrases":   # 말버릇은 아래에서 전부 올린다
                out["review" if kind == "speech" else "auto_voted"].append(
                                     {"item": f"{label[kind]}: {shown}", "options": " / ".join(r["votes"]),
                                      "draft_choice": val, "evidence_ids": [],
                                      "why": f"자동 초안 {N}개가 서로 달랐습니다(" + ", ".join(f"{v} {n}표" for v, n in r["votes"].items())
                                             + (f", {N - r['listed']}개는 이 항목을 적지 않음" if r["listed"] < N else "") + "). "
                                             + ("다수결로 정했습니다." if r["status"] == "majority" else "과반이 없어 기준 초안의 것을 썼습니다.")})
        out[kind] = chosen
        if kind == "catchphrases":
            out["review"] += catch_review(chosen, {r["item"]: r["votes"] for r in rep_rows})
        report["items"][kind] = rep_rows
        report["counts"][kind] = dict(Counter(r["status"] for r in rep_rows))
    return out, report


def stage_prepare(W: Path, rows, book: dict, client, yes: bool, force: bool = False, n_runs: int = 1):
    """Claude가 원문을 읽고 방침 초안을 만든다. 작업 폴더에 이미 있는 파일은 덮어쓰지 않는다."""
    if (W / "policy_translate.txt").exists() and not force:
        say("0 준비: 작업 폴더에 방침이 있어 건너뜁니다(policy_translate.txt)")
        return None
    outp = W / "out/0_prepare.json"
    if outp.exists() and not force:
        draft = json.loads(outp.read_text(encoding="utf-8"))
        say("0 준비: 이미 만든 초안을 씁니다(out/0_prepare.json)")
    else:
        sents = [r for r in rows if r["kind"] == "body" and r.get("translate")]
        lines, ch, n = [], None, 0
        for r in sents:
            if r["chapter"] != ch:
                ch = r["chapter"]; lines.append(f"\n[장 {ch}]")
            lines.append(f"{r['id']}\t{r['en']}"); n += len(r["en"])
            if n > MAX_PREPARE_CHARS:
                lines.append("(분량이 길어 여기까지만 넣었습니다)"); break
        conf = book.get("conf", {})
        head = "\n".join(f"{k}: {v}" for k, v in conf.items() if v)
        text = f"[책 정보]\n{head or '(없음)'}\n\n[원문]" + "\n".join(lines)
        say(f"0 준비: 원문 {len(sents)}문장({n:,}자)을 읽혀 방침 초안을 만듭니다")
        n_runs = max(1, n_runs)
        tok = n / 2.4                                  # 12/9 실측: 26만 자 → 약 10.9만 토큰
        est = tok * 2e-6 * (1 if n_runs == 1 else 1.25 + 0.1 * (n_runs - 1)) + 0.05 * n_runs
        confirm_cost(n_runs, est / n_runs, f"준비 비용(대략, 초안 {n_runs}개)", yes, client)
        from bridgecore.runner import _dump, _get
        # 초안을 여러 개 만들 때는 같은 원문을 되풀이해 보내므로 캐시를 써서 둘째부터 입력 비용을 줄인다(차례로 부름)
        block = {"type": "text", "text": text}
        if n_runs > 1:
            block["cache_control"] = {"type": "ephemeral"}
        req = {"model": MODEL, "max_tokens": 16000, "system": PREPARE_SYSTEM,
               "messages": [{"role": "user", "content": [block]}],
               "output_config": {"format": {"type": "json_schema", "schema": PREPARE_SCHEMA}, "effort": "medium"}}
        outp.parent.mkdir(parents=True, exist_ok=True)
        drafts = []
        for i in range(1, n_runs + 1):
            tag = "" if n_runs == 1 else f"_run{i}"
            one = W / f"out/0_prepare{tag}.json"
            if n_runs > 1 and one.exists() and not force:
                drafts.append(json.loads(one.read_text(encoding="utf-8"))); continue
            resp = client.messages.create(**req)
            (W / f"out/0_prepare{tag}_raw.json").write_text(_dump(resp) if not isinstance(resp, dict) else json.dumps(resp, ensure_ascii=False), encoding="utf-8")
            parts = [_get(b, "text") or "" for b in (_get(resp, "content") or []) if _get(b, "type") == "text"]
            if _get(resp, "stop_reason") == "max_tokens":
                sys.exit("0 준비: 답이 길어 잘렸습니다(max_tokens). 다시 실행해 보세요.")
            d = json.loads("".join(parts))
            one.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
            drafts.append(d)
            if n_runs > 1:
                say(f"  초안 {i}/{n_runs}: 이름 {len(d.get('names', []))} · 말투 {len(d.get('speech', []))}쌍")
        if n_runs == 1:
            draft = drafts[0]
        else:
            draft, votes = merge_drafts(drafts)
            (W / "out/0_prepare_votes.json").write_text(json.dumps(votes, ensure_ascii=False, indent=1), encoding="utf-8")
            outp.write_text(json.dumps(draft, ensure_ascii=False, indent=1), encoding="utf-8")
            say(f"  다수결: 기준 초안 {votes['base_run']}번 · " + " · ".join(
                f"{k} {dict((STATUS_KO[a], b) for a, b in c.items())}" for k, c in votes["counts"].items()))
    conf = book.get("conf", {})
    made = []

    def put(rel, text):
        p = W / rel
        if not p.exists() or force:
            p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text.rstrip() + "\n", encoding="utf-8"); made.append(rel)
    pol = render_policy(draft)
    put("policy_translate.txt", pol)
    put("policy_engine.md", pol)                      # 엔진에는 일반 머리말(verify.POLICY_HEAD)이 자동으로 붙는다
    put("terms.tsv", "# 원문 낱말<TAB>정한 번역어\n" + "\n".join(f"{x['src']}\t{x['ko']}" for x in draft.get("names", []) + draft.get("catchphrases", [])))
    put("decide.md", render_decide(draft))
    put("triage/book_intro.txt", f"{draft.get('book_intro', '').strip()} 이 글을 한국어 출판용으로 번역한 문장들입니다.\n{TRIAGE_TASK}")
    put("triage/people.txt", "\n".join(f"- {x['name']}: {x['desc']}" for x in draft.get("people", [])))
    if draft.get("review") is None:
        draft["review"] = catch_review(draft.get("catchphrases", []))
    say(f"  초안: 이름 {len(draft.get('names', []))} · 말투 {len(draft.get('speech', []))}쌍 · 사람이 볼 항목 {len(draft['review'])}"
        f" · 초안이 올린 항목 {len(draft.get('decide', []))} · 새로 쓴 파일 {made or '없음'}")
    return draft


# ───────────────────────── 1 번역 ─────────────────────────
def stage_translate(W: Path, make_mt, allb, idx, policy: str, limit: int = 0, book: dict | None = None):
    out = W / "out/1_translation.jsonl"
    done = {r["id"]: r for r in jl(out)}
    ks = idx[:limit] if limit else idx
    want = [s["id"] for k in ks for s in allb[k]["sents"] if s["translate"]]
    todo = [k for k in ks if any(s["translate"] and s["id"] not in done for s in allb[k]["sents"])]
    system = translate_system(policy, book)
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


# 형식 오류(근거 칸이 비거나 'x') 재시도. 12/11 1장 실행에서 같은 요청을 다시 보내면 두 번째 재시도는 10번 중 9번 또 실패했다
# (응답이 거의 그대로 반복됨). 그래서 재시도할 때는 무엇이 잘못됐는지 요청 끝에 알려 준다(runner의 retry_hint).
ENGINE_RETRIES = 3


def run_engine(W: Path, name: str, items: list[dict], client, workers: int, live: bool = True):
    from bridgecore.runner import latest_records, run
    with V._quiet():
        out = run(items, model=MODEL, version="v1_1", run_name=name, live=live, out_root=W / "out", max_tokens=16000,
                  client=client, extra_meta={"pipeline": "en2ko"}, effort="medium", thinking=True, workers=workers, retries=ENGINE_RETRIES, retry_hint=True)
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
def stage_retranslate(W: Path, make_mt, allb, idx, cur: dict, selected, policy: str, book: dict | None = None):
    out = W / "out/4_retrans.jsonl"
    flags = {f["id"]: f for f in selected}
    done = {r["id"]: r for r in jl(out) if r["id"] in flags and r["mt_prev"] == cur.get(r["id"])}
    todo_f = {i: f for i, f in flags.items() if i not in done}
    ks = [k for k in idx if any(s["translate"] and s["id"] in todo_f for s in allb[k]["sents"])]
    system = retrans_system(policy, book)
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


def recheck(W: Path, name: str, what: str, table, conf, policy_engine, cand: dict, before: dict, rule: str,
            client, workers, yes, terms) -> tuple[dict, dict]:
    """바뀐 문장(cand: id → {en, mt_prev, mt})을 코드 점검과 엔진 재검증으로 확인한다.
    rule "improve": 재검증에서 짚인 것이 없거나 심각도가 낮아져야 채택(재번역용).
    rule "not_worse": 재검증 심각도가 이전보다 높아지지 않으면 채택(편집용).
    돌려주는 값: id → (채택 여부, 이유), id → 재검증 심각도(채택된 문장만 뜻이 있다)."""
    decided, after_sev, todo = {}, {}, {}
    for i, r in cand.items():
        bad = code_checks(r["en"], r["mt_prev"], r["mt"], terms)
        if bad:
            decided[i] = (False, "코드 점검: " + "; ".join(bad))
        else:
            todo[i] = r
    say(f"  {what}: 바뀐 문장 {len(cand)} · 코드 점검에서 되돌림 {len(cand) - len(todo)} · 엔진으로 다시 볼 문장 {len(todo)}")
    if todo:
        t2 = [dict(r, tgt=todo[r["id"]]["mt"]) if r["id"] in todo else r for r in table]
        items = [it for it in V.build_items(t2, conf, policy_engine, N_SENT_CTX) if it["item_id"] in todo]
        wl(W / f"out/{name}_items.jsonl", items)
        from bridgecore.runner import _ok, latest_records
        have = latest_records(W / "out" / name)
        n_new = sum(1 for it in items if not _ok(have.get(it["item_id"])))
        confirm_cost(n_new, V.USD_PER_SENTENCE, "재검증 비용", yes, client)
        _, recs = run_engine(W, name, items, client, workers)
        fl2, noj = flags_from(items, recs)
        after = {f["id"]: f["top_severity"] for f in fl2}
        for i in todo:
            b4, af = before.get(i), after.get(i)
            if i in noj:
                decided[i] = (False, "재검증에서 판정을 받지 못함")
            elif af is None:
                decided[i] = (True, "재검증에서 짚인 것이 없음")
            elif RANK[af] < RANK[b4]:
                decided[i] = (True, f"재검증 심각도가 낮아짐({b4}→{af})")
            elif rule == "not_worse" and RANK[af] == RANK[b4]:
                decided[i] = (True, f"재검증 심각도가 그대로임({af})")
            else:
                decided[i] = (False, f"재검증에서{'도' if b4 else ''} 짚임({b4 or '없음'}→{af})")
            after_sev[i] = af
    return decided, after_sev


def stage_final(W: Path, table, conf, policy_engine, flags, retrans: dict, client, workers, yes):
    """재번역 결과를 확인해 채택하거나 되돌린다. 돌려주는 값: 문장별 기록 목록(순서는 table과 같다)."""
    terms = load_terms(W / "terms.tsv")
    before = {f["id"]: f["top_severity"] for f in flags}
    say("6 최종 확인")
    cand = {i: r for i, r in retrans.items() if r["changed"]}
    decided, after = recheck(W, "6_recheck", "재번역", table, conf, policy_engine, cand, before, "improve", client, workers, yes, terms)
    final = []
    for r in table:
        i = r["id"]
        if i in decided:
            ok, why = decided[i]
            st = "채택" if ok else "되돌림"
        elif i in retrans:
            ok, st, why = False, "그대로", "모델이 번역을 바꾸지 않음"
        else:
            ok, st, why = False, "처음 번역", ""
        final.append({"id": i, "chapter": r["chapter"], "en": r["src"], "mt": retrans[i]["mt"] if ok else r["tgt"],
                      "status": st, "why": why, "flagged": i in before, "top_severity": before.get(i),
                      "severity_now": after.get(i) if ok else before.get(i), "edit": "", "edit_why": ""})
    return final


# ───────────────────────── 5 한국어 편집 ─────────────────────────
def edit_user_text(allb, k, cur: dict, n_ctx: int):
    """원문 없이 번역만 준다. 돌려주는 sents에는 현재 번역(cur)을 함께 담는다."""
    def para(b):
        return " ".join(cur[s["id"]] for s in b["sents"] if s["translate"] and s["id"] in cur)
    ctx = [t for t in (para(x) for x in allb[max(0, k - n_ctx):k]) if t]
    sents = [dict(s, cur=cur[s["id"]]) for s in allb[k]["sents"] if s["translate"] and s["id"] in cur]
    text = ("[앞 문단 번역 — 참고용, 고치지 마세요]\n" + ("\n\n".join(ctx) if ctx else "(없음)") +
            "\n\n[다듬을 문단 — id마다 하나씩]\n" + "\n".join(f'{s["id"]}\t{s["cur"]}' for s in sents))
    return sents, text


def stage_edit(W: Path, make_mt, allb, idx, final, table, conf, policy_t, policy_engine, client, workers, yes):
    """최종 확인을 거친 번역을 한국어만 보고 다듬은 뒤, 바뀐 문장을 다시 확인해 채택하거나 되돌린다."""
    out = W / "out/5_edit.jsonl"
    cur = {r["id"]: r["mt"] for r in final}
    done = {r["id"]: r for r in jl(out) if cur.get(r["id"]) == r["mt_prev"]}
    ks = [k for k in idx if any(s["translate"] and s["id"] in cur and s["id"] not in done for s in allb[k]["sents"])]
    say(f"5 한국어 편집: 문장 {len(cur)} · 이미 한 문장 {len(done)} · 이번에 할 문단 {len(ks)}")
    if ks:
        mt = make_mt()
        packs = {k: edit_user_text(allb, k, cur, N_CTX) for k in ks}

        def ok(r, sampled):
            with open(out, "a", encoding="utf-8") as f:
                for s in r["sents"]:
                    if s["id"] in done:
                        continue
                    new = r["got"][s["id"]]
                    rec = {"id": s["id"], "en": s["en"], "mt_prev": s["cur"], "mt": new, "changed": new != s["cur"]}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n"); done[s["id"]] = rec
        out.parent.mkdir(parents=True, exist_ok=True)
        _generate(mt, edit_system(policy_t), packs, "edit", ok, W / "out/5_raw_fail.jsonl")
    cand = {i: r for i, r in done.items() if r["changed"]}
    for i, r in list(cand.items()):                   # 길이가 크게 줄면 내용이 빠졌을 수 있다
        if len(r["mt"]) < 0.6 * len(r["mt_prev"]):
            cand.pop(i); done[i] = dict(r, short=True)
    base = [dict(r, tgt=cur[r["id"]]) for r in table]
    before = {r["id"]: r["severity_now"] for r in final}
    decided, after = recheck(W, "6b_recheck_edit", "편집", base, conf, policy_engine, cand, before, "not_worse",
                             client, workers, yes, load_terms(W / "terms.tsv"))
    for r in final:
        i = r["id"]
        d = done.get(i)
        if d and d.get("short"):
            r["edit"], r["edit_why"] = "되돌림", "편집 뒤 길이가 크게 줄어듦"
        elif i in decided:
            ok_, why = decided[i]
            r["edit"], r["edit_why"] = ("채택" if ok_ else "되돌림"), why
            if ok_:
                r["mt"], r["severity_now"] = cand[i]["mt"], after.get(i)
    from collections import Counter
    say("  편집 결과:", dict(Counter(r["edit"] or "그대로" for r in final)))
    return final


# ───────────────────────── 7 산출 ─────────────────────────
HUMAN_COLS = ["사람 확인 (BridgeCore)", "사람 확인 (출판사)", "확인 메모"]
HUMAN_VALUES = ["확인함", "수정함"]


def read_human_checks(xlsx: Path) -> dict:
    """이전 7_번역본.xlsx에서 사람이 채운 확인 칸을 읽는다: 문장 id → {mt: 그때의 번역, cells: [BridgeCore, 출판사, 메모]}."""
    if not Path(xlsx).exists():
        return {}
    from openpyxl import load_workbook
    try:
        ws = load_workbook(xlsx)["번역본"]
    except Exception:
        return {}
    head = [c.value for c in ws[1]]
    if any(h not in head for h in HUMAN_COLS):
        return {}
    at = [head.index(h) for h in HUMAN_COLS]
    out = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        cells = [row[k] for k in at]
        if any(cells):
            out[row[0]] = {"mt": row[3], "cells": cells}
    return out


def stage_output(W: Path, conf, items, final, flags, tri: dict, noj, miss):
    from collections import Counter

    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    title = conf.get("자료명") or "번역"
    xlsx = W / "out/7_번역본.xlsx"
    kept = read_human_checks(xlsx)                      # 다시 만들 때 사람이 적어 둔 확인 칸을 잃지 않게
    wb = Workbook(); ws = wb.active; ws.title = "번역본"
    ws.append(["번호", "장", "원문", "번역", "상태", "엔진 지적(처음 번역)", "선별", "비고", "편집"] + HUMAN_COLS)
    fl = {f["id"]: f for f in flags}
    carried = 0
    for r in final:
        f = fl.get(r["id"])
        note = "\n".join(triage.flag_lines(f)) if f else ""
        dec = (tri.get(r["id"], {}).get("output") or {}).get("decision", "") if f else ""
        k = kept.get(r["id"])
        human = list(k["cells"]) if k and k["mt"] == r["mt"] else [None] * len(HUMAN_COLS)   # 번역이 바뀐 문장의 확인은 버린다
        carried += any(human)
        ws.append([r["id"], r["chapter"], r["en"], r["mt"], r["status"], note, dec, r["why"],
                   (r["edit"] + (": " + r["edit_why"] if r["edit"] == "되돌림" else "")) if r.get("edit") else ""] + human)
    for row in ws.iter_rows():
        for c in row:
            c.font, c.alignment = Font(name="Arial", size=10, bold=c.row == 1), Alignment(wrap_text=True, vertical="top")
    for c in ws[1]:
        c.fill = PatternFill("solid", start_color="D9E1F2")
    for col, w in zip("ABCDEFGHIJKL", (10, 6, 50, 50, 10, 46, 8, 30, 24, 14, 14, 30)):
        ws.column_dimensions[col].width = w
    n = len(final)
    if n:
        from openpyxl.worksheet.datavalidation import DataValidation
        dv = DataValidation(type="list", formula1='"' + ",".join(HUMAN_VALUES) + '"', allow_blank=True)
        ws.add_data_validation(dv); dv.add(f"J2:K{n + 1}")
        for row in ws.iter_rows(min_row=2, max_row=n + 1, min_col=10, max_col=12):
            for c in row:
                c.fill = PatternFill("solid", start_color="FFF2CC")
    ws.freeze_panes = "A2"
    ws2 = wb.create_sheet("확인 범위")
    rng = lambda col: f"번역본!${col}$2:${col}${max(n, 1) + 1}"
    rows2 = [("자료", title), ("문장 수", n), ("엔진이 짚은 문장(처음 번역)", len(flags)),
             ("다시 번역해 채택한 문장", sum(r["status"] == "채택" for r in final)),
             ("엔진이 판정하지 못한 문장", len(noj)), ("", ""),
             ("사람이 확인한 문장 — BridgeCore", f'=COUNTA({rng("J")})'),
             ("  그중 사람이 고친 문장", f'=COUNTIF({rng("J")},"수정함")'),
             ("사람이 확인한 문장 — 출판사", f'=COUNTA({rng("K")})'),
             ("  그중 사람이 고친 문장", f'=COUNTIF({rng("K")},"수정함")'), ("", ""),
             ("표기 문구(초안)", f'="AI 번역 · 엔진 검증 "&(B2-B5)&"문장 · 사람 확인 BridgeCore "&B7&"문장, 출판사 "&B9&"문장"'), ("", ""),
             ("적는 법", "번역본 시트의 노란 칸(J, K)에 문장을 읽은 사람의 소속 칸을 골라 채웁니다: 확인함 = 읽고 그대로 둠, 수정함 = 읽고 번역(D 칸)을 고침. 비어 있으면 사람이 보지 않은 문장입니다."),
             ("주의", "엔진 검증은 사람 확인이 아닙니다. 엔진은 틀릴 수 있고, 같은 문장을 다시 돌리면 가벼운 지적은 바뀔 수 있습니다.")]
    for r2 in rows2:
        ws2.append(list(r2))
    for row in ws2.iter_rows():
        for c in row:
            c.font, c.alignment = Font(name="Arial", size=10, bold=c.column == 1), Alignment(wrap_text=True, vertical="top")
    ws2.column_dimensions["A"].width, ws2.column_dimensions["B"].width = 34, 90
    wb.save(xlsx)
    if carried:
        say(f"  사람 확인 칸: 이전 파일에서 {carried}문장을 옮김(번역이 바뀐 문장은 비움)")
    wl(W / "out/7_translation.jsonl", [{"id": r["id"], "en": r["en"], "mt": r["mt"], "status": r["status"], "edit": r.get("edit", "")} for r in final])
    wl(W / "out/6_final.jsonl", final)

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
    erev = [r for r in final if r.get("edit") == "되돌림"]
    if any(r.get("edit") for r in final):
        lines += ["## 다듬었지만 되돌린 문장", ""] + ([f"- {r['id']}: {r['edit_why']}" for r in erev] or ["(없음)"]) + [""]
    lines += ["## 판정을 받지 못한 문장", ""] + ([f"- {i}" for i in noj] or ["(없음)"]) + [""]
    if miss:
        lines += ["## 번역되지 않은 문장", ""] + [f"- {i}" for i in miss] + [""]
    (W / "out/7_정해야_할_것.md").write_text("\n".join(lines), encoding="utf-8")
    summary = {"sentences": len(final), "flagged": len(flags), "selected": sum(1 for t in tri.values() if t.get("fix")) if tri else len(flags),
               "status": dict(st), "unjudged": len(noj), "untranslated": len(miss)}
    summary["human_check"] = {"where": "7_번역본.xlsx의 J·K 칸(소속별), 집계는 '확인 범위' 시트",
                              "carried_over": carried}
    if any(r.get("edit") for r in final):
        summary["edit"] = dict(Counter(r["edit"] for r in final if r.get("edit")))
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
        if "names" in schema.get("properties", {}):
            self.calls.append(("prepare", ""))
            out = {"book_intro": "가짜 책 소개입니다.", "narration": "1인칭 서술, '-다'체", "names": [{"src": "Gatsby", "ko": "개츠비"}],
                   "address": ["Mr. ○○은 \"○○ 씨\"로 옮깁니다."], "relations": [], "catchphrases": [{"who": "개츠비", "src": "old sport", "ko": "친구"}],
                   "era_words": [], "speech": [{"speaker": "닉", "to": "톰", "speaker_src": "Nick", "to_src": "Tom", "level": "반말", "note": ""}],
                   "people": [{"name": "닉", "desc": "이야기를 들려주는 사람"}],
                   "decide": [{"item": "old sport의 번역", "options": "친구 / 형씨", "draft_choice": "친구", "why": "가짜 이유", "evidence_ids": ["S000729"]}]}
        elif "axes" in schema.get("properties", {}):
            iid = text.split("[문항 ID] ")[1].split("\n")[0].strip()
            src, tgt = self._field(text, "평가대상 원문"), self._field(text, "평가대상 번역문")
            sev = "major" if re.search(r"\d", src) else "minor" if re.search(r"\b(not|never)\b", src) else None
            if tgt.startswith("재번역:") and "never" not in src:
                sev = None
            if tgt.startswith("편집:") and re.search(r"\balways\b", src):
                sev = "major"                       # 편집이 뜻을 바꾼 경우를 흉내 낸다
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
def init_gatsby(W: Path, policy: str = "v0"):
    """작업 폴더를 개츠비 자료로 채운다. 방침 v0 = 11/28 시험과 같은 방침, v1 = 12/9 수안님 결정 반영
    (닉→데이지 반말, 머틀→톰·윌슨 존댓말. 나머지는 v0와 같음)."""
    import shutil
    D = ROOT / "data/book/gatsby"
    (W / "triage").mkdir(parents=True, exist_ok=True)
    shutil.copy(D / "sentences.jsonl", W / "sentences.jsonl")
    conf = {"자료명": "The Great Gatsby", "저자·기관": "F. Scott Fitzgerald", "장르": "출판 콘텐츠",
            "출처": "Project Gutenberg #64317 (1925, 퍼블릭 도메인)", "목적": "책의 내용과 서술의 기능을 이해", "매체": "출판물 본문"}
    (W / "book.json").write_text(json.dumps({"conf": conf, "base_prompt": "gatsby"}, ensure_ascii=False, indent=1), encoding="utf-8")
    if policy == "v0":
        (W / "policy_translate.txt").write_text(P.POLICY.strip() + "\n", encoding="utf-8")
        assert translate_system(read_opt(W / "policy_translate.txt")) == P.system_text(gt, "policy_next5")
    else:
        shutil.copy(D / f"profile/gatsby_policy_translate_{policy}.txt", W / "policy_translate.txt")
    shutil.copy(D / f"profile/gatsby_policy_for_engine_{policy}.md", W / "policy_engine.md")
    for f in ("book_intro.txt", "people.txt"):
        shutil.copy(D / "triage" / f, W / "triage" / f)
    say(f"작업 폴더를 채웠습니다: {W} (방침 {policy})")


def run(W: Path, chapters=None, limit=0, mt_kind="gemma", api_kind="live", bs=4, workers=4, yes=False,
        use_triage=True, spec="v0", stop_after=None, replay=None, client=None, edit=False, redo_prepare=False,
        prepare_runs=1, hold_for_review=False) -> dict:
    W = Path(W)
    rows = G.read_jsonl(W / "sentences.jsonl")
    allb, idx = gt.blocks(rows, set(chapters) if chapters else None)
    book = json.loads(read_opt(W / "book.json") or "{}")
    conf = book.get("conf", {})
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

    made = stage_prepare(W, rows, book, client, yes, redo_prepare, prepare_runs)
    if hold_for_review and made and made.get("review"):
        say(f"사람이 볼 항목 {len(made['review'])}개가 있어 번역 전에 멈춥니다(--hold-for-review). {W}/decide.md 의 1번을 보고")
        say("  고칠 것은 policy_translate.txt·policy_engine.md에서 고친 뒤 같은 명령으로 다시 실행하세요. 그대로 두고 다시 실행하면 초안대로 진행합니다.")
        for x in made["review"]:
            say(f"   - {x['item']}: 초안 {x['draft_choice']}" + (f" (선택지 {x['options']})" if x.get("options") else ""))
        return {}
    if stop("prepare"):
        return {}
    pol_t, pol_e = read_opt(W / "policy_translate.txt"), read_opt(W / "policy_engine.md")
    mt, miss = stage_translate(W, make_mt, allb, idx, pol_t, limit, book)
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
    retrans = stage_retranslate(W, make_mt, allb, ks, mt, selected, pol_t, book)
    if stop("retranslate"):
        return {}
    final = stage_final(W, table, conf, pol_e, flags, retrans, client, workers, yes)
    if edit:
        final = stage_edit(W, make_mt, allb, ks, final, table, conf, pol_t, pol_e, client, workers, yes)
    else:
        say("5 한국어 편집: 끔(--edit 를 주면 실행)")
    wl(W / "out/6_final.jsonl", final)
    from collections import Counter
    say("  최종:", dict(Counter(f["status"] for f in final)))
    if stop("final"):
        return {}
    return stage_output(W, conf, items, final, flags, tri, noj, miss)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, help="작업 폴더")
    ap.add_argument("--init-gatsby", action="store_true", help="작업 폴더를 개츠비 자료로 채우고 끝냄")
    ap.add_argument("--gatsby-policy", default="v0", choices=["v0", "v1"], help="--init-gatsby 에 쓸 방침. v0 = 11/28, v1 = 12/9 결정 반영")
    ap.add_argument("--chapters", help="번역할 장(쉼표로 구분, 예: I,III). 비우면 책 전체")
    ap.add_argument("--limit", type=int, default=0, help="앞에서부터 이 수만큼의 문단만(시험)")
    ap.add_argument("--mt", default="gemma", choices=["gemma", "fake"], help="번역 모델. fake는 모델 없이 연결만 확인")
    ap.add_argument("--api", default="live", choices=["live", "fake"], help="검증·선별 호출. fake는 API 없이 연결만 확인")
    ap.add_argument("--no-triage", action="store_true", help="선별을 건너뛰고 짚인 문장을 모두 다시 번역")
    ap.add_argument("--spec", default="v0", help="선별 사양(이름 또는 폴더)")
    ap.add_argument("--edit", action="store_true", help="한국어 편집 단계를 실행(기본은 끔)")
    ap.add_argument("--redo-prepare", action="store_true", help="준비 단계를 다시 하고 방침 파일을 새 초안으로 덮어씀")
    ap.add_argument("--prepare-runs", type=int, default=1, help="준비 단계에서 초안을 이 수만큼 만들어 다수결로 합침(기본 1)")
    ap.add_argument("--hold-for-review", action="store_true", help="준비 단계가 새 초안을 만들었고 사람이 볼 항목이 있으면 번역 전에 멈춤")
    ap.add_argument("--stop-after", choices=STAGES[:-1], help="이 단계까지만 실행")
    ap.add_argument("--bs", type=int, default=4); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--yes", action="store_true", help="비용 확인 질문 없이 진행")
    a = ap.parse_args(argv)
    W = Path(a.work)
    if a.init_gatsby:
        return init_gatsby(W, a.gatsby_policy)
    if not (W / "sentences.jsonl").exists():
        sys.exit(f"{W}/sentences.jsonl 이 없습니다. 개츠비라면 --init-gatsby 로 먼저 채우세요.")
    run(W, a.chapters.split(",") if a.chapters else None, a.limit, a.mt, a.api, a.bs, a.workers, a.yes,
        not a.no_triage, a.spec, a.stop_after, edit=a.edit, redo_prepare=a.redo_prepare, prepare_runs=a.prepare_runs,
        hold_for_review=a.hold_for_review)


if __name__ == "__main__":
    main()
