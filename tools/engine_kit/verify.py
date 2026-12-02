"""브릿지코어 6축 검증엔진 — 엑셀을 넣으면 판정 결과(HTML·엑셀)가 나옵니다.

    python verify.py 내번역.xlsx              # 문장 수와 예상 비용을 보여 주고, 확인한 뒤 판정
    python verify.py 내번역.xlsx --dry        # 엔진에 보낼 요청만 만들어 봄 (무료, 키 없어도 됨)
    python verify.py 내번역.xlsx --yes        # 묻지 않고 바로 판정
    python verify.py 내번역.xlsx --context 0  # 앞뒤 문장을 붙이지 않고 문단만 보고 판정
    python verify.py 내번역.xlsx --policy 방침.md   # 번역 방침을 엔진에 함께 줌 ('방침' 시트 대신 파일로)

입력 엑셀은 `입력_양식.xlsx`를 복사해서 씁니다. 시트는 세 개입니다.
- '문장'  : 한 줄에 원문 한 문장과 그 번역. 문서 순서대로. 제목 줄: 번호 | 장 | 문단 | 원문 | 번역 | 제외
            꼭 채울 칸은 '원문'과 '번역'뿐입니다.
            '문단'에 같은 값이 이어지면 한 문단으로 봅니다. 비우면 그 문장 하나가 한 문단입니다.
            '장'을 적으면 앞뒤 문장을 같은 장 안에서만 가져옵니다.
            '제외'에 아무 글자나 적으면 그 줄은 판정하지 않고 다른 문장의 문맥으로만 씁니다.
- '설정'  : 자료명·장르·독자 같은 문서 정보 (비우면 일반 문서용 기본값)
- '방침'  : 번역 방침. 한 줄에 하나씩. 비우면 방침 없이 판정합니다.

엔진은 문장마다 그 문장이 든 문단, 앞 5문장, 뒤 5문장(과 각각의 번역)을 함께 봅니다.
판정 설정은 평가에 쓴 것과 같습니다: 판정 지침 v1.1, Claude Sonnet 5.5, effort medium.
같은 파일을 다시 실행하면 이미 판정한 문장은 다시 부르지 않습니다(비용이 또 들지 않음).
"""
import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = next((p for p in (HERE, *HERE.parents) if (p / "bridgecore" / "runner.py").exists()), HERE)
sys.path.insert(0, str(ROOT))

USD_PER_SENTENCE = 0.012      # 개츠비 603문장(앞뒤 5문장 포함) 실측: 7.06~7.25달러
DOC_KEYS = ("자료명", "저자·기관", "장르", "출처")
BRIEF_DEFAULT = {
    "독자": "한국어 일반 독자",
    "목적": "문서의 내용과 기능을 원문대로 이해",
    "매체": "문서 본문",
    "관계·상황": "문서의 실제 서술·대화 상황을 기준으로 읽음",
    "허용 범위": "자연스러운 한국어 어순·문장 분할 허용. 핵심 내용·의도·문화 함의·관계·구조·규범성 변경 불허",
}
HEAD = {"번호": "id", "장": "chapter", "장·절": "chapter", "문단": "para", "원문": "src", "원문 문장": "src",
        "번역": "tgt", "번역 문장": "tgt", "제외": "skip"}
POLICY_HEAD = ("[번역 방침] {title}\n\n"
               "이 번역은 아래 방침에 따라 옮긴 것이다. 판정할 때 다음 두 가지를 지킨다.\n"
               "- 방침대로 옮긴 것은 훼손으로 판정하지 않는다.\n"
               "- 방침을 어긴 번역은 해당 축에서 훼손으로 판정하고, 판정 이유에 어느 방침을 어겼는지 적는다. "
               "뜻이 달라지지 않는 방침 위반의 심각도는 minor로 한다.\n"
               "그 밖의 판정 기준은 그대로다.\n\n")


def cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return str(v).strip()


def read_book(xlsx: Path):
    """(문장 줄 목록, 설정 dict, 방침 글) 을 돌려준다."""
    from openpyxl import load_workbook
    wb = load_workbook(xlsx, read_only=True, data_only=True)
    ws = wb["문장"] if "문장" in wb.sheetnames else wb.worksheets[0]
    rows = [r for r in ws.iter_rows(values_only=True)]
    if not rows:
        sys.exit(f"{xlsx.name}: '{ws.title}' 시트가 비어 있습니다.")
    head = [cell(c) for c in rows[0]]
    cols = {HEAD[h]: i for i, h in enumerate(head) if h in HEAD}
    miss = [k for k, f in (("원문", "src"), ("번역", "tgt")) if f not in cols]
    if miss:
        sys.exit(f"{xlsx.name}: '{ws.title}' 시트 첫 줄에 {miss} 제목이 없습니다. 입력_양식.xlsx의 제목 줄을 그대로 쓰세요.")
    sents = []
    for n, row in enumerate(rows[1:], 2):
        g = lambda f: cell(row[cols[f]]) if f in cols and cols[f] < len(row) else ""
        src, tgt = g("src"), g("tgt")
        if not src and not tgt:
            continue
        if not src or not tgt:
            sys.exit(f"{xlsx.name} '{ws.title}' 시트 {n}번째 줄: 원문과 번역을 모두 채워 주세요.")
        sents.append({"row": n, "id": g("id"), "chapter": g("chapter"), "para": g("para"),
                      "src": src, "tgt": tgt, "skip": bool(g("skip"))})
    if not sents:
        sys.exit(f"{xlsx.name}: 문장이 없습니다.")
    conf = {}
    if "설정" in wb.sheetnames:
        for row in wb["설정"].iter_rows(values_only=True):
            if row and cell(row[0]) and len(row) > 1 and cell(row[1]):
                conf[cell(row[0])] = cell(row[1])
    policy = ""
    if "방침" in wb.sheetnames:
        lines = [cell(row[0]) if row else "" for row in wb["방침"].iter_rows(values_only=True)]
        lines = [l for l in lines if not l.startswith("※")]       # 양식의 안내 줄
        policy = "\n".join(lines).strip()
    return sents, conf, policy


def build_items(sents: list[dict], conf: dict, policy: str, n_ctx: int) -> list[dict]:
    """줄 목록을 엔진 문항으로 바꾼다. 문맥 붙이는 방식은 개츠비 시험(tools/gatsby_prev_context_items.py)과 같다:
    같은 장 안에서, 평가 문장과 같은 문단에 든 문장은 빼고, 바로 앞 N문장과 바로 뒤 N문장을 문단 위아래에 붙인다."""
    # 문단 묶기: 같은 장에서 '문단' 값이 같은 줄이 이어지면 한 문단
    pid, last = -1, None
    for s in sents:
        key = (s["chapter"], s["para"])
        if not s["para"] or key != last:
            pid += 1
        s["pid"] = pid
        last = key if s["para"] else None
    paras: dict[int, list[dict]] = {}
    for s in sents:
        paras.setdefault(s["pid"], []).append(s)
    ptext = {p: (" ".join(x["src"] for x in g), " ".join(x["tgt"] for x in g)) for p, g in paras.items()}

    doc = "\n".join(f"{k}: {conf[k]}" for k in DOC_KEYS if conf.get(k)) or "자료명: (입력하지 않음)\n장르: 일반 문서"
    brief = "\n".join(f"{k}: {conf.get(k) or v}" for k, v in BRIEF_DEFAULT.items())
    if policy and not policy.startswith("[번역 방침]"):
        policy = POLICY_HEAD.format(title=conf.get("자료명") or "(자료명 없음)") + policy

    items = []
    for i, s in enumerate(sents):
        if s["skip"]:
            continue
        def walk(step):
            got, j = [], i + step
            while 0 <= j < len(sents) and len(got) < n_ctx:
                q = sents[j]
                if q["chapter"] != s["chapter"]:
                    break
                if q["pid"] != s["pid"]:
                    got.append(q)
                j += step
            return got
        prev, nxt = walk(-1)[::-1], walk(1)
        sp, tp = ptext[s["pid"]]
        if prev or nxt:
            sp = "(평가 대상 문장이 속한 문단)\n" + sp
            tp = "(평가 대상 문장이 속한 문단의 번역)\n" + tp
        if prev:
            sp = "(앞 문장)\n" + "\n".join(q["src"] for q in prev) + "\n\n" + sp
            tp = "(앞 문장의 번역)\n" + "\n".join(q["tgt"] for q in prev) + "\n\n" + tp
        if nxt:
            sp = sp + "\n\n(뒤 문장)\n" + "\n".join(q["src"] for q in nxt)
            tp = tp + "\n\n(뒤 문장의 번역)\n" + "\n".join(q["tgt"] for q in nxt)
        it = {"item_id": s["id"] or f"L{s['row']:04d}",
              "doc_info": doc + (f"\n장·절: {s['chapter']}" if s["chapter"] else ""),
              "brief": brief, "src_paragraph": sp, "tgt_paragraph": tp, "src": s["src"], "tgt": s["tgt"],
              "has_figure": False, "figure": None, "row": s["row"]}
        if policy:
            it["system_extra"] = policy
        items.append(it)
    ids = [it["item_id"] for it in items]
    dup = sorted({x for x in ids if ids.count(x) > 1})
    if dup:
        sys.exit(f"'번호'가 겹칩니다: {dup[:5]}")
    return items


class _quiet:
    """엔진이 찍는 개발용 안내 줄(채점 명령 등)은 보이지 않게 한다."""
    HIDE = ("채점:", "토큰 합계:", "실제 실행:", "실행 폴더:")

    def __enter__(self):
        self.real, self.buf = sys.stdout, ""
        sys.stdout = self
        return self

    def write(self, t):
        self.buf += t
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            if not line.startswith(self.HIDE):
                self.real.write(line + "\n")

    def flush(self):
        self.real.flush()

    def __exit__(self, *exc):
        if self.buf:
            self.real.write(self.buf)
        sys.stdout = self.real


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("xlsx")
    ap.add_argument("--dry", action="store_true", help="API를 부르지 않고 요청만 만들어 봄")
    ap.add_argument("--yes", action="store_true", help="비용 확인 질문 없이 바로 실행")
    ap.add_argument("--context", type=int, default=5, help="함께 줄 앞·뒤 문장 수 (기본 5, 0이면 문단만)")
    ap.add_argument("--policy", help="번역 방침 파일(.md/.txt). 주면 '방침' 시트 대신 이 파일을 씁니다")
    ap.add_argument("--name", help="실행 이름. 비우면 파일 이름과 내용으로 자동 생성")
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)

    xlsx = Path(a.xlsx)
    if not xlsx.exists():
        sys.exit(f"파일이 없습니다: {xlsx}")
    sents, conf, policy = read_book(xlsx)
    if a.policy:
        policy = Path(a.policy).read_text(encoding="utf-8").strip()
    items = build_items(sents, conf, policy, a.context)
    if not items:
        sys.exit("판정할 문장이 없습니다('제외' 칸을 확인하세요).")

    blob = json.dumps([items, a.model, a.context], ensure_ascii=False, sort_keys=True).encode("utf-8")
    name = a.name or re.sub(r"[^\w가-힣-]+", "_", xlsx.stem)[:40] + "_" + hashlib.sha1(blob).hexdigest()[:6]
    runs = HERE / "runs"
    runs.mkdir(exist_ok=True)
    (runs / f"{name}__items.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items), encoding="utf-8")

    from bridgecore.runner import latest_records, load_env, run, _ok
    done = sum(_ok(r) for i, r in latest_records(runs / name).items() if i in {it["item_id"] for it in items})
    todo = len(items) - done
    print(f"\n읽은 줄 {len(sents)} · 판정할 문장 {len(items)} (문맥으로만 쓰는 줄 {len(sents) - len(items)})"
          f" · 앞뒤 문장 {a.context}개씩 · 방침 {'있음 (' + str(len(policy)) + '자)' if policy else '없음'}")
    if done:
        print(f"이미 판정한 문장 {done}개는 다시 부르지 않습니다.")
    kw = dict(model=a.model, version="v1_1", run_name=name, out_root=runs, max_tokens=16000,
              extra_meta={"items_source": f"{name}__items.jsonl", "input_file": xlsx.name, "context": a.context,
                          "policy_chars": len(policy)},
              effort="medium", thinking=True, workers=a.workers, retries=2)
    if a.dry:
        with _quiet():
            out = run(items, live=False, **kw)
        print(f"요청을 만들어 {out / 'requests.jsonl'} 에 저장했습니다. 실제 판정은 --dry 를 빼고 실행하세요.")
        return 0
    load_env(HERE / ".env")
    load_env()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("API 키가 없습니다. .env.example을 .env로 복사해 ANTHROPIC_API_KEY= 뒤에 키를 넣으세요.")
    if todo:
        est = todo * USD_PER_SENTENCE
        print(f"예상 비용: 약 {est:.2f}달러 (새로 판정할 {todo}문장 × 문장당 약 1.2센트. 문장이 길면 더 듭니다) · "
              f"예상 시간: 약 {max(1, round(todo * 5 / a.workers / 60))}분")
        if not a.yes:
            try:
                ans = input("진행할까요? (y 입력 후 Enter) ").strip().lower()
            except EOFError:
                ans = ""
            if ans not in ("y", "yes", "ㅛ", "네", "예"):
                print("실행하지 않았습니다.")
                return 0
    with _quiet():
        out = run(items, live=True, **kw)

    from bridgecore.io_utils import read_json
    from bridgecore.poc_report import make_poc_report
    res = HERE / "결과"
    note = (f"입력 파일 {xlsx.name} · 문장마다 앞뒤 {a.context}문장을 함께 봄 · 번역 방침 {'줌' if policy else '없음'}. "
            "엔진 판정은 틀릴 수 있습니다. 같은 문장을 다시 돌리면 가벼운 지적은 바뀔 수 있습니다.")
    make_poc_report(out, items, res, title=f"번역 검증 결과 — {xlsx.stem}", note=note, name=name)
    s = read_json(res / f"{name}_poc_summary.json")
    sev = s.get("by_max_sev") or {}
    print(f"\n■ 판정 {s['n_ok']}/{s['n']}문장 · 문제를 짚은 문장 {s['n_flagged']} "
          f"(치명 {sev.get('critical', 0)} · 중대 {sev.get('major', 0)} · 경미 {sev.get('minor', 0)}) · 문제없음 {s['n_clean']}"
          + (f" · 실제 비용 {s['cost_usd']:.2f}달러" if s.get("cost_usd") is not None else ""))
    print(f"■ 결과: {res / (name + '_poc.html')}  (브라우저로 열기)\n         {res / (name + '_poc_review.xlsx')}  (검토용 표)")
    from bridgecore.span_check import span_problems
    by_id = {it["item_id"]: it for it in items}
    odd = [(i, w) for i, r in latest_records(out).items() if i in by_id for w in span_problems(r.get("output"), by_id[i])]
    if odd:
        print(f"■ 엔진이 인용한 구간이 원문·번역문에 그대로 없는 지적 {len(odd)}건 (그 지적은 직접 확인하세요): "
              + ", ".join(sorted({i for i, _ in odd})[:10]))
    if s["n_ok"] < s["n"]:
        print("판정하지 못한 문장이 있습니다. 같은 명령을 다시 실행하면 그 문장만 다시 부릅니다.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
