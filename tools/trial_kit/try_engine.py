"""브릿지코어 6축 검증엔진 — 소량 체험용.

    python try_engine.py 입력_예시.xlsx           # 실제 판정 (API 키 필요, 8문장에 약 0.15달러)
    python try_engine.py 입력_예시.xlsx --dry     # 엔진에 보낼 요청만 만들어 봄 (무료, 키 없어도 됨)
    python try_engine.py 내문장.xlsx --name mytest

입력 엑셀(첫 시트, 첫 줄은 제목): 번호 | 원문 문장 | 번역 문장 | 원문 문단 | 번역 문단 | 문서 정보 | 평가 조건
- 꼭 채울 칸은 '원문 문장'과 '번역 문장'뿐입니다.
- '원문 문단'·'번역 문단'은 그 문장이 들어 있는 문단입니다. 비우면 문장만 보고 판정합니다(문맥이 필요한 축은 약해집니다).
- '문서 정보'와 '평가 조건'을 비우면 일반 문서용 기본값이 들어갑니다.

결과: 결과/<이름>_poc.html (문장별 판정 카드, 브라우저로 열기) · 결과/<이름>_poc_review.xlsx (표)
설정은 평가에 쓴 것과 같습니다: 판정 지침 v1.1, Claude Sonnet 5.5, effort medium.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

DEFAULT_DOC = "자료명: (입력하지 않음)\n장르: 일반 문서"
DEFAULT_BRIEF = ("독자: 한국어 일반 독자\n목적: 문서의 내용과 기능을 원문대로 이해\n매체: 문서 본문\n"
                 "관계·상황: 문서의 실제 서술·대화 상황을 기준으로 읽음\n"
                 "허용 범위: 자연스러운 한국어 어순·문장 분할 허용. 핵심 내용·의도·문화 함의·관계·구조·규범성 변경 불허")
COLS = {"번호": "item_id", "원문 문장": "src", "번역 문장": "tgt", "원문 문단": "src_paragraph",
        "번역 문단": "tgt_paragraph", "문서 정보": "doc_info", "평가 조건": "brief"}


def read_items(xlsx: Path) -> list[dict]:
    from openpyxl import load_workbook
    ws = load_workbook(xlsx, read_only=True, data_only=True).worksheets[0]
    rows = list(ws.iter_rows(values_only=True))
    head = [str(c).strip() if c is not None else "" for c in rows[0]]
    miss = [k for k in ("원문 문장", "번역 문장") if k not in head]
    if miss:
        sys.exit(f"{xlsx.name}: 첫 줄에 {miss} 제목이 없습니다. 입력_예시.xlsx의 제목 줄을 그대로 쓰세요.")
    items = []
    for n, row in enumerate(rows[1:], 1):
        r = {COLS[h]: (str(v).strip() if v is not None else "") for h, v in zip(head, row) if h in COLS}
        if not r.get("src") and not r.get("tgt"):
            continue
        if not r.get("src") or not r.get("tgt"):
            sys.exit(f"{xlsx.name} {n + 1}번째 줄: 원문 문장과 번역 문장을 모두 채워 주세요.")
        r["item_id"] = r.get("item_id") or f"T{n:03d}"
        r["src_paragraph"] = r.get("src_paragraph") or r["src"]
        r["tgt_paragraph"] = r.get("tgt_paragraph") or r["tgt"]
        r["doc_info"] = r.get("doc_info") or DEFAULT_DOC
        r["brief"] = r.get("brief") or DEFAULT_BRIEF
        r.update(has_figure=False, figure=None)
        items.append(r)
    if not items:
        sys.exit(f"{xlsx.name}: 문장이 없습니다.")
    ids = [r["item_id"] for r in items]
    if len(ids) != len(set(ids)):
        sys.exit(f"{xlsx.name}: '번호'가 겹칩니다.")
    return items


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("xlsx")
    ap.add_argument("--name", help="실행 이름(결과 파일 이름에 쓰임). 비우면 날짜·시각")
    ap.add_argument("--dry", action="store_true", help="API를 부르지 않고 요청만 만들어 봄")
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)

    from bridgecore.runner import load_env, run
    items = read_items(Path(a.xlsx))
    name = a.name or "try_" + datetime.now().strftime("%m%d_%H%M%S")
    src_file = ROOT / "runs" / f"{name}__items.jsonl"
    src_file.parent.mkdir(exist_ok=True)
    src_file.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items), encoding="utf-8")
    print(f"문장 {len(items)}개 · 모델 {a.model} · 판정 지침 v1_1")
    if not a.dry:
        load_env()
    out = run(items, model=a.model, version="v1_1", run_name=name, live=not a.dry, out_root=ROOT / "runs",
              max_tokens=16000, extra_meta={"items_source": str(src_file)}, effort="medium", thinking=True,
              workers=a.workers, retries=2)
    if a.dry:
        print(f"요청을 만들어 {out / 'requests.jsonl'} 에 저장했습니다. 실제 판정은 --dry 를 빼고 실행하세요.")
        return 0
    from bridgecore.poc_report import make_poc_report
    make_poc_report(out, items, ROOT / "결과", title=f"번역 검증 엔진 결과 — {Path(a.xlsx).stem}",
                    note="소량 체험 실행입니다. 엔진 판정은 틀릴 수 있습니다.", name=name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
