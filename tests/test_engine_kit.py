"""묶음용 verify.py가 만드는 문항이 개츠비 시험 때 엔진에 준 문항과 같은지 본다 (API 호출 없음)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "engine_kit"))
import verify  # noqa: E402

EV = ROOT / "data/book/gatsby/eval"
GCONF = {"자료명": "The Great Gatsby", "저자·기관": "F. Scott Fitzgerald", "장르": "출판 콘텐츠",
         "출처": "Project Gutenberg #64317 (1925, 퍼블릭 도메인)", "목적": "책의 내용과 서술의 기능을 이해", "매체": "출판물 본문"}
FIELDS = ("doc_info", "brief", "src_paragraph", "tgt_paragraph", "src", "tgt")


def _rows(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def _sents(target_ids):
    allr = sorted(_rows(EV / "pipe_policy_next5__all.jsonl"), key=lambda r: r["book_sentence_id"])
    out, pno, last = [], 0, None
    for n, r in enumerate(allr, 2):
        if r["src_paragraph"] != last:
            pno, last = pno + 1, r["src_paragraph"]
        chap = next(l.split(":", 1)[1].strip() for l in r["doc_info"].split("\n") if l.startswith("장·절"))
        out.append({"row": n, "id": r["item_id"], "chapter": chap, "para": str(pno), "src": r["src"], "tgt": r["tgt"],
                    "skip": r["item_id"] not in target_ids})
    return out, allr


def test_items_match_gatsby_603():
    ref = {r["item_id"]: r for r in _rows(EV / "pipe_policy_next5__target603_prev5next5.jsonl")}
    sents, allr = _sents(set(ref))
    # 저장된 문단이 문장을 이어 붙인 것과 다른 문단(책 전체에서 3곳)은 비교에서 뺀다
    by_para = {}
    for r in allr:
        by_para.setdefault((r["doc_info"], r["src_paragraph"]), []).append(r)
    odd = {r["item_id"] for (_, sp), g in by_para.items() if " ".join(x["src"] for x in g) != sp for r in g}
    items = {it["item_id"]: it for it in verify.build_items(sents, GCONF, "", 5)}
    assert set(items) == set(ref)
    diff = [i for i in ref if i not in odd and any(items[i][f] != ref[i][f] for f in FIELDS)]
    assert not diff, diff[:5]
    assert len([i for i in ref if i not in odd]) >= 590


def test_policy_goes_to_system_extra_unchanged():
    ref = _rows(EV / "pipe_policy_next5__target603_prev5next5_policysys.jsonl")
    pol = (ROOT / "data/book/gatsby/profile/gatsby_policy_for_engine_v0.md").read_text(encoding="utf-8").strip()
    sents, _ = _sents({r["item_id"] for r in ref})
    items = {it["item_id"]: it for it in verify.build_items(sents, GCONF, pol, 5)}
    assert all(items[r["item_id"]]["system_extra"] == r["system_extra"] for r in ref)


def test_plain_policy_gets_header_and_paragraph_grouping():
    sents = [{"row": 2, "id": "", "chapter": "", "para": "1", "src": "A.", "tgt": "가.", "skip": False},
             {"row": 3, "id": "", "chapter": "", "para": "1", "src": "B.", "tgt": "나.", "skip": False},
             {"row": 4, "id": "", "chapter": "", "para": "", "src": "C.", "tgt": "다.", "skip": True},
             {"row": 5, "id": "", "chapter": "", "para": "", "src": "D.", "tgt": "라.", "skip": False}]
    items = verify.build_items(sents, {"자료명": "시험"}, "용어는 통일한다.", 5)
    assert [it["item_id"] for it in items] == ["L0002", "L0003", "L0005"]
    assert items[0]["src_paragraph"] == "(평가 대상 문장이 속한 문단)\nA. B.\n\n(뒤 문장)\nC.\nD."
    assert items[2]["tgt_paragraph"] == "(앞 문장의 번역)\n가.\n나.\n다.\n\n(평가 대상 문장이 속한 문단의 번역)\n라."
    assert items[0]["system_extra"].startswith("[번역 방침] 시험\n") and items[0]["system_extra"].endswith("용어는 통일한다.")
    assert verify.build_items(sents[:1], {}, "", 5)[0]["src_paragraph"] == "A."
