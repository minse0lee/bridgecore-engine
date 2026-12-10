"""영→한 파이프라인(translation/en2ko_pipeline.py): 모델·API 없이 연결을 확인하고, 기록된 개츠비 결과와 대조한다."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "translation"))
import en2ko_pipeline as PL  # noqa: E402

D = ROOT / "data/book/gatsby"


def _work(tmp_path):
    W = tmp_path / "w"
    PL.init_gatsby(W)
    return W


def test_fake_end_to_end_and_resume(tmp_path):
    W = _work(tmp_path)
    api = PL.FakeAPI()
    s = PL.run(W, ["I"], limit=40, mt_kind="fake", client=api)
    assert s["sentences"] == 108 and s["flagged"] == 8 and s["selected"] == 1 and s["status"] == {"처음 번역": 107, "채택": 1}
    for f in ("1_translation.jsonl", "2_flags.jsonl", "3_selected.jsonl", "4_retrans.jsonl", "6_final.jsonl",
              "7_번역본.xlsx", "7_translation.jsonl", "7_정해야_할_것.md", "7_요약.json", "7_검증보고서_poc.html"):
        assert (W / "out" / f).exists(), f
    fin = {r["id"]: r for r in PL.jl(W / "out/6_final.jsonl")}
    got = [r for r in fin.values() if r["status"] == "채택"]
    assert got[0]["mt"].startswith("재번역:") and all(r["mt"].startswith("번역:") for r in fin.values() if r["status"] != "채택")
    n = len(api.calls)
    s2 = PL.run(W, ["I"], limit=40, mt_kind="fake", client=api)       # 이어하기: 새 호출이 없어야 한다
    assert len(api.calls) == n and s2 == s


def test_no_triage_retranslates_every_flag_and_reverts_when_still_flagged(tmp_path):
    W = _work(tmp_path)
    s = PL.run(W, ["I"], limit=40, mt_kind="fake", client=PL.FakeAPI(), use_triage=False)
    assert s["selected"] == 8 and s["status"] == {"처음 번역": 100, "채택": 4, "되돌림": 4}     # 'never'가 든 문장은 재검증에서도 짚인다
    rev = [r for r in PL.jl(W / "out/6_final.jsonl") if r["status"] == "되돌림"]
    assert all(r["mt"].startswith("번역:") and "재검증에서도 짚임" in r["why"] for r in rev)
    text = (W / "out/7_정해야_할_것.md").read_text(encoding="utf-8")
    assert all(r["id"] in text for r in rev)


def test_code_checks():
    en = "“Yes,” he said."
    assert PL.code_checks(en, "“네,” 그가 말했다.", "“그래요,” 그가 말했다.", []) == []
    assert PL.code_checks(en, "“네,” 그가 말했다.", "네, 그가 말했다.", [])[0].startswith("따옴표가 줄어듦")
    assert PL.code_checks("He left.", "그는 떠났다.", "그가 떠났다.", []) == []          # 원문에 따옴표가 없으면 보지 않는다
    terms = [("old sport", "친구")]
    assert PL.code_checks("Hello, old sport.", "안녕, 친구.", "안녕, 형씨.", terms) == ["정한 번역어 '친구'(old sport)가 빠짐"]
    assert PL.code_checks("Hello, old sport.", "안녕하세요.", "안녕.", terms) == []      # 기존 번역에도 없던 것은 따지지 않는다
    assert PL.code_checks("Hi.", "안녕.", " ", []) == ["번역이 비어 있음"]


def test_prompts_keep_the_tested_translation_prompt_and_add_quote_rule():
    pol = PL.P.POLICY.strip()
    assert PL.translate_system(pol) == PL.P.system_text(PL.gt, "policy_next5")
    assert PL.translate_system("") == PL.gt.SYSTEM + PL.gt.FORMAT
    assert PL.KEEP_QUOTES in PL.retrans_system(pol) and PL.R.REVISE["reason"] in PL.retrans_system(pol)


def test_stages_reproduce_recorded_gatsby_results():
    """기록된 번역(11/28, 방침+뒤 문맥)을 넣으면 검증 문항·짚인 문장·선별 입력이 기록과 같아야 한다(1·3장)."""
    rows = PL.G.read_jsonl(D / "sentences.jsonl")
    allb, idx = PL.gt.blocks(rows, {"I", "III"})
    mt = {r["id"]: r["mt"] for r in PL.jl(D / "mt/policy_policy_next5.jsonl")}
    table = PL.sentence_table(allb, idx, mt)
    assert len(table) == 638
    conf = {"자료명": "The Great Gatsby", "저자·기관": "F. Scott Fitzgerald", "장르": "출판 콘텐츠",
            "출처": "Project Gutenberg #64317 (1925, 퍼블릭 도메인)", "목적": "책의 내용과 서술의 기능을 이해", "매체": "출판물 본문"}
    pol = (D / "profile/gatsby_policy_for_engine_v0.md").read_text(encoding="utf-8").strip()
    items = {it["item_id"]: it for it in PL.V.build_items(table, conf, pol, 5)}
    ref = [r for r in PL.jl(D / "eval/pipe_policy_next5__target603_prev5next5_policysys.jsonl") if r["book_sentence_id"] in items]
    fields = ("doc_info", "brief", "src_paragraph", "tgt_paragraph", "src", "tgt", "system_extra")
    assert len(ref) == 300 and all(items[r["book_sentence_id"]].get(f) == r.get(f) for r in ref for f in fields)

    # 짚인 문장: 기록된 엔진 결과를 넣으면 기록된 목록과 같다
    from bridgecore.runner import latest_records
    ref_items = PL.jl(D / "eval/pipe_policy_next5__target603_prev5next5.jsonl")
    sid = {r["item_id"]: r["book_sentence_id"] for r in ref_items}
    flags, noj = PL.flags_from(ref_items, latest_records(ROOT / "runs/gatsby_pipe_policy_next5_603_prev5next5"))
    want = {r["id"]: r for r in PL.jl(D / "retrans/flags_pipe_policy_next5.jsonl")}
    got = {sid[f["item_id"]]: f for f in flags}
    assert set(got) == set(want) and all(got[i]["flags"] == want[i]["flags"] and got[i]["errors"] == want[i]["errors"] for i in want)

    # 선별 입력: 12/9 실행 때 보낸 글과 같다
    sent = {}
    for run in ("triage_v0_seen", "triage_v0_unseen"):
        for r in PL.jl(ROOT / "runs" / run / "requests.jsonl"):
            sent[r["id"]] = r["request"]["messages"][0]["content"]
    pos = {r["id"]: n for n, r in enumerate(table)}

    def near(i, lo, hi):
        return [{"en": table[k]["src"], "mt": table[k]["tgt"]} for k in range(pos[i] + lo, pos[i] + hi)
                if 0 <= k < len(table) and k != pos[i] and table[k]["chapter"] == table[pos[i]]["chapter"]]
    mine = {i: PL.triage.render_item(want[i], near(i, -5, 0), near(i, 1, 6)) for i in want if i in pos and i in sent}
    assert len(mine) >= 60 and all(mine[i] == sent[i] for i in mine)


def test_prepare_drafts_policy_only_when_missing(tmp_path):
    W = _work(tmp_path)
    for f in ("policy_translate.txt", "policy_engine.md", "triage/book_intro.txt", "triage/people.txt"):
        (W / f).unlink()
    (W / "decide.md").write_text("사람이 이미 정한 내용\n", encoding="utf-8")
    api = PL.FakeAPI()
    PL.run(W, ["I"], limit=5, mt_kind="fake", client=api, stop_after="prepare")
    assert [c for c in api.calls if c[0] == "prepare"] == [("prepare", "")]
    pol = (W / "policy_translate.txt").read_text(encoding="utf-8")
    assert "고유명사 표기: Gatsby 개츠비." in pol and "닉 → 톰: 반말" in pol and 'old sport는 언제나 "친구"로' in pol
    assert (W / "terms.tsv").read_text(encoding="utf-8").splitlines()[1:] == ["Gatsby\t개츠비", "old sport\t친구"]
    assert (W / "decide.md").read_text(encoding="utf-8") == "사람이 이미 정한 내용\n"          # 있던 파일은 그대로
    assert "닉: 이야기를 들려주는 사람" in (W / "triage/people.txt").read_text(encoding="utf-8")
    PL.run(W, ["I"], limit=5, mt_kind="fake", client=api, stop_after="prepare")                # 방침이 있으면 다시 부르지 않는다
    assert len([c for c in api.calls if c[0] == "prepare"]) == 1


def test_generic_system_for_other_books_and_gatsby_unchanged():
    other = {"conf": {"자료명": "Some Book", "저자·기관": "A. Writer"}}
    t = PL.translate_system("9. 서술: '-다'체", other)
    assert "A. Writer의 『Some Book』" in t and "Gatsby" not in t and t.endswith(PL.gt.FORMAT) and "9. 서술" in t
    assert PL.translate_system("", {"base_prompt": "gatsby"}) == PL.gt.SYSTEM + PL.gt.FORMAT


def test_edit_stage_changes_some_and_reverts_when_worse(tmp_path):
    W = _work(tmp_path)
    s = PL.run(W, ["I"], limit=60, mt_kind="fake", client=PL.FakeAPI(), edit=True)
    fin = PL.jl(W / "out/6_final.jsonl")
    kept = [r for r in fin if r["edit"] == "채택"]
    rev = [r for r in fin if r["edit"] == "되돌림"]
    same = [r for r in fin if r["edit"] == ""]
    assert kept and rev and same and s["edit"] == {"채택": len(kept), "되돌림": len(rev)}
    assert all(r["mt"].startswith("편집:") for r in kept) and not any(r["mt"].startswith("편집:") for r in rev + same)
    assert all(int(r["id"][-1]) % 2 == 0 for r in same)                 # 가짜 편집은 짝수 번호를 그대로 둔다
    # 가짜 엔진은 always가 든 편집문을 새로 짚는다. 채택된 재번역을 다듬은 문장도 다시 짚여, 재번역 상태로 되돌아간다.
    assert all("always" in r["en"] or r["status"] == "채택" for r in rev)
    assert all(r["mt"].startswith("재번역:") for r in rev if r["status"] == "채택") and all("재검증에서 짚임" in r["edit_why"] for r in rev)
    text = (W / "out/7_정해야_할_것.md").read_text(encoding="utf-8")
    assert "다듬었지만 되돌린 문장" in text and all(r["id"] in text for r in rev)


def test_edit_input_has_no_source_text():
    rows = PL.G.read_jsonl(D / "sentences.jsonl")
    allb, idx = PL.gt.blocks(rows, {"I"})
    k = idx[3]
    cur = {s["id"]: "번역 " + s["id"] for b in allb for s in b["sents"] if s["translate"]}
    sents, text = PL.edit_user_text(allb, k, cur, 5)
    assert sents and all(s["en"] not in text for s in sents) and all(s["id"] + "\t번역 " + s["id"] in text for s in sents)


def _draft(names, speech, catch=(), intro="소개"):
    return {"book_intro": intro, "narration": "서술", "address": [], "relations": [], "people": [], "decide": [],
            "names": [{"src": a, "ko": b} for a, b in names], "era_words": [],
            "catchphrases": [{"who": "개츠비", "src": a, "ko": b} for a, b in catch],
            "speech": [{"speaker": a, "to": b, "speaker_src": c, "to_src": d, "level": e, "note": ""} for a, b, c, d, e in speech]}


def test_merge_drafts_majority_split_single():
    d1 = _draft([("Nick", "닉"), ("Michaelis", "미컬리스")], [("닉", "데이지", "Nick", "Daisy", "반말"), ("닉", "톰", "Tom", "Tom", "반말")],   # 영어 이름을 잘못 적은 항목
                [("old sport", "이보게"), ("I'm p-paralyzed", "마비됐어")], intro="첫째")
    d2 = _draft([("Nick", "닉"), ("Michaelis", "미카엘리스"), ("the Owl Eyes", "올빼미 눈")],
                [("닉 캐러웨이", "데이지", "nick", "Daisy", "-요"), ("닉", "톰", "Nick", "Tom", "반말")], [("old sport", "친구")], intro="둘째")
    d3 = _draft([("Nick", "닉"), ("Michaelis", "미카엘리스"), ("Owl Eyes", "부엉이 눈")],
                [("닉", "데이지", "Nick", "Daisy", "-요"), ("닉", "톰", "Nick", "Tom", "반말"), ("톰", "윌슨", "Tom", "Wilson", "반말")],
                [("old sport", "형씨")], intro="셋째")
    out, rep = PL.merge_drafts([d1, d2, d3])
    names = {x["src"]: x["ko"] for x in out["names"]}
    assert names["Nick"] == "닉" and names["Michaelis"] == "미카엘리스"                    # 2:1 다수결
    sp = {(x["speaker_src"].lower(), x["to_src"]): x["level"] for x in out["speech"]}
    assert sp[("nick", "Daisy")] == "-요" and sp[("nick", "Tom")] == "반말" and sp[("tom", "Wilson")] == "반말"   # 한 번만 나온 말투도 넣는다
    assert rep["base_run"] in (2, 3) and out["book_intro"] in ("둘째", "셋째")              # 다수결과 가장 많이 일치한 초안의 글
    assert [x["src"] for x in out["catchphrases"]] == ["old sport"]                       # 한 번만 나온 말버릇은 뺀다
    st = {r["item"]: r["status"] for k in rep["items"] for r in rep["items"][k]}
    assert st["old sport"] == "split" and st["닉 → 톰"] == "unanimous" and st["톰 → 윌슨"] == "single"
    assert PL._norm("Mr. McKee") == PL._norm("McKee") == "mckee"                          # 경칭만 다른 것은 같은 항목
    owl = [r for r in rep["items"]["names"] if "Owl" in r["item"]][0]
    assert owl["status"] == "split" and owl["listed"] == 2                                # 'the'를 떼고 같은 항목으로 센다
    items = [x["item"] for x in out["review"]]                                            # 사람이 볼 것: 갈린 말투와 말버릇
    assert any("닉" in i and "데이지" in i for i in items) and any("old sport" in i for i in items) and not any("톰" in i for i in items)
    assert not any("이름" in i for i in items) and out["decide"] == []
    assert [x["options"] for x in out["review"] if "old sport" in x["item"]] == ["이보게 / 친구 / 형씨"]
    assert sorted(x["item"] for x in out["auto_voted"]) == ["이름 표기: Michaelis", "이름 표기: the Owl Eyes"]   # 표기는 다수결로 자동
    md = PL.render_decide(out)
    assert md.index("사람이 볼 항목") < md.index("말투: 닉") < md.index("초안이 스스로 올린") < md.index("이름 표기: Michaelis")


def test_prepare_runs_three_calls_then_merges(tmp_path):
    W = _work(tmp_path)
    for f in ("policy_translate.txt", "policy_engine.md"):
        (W / f).unlink()
    api = PL.FakeAPI()
    PL.run(W, ["I"], limit=5, mt_kind="fake", client=api, stop_after="prepare", prepare_runs=3)
    assert len([c for c in api.calls if c[0] == "prepare"]) == 3
    v = json.loads((W / "out/0_prepare_votes.json").read_text(encoding="utf-8"))
    assert v["n_runs"] == 3 and v["counts"]["speech"] == {"unanimous": 1}
    assert "닉 → 톰: 반말" in (W / "policy_translate.txt").read_text(encoding="utf-8")
    assert all((W / f"out/0_prepare_run{i}.json").exists() for i in (1, 2, 3))


def test_hold_for_review_stops_before_translation_once(tmp_path):
    W = _work(tmp_path)
    for f in ("policy_translate.txt", "policy_engine.md"):
        (W / f).unlink()
    api = PL.FakeAPI()
    assert PL.run(W, ["I"], limit=3, mt_kind="fake", client=api, hold_for_review=True) == {}
    assert not (W / "out/1_translation.jsonl").exists()                                   # 말버릇(old sport)이 있어 번역 전에 멈춤
    assert "말버릇: 개츠비의 old sport" in (W / "decide.md").read_text(encoding="utf-8")
    PL.run(W, ["I"], limit=3, mt_kind="fake", client=api, hold_for_review=True, stop_after="translate")
    assert (W / "out/1_translation.jsonl").exists()                                       # 방침이 생긴 뒤에는 멈추지 않고 진행


def test_gatsby_policy_v1_only_changes_the_decided_lines(tmp_path):
    PL.init_gatsby(tmp_path / "v0"); PL.init_gatsby(tmp_path / "v1", "v1")
    for f in ("policy_translate.txt", "policy_engine.md"):
        a = (tmp_path / "v0" / f).read_text(encoding="utf-8").splitlines()
        b = (tmp_path / "v1" / f).read_text(encoding="utf-8").splitlines()
        diff = [(x, y) for x, y in zip(a, b) if x != y]
        assert len(a) == len(b) and len(diff) == 2
        assert "닉: 톰·데이지에게는 반말" in diff[0][1] and "머틀: 캐서린에게 반말, 톰·윌슨과" in diff[1][1]
    pol = (tmp_path / "v1/policy_translate.txt").read_text(encoding="utf-8")
    assert 'old sport는 언제나 "친구"' in pol and "부엉이 눈" in pol


def test_human_check_columns_survive_a_rerun(tmp_path):
    from openpyxl import load_workbook
    W = _work(tmp_path)
    api = PL.FakeAPI()
    PL.run(W, ["I"], limit=40, mt_kind="fake", client=api)
    x = W / "out/7_번역본.xlsx"
    wb = load_workbook(x); ws = wb["번역본"]
    assert [c.value for c in ws[1]][-3:] == PL.HUMAN_COLS and all(ws.cell(2, c).value is None for c in (10, 11, 12))
    cov = {r[0]: r[1] for r in wb["확인 범위"].iter_rows(values_only=True)}
    assert cov["문장 수"] == 108 and cov["사람이 확인한 문장 — BridgeCore"].startswith("=COUNTA(번역본!$J$2:$J$109)")
    ws["J2"], ws["K3"], ws["L3"] = "확인함", "수정함", "호칭 고침"
    ws["J4"], ws["D4"] = "확인함", "사람이 본 뒤에 달라진 번역"            # 번역이 달라진 문장의 확인은 버려야 한다
    wb.save(x)
    s = PL.run(W, ["I"], limit=40, mt_kind="fake", client=api)
    ws = load_workbook(x)["번역본"]
    assert ws["J2"].value == "확인함" and ws["K3"].value == "수정함" and ws["L3"].value == "호칭 고침" and ws["J4"].value is None
    assert s["human_check"]["carried_over"] == 2
