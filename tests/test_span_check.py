from bridgecore.span_check import missing_parts, span_problems

ITEM = {"src": "She said, “I’m glad it’s a girl.”", "src_paragraph": "(앞 문장)\nHe paused.\n\n(평가 대상 문장이 속한 문단)\nShe said, “I’m glad it’s a girl.” And I hope she’ll be a fool.",
        "tgt": "그녀는 “딸이라서 기뻐요.”라고 말했다.", "tgt_paragraph": "그녀는 “딸이라서 기뻐요.”라고 말했다. 그리고 바보였으면 해요."}


def test_exact_and_quote_shapes():
    assert missing_parts("I'm glad it's a girl", ITEM["src"]) == []          # 곧은 따옴표로 인용해도 찾는다
    assert missing_parts('"딸이라서 기뻐요."', ITEM["tgt"]) == []


def test_ellipsis_joined_parts_and_paragraph():
    assert missing_parts("She said … a girl", ITEM["src"]) == []
    assert missing_parts("I hope she’ll be a fool", ITEM["src"], ITEM["src_paragraph"]) == []   # 문단에서 찾는다
    assert missing_parts("She said ... a boy", ITEM["src"]) == ["a boy"]


def test_no_span_marker_is_allowed():
    assert missing_parts("대응 구간 없음(누락)", ITEM["tgt"]) == []
    assert missing_parts("대응 구간 없음(첨가)", ITEM["src"]) == []


def test_span_problems_reports_fabricated_quote():
    out = {"errors": [{"id": "E001", "src_span": "I’m glad it’s a girl", "tgt_span": "아들이라서 기뻐요", "description": "x"},
                      {"id": "E002", "src_span": "a rather nice girl", "tgt_span": "대응 구간 없음(누락)", "description": "y"}]}
    probs = span_problems(out, ITEM)
    assert len(probs) == 2 and probs[0].startswith("E001: 인용한 번역문") and probs[1].startswith("E002: 인용한 원문")
    assert span_problems(None, ITEM) == [] and span_problems({"errors": []}, ITEM) == []
