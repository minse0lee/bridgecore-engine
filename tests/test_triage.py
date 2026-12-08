"""선별 단계(bridgecore.triage): 사양 읽기, 입력 글자, 출력 해석."""
import json

from bridgecore import triage

REC = {"id": "S1", "en": "He left at nine.", "mt": "그는 열 시에 떠났다.",
       "errors": [{"src_span": "at nine", "tgt_span": "열 시에", "description": "시각이 다름"}],
       "flags": [{"axis": "Semantic", "severity": "major", "reason": "시각"}]}


def test_spec_v0_loads_and_fills():
    spec = triage.load_spec("v0")
    text = triage.system_text(spec, "책 소개", "- 인물")
    assert "책 소개" in text and "- 인물" in text and "{book_intro}" not in text
    assert spec["schema"]["properties"]["decision"]["enum"] == ["고침", "유지"]
    assert triage.fingerprint(spec, "a", "b") != triage.fingerprint(spec, "a", "c")


def test_render_item_source_only_and_with_translations():
    prev, nxt = [{"en": "P1.", "mt": "앞1."}], [{"en": "N1.", "mt": "뒤1."}]
    plain = triage.render_item(REC, prev, nxt)
    assert plain.splitlines()[0] == "#S1" and "↳" not in plain
    assert "  · at nine → 열 시에: 시각이 다름" in plain
    both = triage.render_item(REC, prev, nxt, with_translations=True)
    assert "    ↳ 앞1." in both and "[앞 문맥(원문과 번역)]" in both


def test_flag_lines_fall_back_to_axis_reasons():
    rec = {**REC, "errors": []}
    assert triage.flag_lines(rec) == ["· [Semantic] 시각"]


def test_parse_output_and_is_fix():
    spec = triage.load_spec("v0")
    out, errs = triage.parse_output(spec, json.dumps({"decision": "고침", "reason": "시각"}, ensure_ascii=False))
    assert not errs and triage.is_fix(spec, out) is True
    out, errs = triage.parse_output(spec, json.dumps({"decision": "유지", "reason": "x"}, ensure_ascii=False))
    assert triage.is_fix(spec, out) is False
    out, errs = triage.parse_output(spec, '{"decision": "몰라", "reason": "x"}')
    assert errs
    out, errs = triage.parse_output(spec, "not json")
    assert out is None and errs and triage.is_fix(spec, out) is None


def test_build_request_shape():
    spec = triage.load_spec("v0")
    req = triage.build_request(spec, "소개", "- 인물", "문항", "claude-sonnet-5-5")
    assert req["output_config"]["format"]["schema"] == spec["schema"] and req["output_config"]["effort"] == "medium"
    assert req["messages"][0]["content"] == "문항"
