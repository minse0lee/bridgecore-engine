"""선별 단계: 검증엔진이 짚은 문장을 다시 번역시킬지 정한다(재번역 전에 실행).

검증(6축 판정) 뒤, 재번역 앞에 놓는 단계다. 문장마다 원문·앞뒤 문맥·번역·엔진의 지적을 주고
정해진 JSON으로 처리를 받는다. 판정 기준(지침)과 출력 형식은 "사양(spec)" 폴더에서 읽는다.

    사양 폴더
      system.txt    지침. {book_intro} {people} 자리는 책마다 채운다
      schema.json   출력 JSON 스키마(구조화 출력)
      spec.json     {"name": ..., "decision_key": ..., "fix_values": [...], "with_translations": bool}

저장소의 사양은 bridgecore/triage_specs/v0 하나다(2026-12-03 선별 시험의 기준 그대로).
다른 사양은 저장소 밖 폴더를 --spec 으로 준다.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

SPEC_ROOT = Path(__file__).parent / "triage_specs"


def load_spec(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        p = SPEC_ROOT / str(path)
    spec = json.loads((p / "spec.json").read_text(encoding="utf-8"))
    spec["system"] = (p / "system.txt").read_text(encoding="utf-8")
    spec["schema"] = json.loads((p / "schema.json").read_text(encoding="utf-8"))
    spec["path"] = str(p)
    return spec


def system_text(spec: dict, book_intro: str, people: str) -> str:
    return spec["system"].replace("{book_intro}", book_intro.strip()).replace("{people}", people.rstrip())


def fingerprint(spec: dict, book_intro: str, people: str) -> str:
    blob = json.dumps([system_text(spec, book_intro, people), spec["schema"],
                       bool(spec.get("with_translations"))], ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:12]


def flag_lines(rec: dict) -> list[str]:
    """엔진의 지적을 한 줄씩. 오류 항목(구간과 설명)이 있으면 그것을, 없으면 축별 이유를 쓴다."""
    if rec.get("errors"):
        return [f"· {e.get('src_span', '')} → {e.get('tgt_span', '')}: {e.get('description', '')}" for e in rec["errors"]]
    return [f"· [{f.get('axis')}] {f.get('reason', '')}" for f in rec.get("flags", [])]


def render_item(rec: dict, prev: list[dict], nxt: list[dict], with_translations: bool = False) -> str:
    """rec: {id, en, mt, errors/flags}. prev/nxt: 같은 장의 앞뒤 문장 [{en, mt?}].
    with_translations=False면 2026-12-03 시험 입력과 같은 글자다(문맥은 원문만)."""
    def ctx(rows: list[dict]) -> list[str]:
        out = []
        for s in rows:
            out.append("  " + s["en"])
            if with_translations and s.get("mt"):
                out.append("    ↳ " + s["mt"])
        return out
    head = "원문과 번역" if with_translations else "원문"
    lines = [f"#{rec['id']}", f"[앞 문맥({head})]", *ctx(prev), "[원문]", "  " + rec["en"],
             f"[뒤 문맥({head})]", *ctx(nxt), "[번역]", "  " + rec["mt"], "[검증엔진의 지적]",
             *("  " + ln for ln in flag_lines(rec))]
    return "\n".join(lines)


def build_request(spec: dict, book_intro: str, people: str, item_text: str, model: str,
                  max_tokens: int = 8000, effort: str | None = "medium") -> dict:
    oc: dict = {"format": {"type": "json_schema", "schema": spec["schema"]}}
    if effort:
        oc["effort"] = effort
    return {"model": model, "max_tokens": max_tokens, "system": system_text(spec, book_intro, people),
            "messages": [{"role": "user", "content": item_text}], "output_config": oc}


def parse_output(spec: dict, text: str) -> tuple[dict | None, list[str]]:
    """구조화 출력 텍스트 → (dict, 오류 목록). 스키마의 필수 키와 결정값만 확인한다."""
    try:
        out = json.loads(text)
    except json.JSONDecodeError as e:
        return None, [f"JSON 파싱 실패: {e}"]
    errs = [f"필수 키 없음: {k}" for k in spec["schema"].get("required", []) if k not in out]
    key = spec["decision_key"]
    allowed = spec["schema"]["properties"][key].get("enum")
    if key in out and allowed and out[key] not in allowed:
        errs.append(f"{key} 값이 허용 범위 밖: {out[key]}")
    return out, errs


def is_fix(spec: dict, out: dict | None) -> bool | None:
    """다시 번역시키는 결정인가. 출력이 없으면 None."""
    if not out or spec["decision_key"] not in out:
        return None
    return out[spec["decision_key"]] in spec["fix_values"]


def run_items(client, spec: dict, book_intro: str, people: str, texts: dict[str, str], model: str,
              out_dir: Path, workers: int = 4, log=print, extra_meta: dict | None = None) -> dict[str, dict]:
    """문장 id → 입력 글(render_item 결과)을 받아 문장마다 호출한다. 결과는 out_dir/outputs.jsonl에 쌓고,
    오류 없이 판정된 문장은 다시 부르지 않는다. 돌려주는 값: id → 기록(output, fix, errors, usage)."""
    import time
    from concurrent.futures import ThreadPoolExecutor

    from .runner import USAGE_KEYS, _dump, _get

    out_dir = Path(out_dir)
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    fp = fingerprint(spec, book_intro, people)
    mp = out_dir / "meta.json"
    if mp.exists() and json.loads(mp.read_text(encoding="utf-8")).get("fingerprint") != fp:
        raise SystemExit(f"같은 폴더에 다른 사양의 결과가 있습니다: {out_dir}")
    mp.write_text(json.dumps({"spec": spec["name"], "fingerprint": fp, "model": model, "n": len(texts), "effort": "medium",
                              **(extra_meta or {})},
                             ensure_ascii=False, indent=1), encoding="utf-8")
    reqs = {i: build_request(spec, book_intro, people, t, model) for i, t in texts.items()}
    with open(out_dir / "requests.jsonl", "w", encoding="utf-8") as f:
        for i in texts:
            f.write(json.dumps({"id": i, "request": reqs[i]}, ensure_ascii=False) + "\n")
    op, done = out_dir / "outputs.jsonl", {}
    if op.exists():
        for line in open(op, encoding="utf-8"):
            r = json.loads(line)
            if r.get("output") and not r.get("errors") and r["id"] in texts:
                done[r["id"]] = r
    todo = [i for i in texts if i not in done]
    if client is None:                      # 요청만 만든다
        return done

    def one(i):
        t0 = time.time()
        try:
            resp = client.messages.create(**reqs[i])
        except Exception as e:
            return {"id": i, "output": None, "fix": None, "errors": [f"API 오류 {e.__class__.__name__}: {e}"], "usage": None}
        (out_dir / "raw" / f"{i}.json").write_text(_dump(resp), encoding="utf-8")
        parts = [_get(b, "text") or "" for b in (_get(resp, "content") or []) if _get(b, "type") == "text"]
        output, errs = parse_output(spec, "".join(parts)) if parts else (None, ["text 블록 없음"])
        if _get(resp, "stop_reason") == "max_tokens":
            errs.append("max_tokens에서 잘림")
        u = _get(resp, "usage")
        usage = {k: (_get(u, k) or 0) for k in USAGE_KEYS} if u is not None else None
        return {"id": i, "model": _get(resp, "model"), "output": output, "fix": is_fix(spec, output),
                "errors": errs, "usage": usage, "seconds": round(time.time() - t0, 1)}

    with ThreadPoolExecutor(max(1, workers)) as ex, open(op, "a", encoding="utf-8") as f:
        for n, rec in enumerate(ex.map(one, todo), 1):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            u = rec.get("usage") or {}
            what = "오류 " + rec["errors"][0][:80] if rec["errors"] else (rec["output"] or {}).get(spec["decision_key"])
            log(f"[{n}/{len(todo)}] {rec['id']} {what} · in {u.get('input_tokens', 0)} out {u.get('output_tokens', 0)}")
            if not rec["errors"]:
                done[rec["id"]] = rec
    return done
