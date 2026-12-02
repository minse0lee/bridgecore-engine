"""모델이 인용한 구간(src_span·tgt_span)이 실제 원문·번역문에 있는 글자인지 본다. API를 부르지 않는다.

형식 검사(schema.validate)는 칸이 채워졌는지만 본다. 이 검사는 한 걸음 더 나가, 오류 목록의 인용 구간이
문항의 원문(평가 대상 문장 또는 문단)과 번역문에 그대로 나오는지 확인한다. 모델이 없는 구절을 지어내 인용한 경우를 잡기 위함.
- 따옴표 모양(’ ‘ “ ”)과 공백 차이는 무시한다.
- 모델은 떨어진 구간을 "…"로 이어 적기도 하므로, "…"·"..."로 나눈 조각이 각각 있는지 본다.
- 경고로만 쓴다(재호출 사유로 삼지 않는다). 재호출 사유로 올릴지는 빈도를 본 뒤 정한다.
"""
import re
import unicodedata

_QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', " ": " ", "—": "—"})


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s or "").translate(_QUOTES)).strip()


def _parts(span: str) -> list[str]:
    return [p for p in (x.strip(" \"'") for x in re.split(r"…|\.\.\.", _norm(span))) if len(p) >= 2]


# 지침이 정한 표기: 번역에 대응하는 구간이 없을 때(누락) 모델은 구간 대신 이렇게 적는다
_NO_SPAN = re.compile(r"대응 구간 없음|^\(?누락\)?$|^없음$")


def missing_parts(span: str, *texts: str) -> list[str]:
    """span을 조각으로 나눠, texts 어디에도 없는 조각을 돌려준다."""
    if _NO_SPAN.search(_norm(span)):
        return []
    hay = " \n ".join(_norm(t) for t in texts if t)
    return [p for p in _parts(span) if p not in hay]


def span_problems(out: dict | None, item: dict) -> list[str]:
    """엔진 출력 한 건에 대한 경고 목록. 인용 구간이 문항에 없으면 적는다."""
    probs = []
    for e in (out or {}).get("errors") or []:
        eid = e.get("id", "?")
        for key, label, texts in (("src_span", "원문", (item.get("src"), item.get("src_paragraph"))),
                                  ("tgt_span", "번역문", (item.get("tgt"), item.get("tgt_paragraph")))):
            span = e.get(key)
            if not span or not isinstance(span, str):
                continue
            miss = missing_parts(span, *texts)
            if miss:
                probs.append(f"{eid}: 인용한 {label} 구간이 {label}에 없음: {miss[0]!r}")
    return probs
