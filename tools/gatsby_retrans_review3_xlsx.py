"""재번역 전후 확인(3차): 선별 단계가 처음 보는 문장에서도 맞는지 본다. 2026-12-09.

    python tools/gatsby_retrans_review3_xlsx.py <폼.xlsx> <정답키.xlsx> [문장 수, 기본 40]

대상: 재번역으로 실제 바뀐 142문장 가운데 사람이 아직 안 본 62문장.
      선별 단계(사양 v0, 두 번 실행)가 한 번이라도 '고침'으로 본 문장 전부 + '유지' 문장에서 무작위로 채워 40문장.
평가자는 어느 문장이 '고침'인지, 어느 쪽이 재번역인지 모른다. 형식은 2차 폼과 같다(앞뒤 5문장 원문, 인물 관계).
정답 키는 폼과 다른 파일이고 평가자에게 보내지 않는다.
"""
import csv
import json
import random
import sys
from collections import Counter

from openpyxl import Workbook
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from gatsby_retrans_review2_xlsx import BOLD, D, FILL, KO, N_NEXT, N_PREV, PEOPLE, style  # noqa: E402

SEED3, N3 = 20261209, 40
RUNS = ("runs/triage_v0_unseen/outputs.jsonl", "runs/triage_v0_unseen_r2/outputs.jsonl")


def jl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8")]


def main(out_form, out_key, n=None):
    global N3
    N3 = int(n or N3)
    rev = {r["id"]: r for r in csv.DictReader(open(D + "retrans/review_claude_pipe_policy_next5.tsv", encoding="utf-8"), delimiter="\t")}
    re_ = {r["id"]: r for r in jl(D + "retrans/retrans_reason_pipe_policy_next5.jsonl")}
    seen = {r["id"] for r in jl(D + "retrans/human_check_80_2026-12-02.jsonl")}
    body = [s for s in jl(D + "sentences.jsonl") if s["kind"] == "body" and s.get("translate")]
    pos = {s["id"]: n for n, s in enumerate(body)}
    tri = [{r["id"]: r for r in jl(p) if r.get("output")} for p in RUNS]
    pool = sorted(i for i in re_ if re_[i]["changed"] and i not in seen)
    assert all(i in t for t in tri for i in pool), "선별 결과가 없는 문장이 있습니다"
    fix = [i for i in pool if any(t[i]["fix"] for t in tri)]
    keep = [i for i in pool if i not in set(fix)]
    rnd = random.Random(SEED3)
    pick = fix + sorted(rnd.sample(keep, N3 - len(fix)))
    rnd.shuffle(pick)                                   # 고침·유지가 섞이도록

    def ctx(i, lo, hi):
        ch = body[pos[i]]["chapter"]
        return "\n".join(body[k]["en"] for k in range(pos[i] + lo, pos[i] + hi)
                         if 0 <= k < len(body) and k != pos[i] and body[k]["chapter"] == ch)

    form, key = [], []
    for n, i in enumerate(pick, 1):
        swap = rnd.random() < 0.5                       # True면 A가 재번역 후
        a, b = (re_[i]["mt"], re_[i]["mt_prev"]) if swap else (re_[i]["mt_prev"], re_[i]["mt"])
        form.append([n, ctx(i, -N_PREV, 0), re_[i]["en"], a, b, ctx(i, 1, N_NEXT + 1), None, None])
        key.append([n, i, "후" if swap else "전", "전" if swap else "후",
                    *(t[i]["output"]["decision"] for t in tri), KO[rev[i]["retrans"]], KO[rev[i]["flag"]]])

    wb = Workbook(); ws = wb.active; ws.title = "안내"
    for t in [f"위대한 개츠비 번역 비교 ({N3}문장)", "",
              "하실 일", "· '확인' 시트의 문장마다 번역 A와 번역 B 중 더 나은 쪽을 노란 칸에서 골라 주세요(A / B / 비슷함).",
              '· 원문의 뜻을 제대로 옮겼는지와 한국어 문장으로 자연스러운지를 함께 봐 주세요. 어느 쪽이 나은지 분명하지 않으면 "비슷함"을 고르시면 됩니다.',
              "· 앞 문맥과 뒤 문맥은 판단을 돕기 위한 원문입니다. 등장인물 사이의 관계는 '인물 관계' 시트에 간단히 적어 두었습니다.",
              "· A와 B의 순서는 문장마다 무작위로 섞여 있습니다.",
              "· 고르신 이유나 둘 다 어색한 점이 있으면 메모 칸에 적어 주세요(선택).", "",
              "걸린 시간 (아래 노란 칸에 적어 주세요)", "시작한 시각", "끝낸 시각", "쉬는 시간을 뺀 실제 작업 시간(분)", "",
              "적는 예", '· 더 나은 쪽: B   · 메모: A는 "~" 부분이 원문과 뜻이 다름']:
        ws.append([t])
    style(ws, [70, 24], head_rows=(1, 3, 10, 15))
    for r in (11, 12, 13):
        ws.cell(r, 2).fill = FILL
    ws2 = wb.create_sheet("확인")
    ws2.append(["번호", "앞 문맥 (원문)", "원문", "번역 A", "번역 B", "뒤 문맥 (원문)", "더 나은 쪽 (A / B / 비슷함)", "메모"])
    for r in form:
        ws2.append(r)
    style(ws2, [6, 50, 42, 42, 42, 40, 16, 30])
    ws2.freeze_panes = "A2"
    dv = DataValidation(type="list", formula1='"A,B,비슷함"', allow_blank=True); ws2.add_data_validation(dv); dv.add(f"G2:G{N3 + 1}")
    for r in range(2, N3 + 2):
        ws2.cell(r, 7).fill = FILL
        ws2.cell(r, 3).font = BOLD
    ws3 = wb.create_sheet("인물 관계")
    ws3.append(["인물", "관계"])
    for p in PEOPLE:
        ws3.append(list(p))
    style(ws3, [26, 70])
    wb.save(out_form)

    kb = Workbook(); k1 = kb.active; k1.title = "정답 키"
    k1.append(["번호", "문장 id", "A는", "B는", "선별 1회차", "선별 2회차", "Claude 판정(재번역이, 11/28)", "엔진 지적은(11/28)"])
    for r in key:
        k1.append(r)
    style(k1, [6, 10, 8, 8, 12, 12, 24, 18]); k1.freeze_panes = "A2"
    k2 = kb.create_sheet("설명")
    for t in ["이 파일은 평가자에게 보내지 않습니다. 평가가 끝난 뒤 대조할 때만 씁니다.",
              f"· 대상: 재번역으로 실제 바뀐 142문장 가운데 1차·2차에서 사람이 본 80문장을 뺀 {len(pool)}문장.",
              f"· 선별 단계(사양 v0, 두 번 실행)가 한 번이라도 '고침'으로 본 {len(fix)}문장 전부와, '유지' {len(keep)}문장에서 무작위 {N3 - len(fix)}문장(seed {SEED3})을 섞었습니다.",
              "· 볼 것: '고침' 문장에서 사람이 재번역(= '후')을 고른 비율. 사람이 이미 본 80문장에서는 22문장 중 18문장이었습니다(기준을 그 결과를 본 뒤에 썼다는 한계가 있음).",
              "· '유지' 문장은 재번역과 기존이 반반일 것으로 예상합니다(80문장에서는 58문장 중 재번역 25, 기존 28, 비슷함 5).",
              "· 선별은 재번역 결과를 보지 않고 한 판정입니다. 'Claude 판정'과 '엔진 지적은'은 11/28에 재번역을 보고 붙인 참고 분류입니다."]:
        k2.append([t])
    style(k2, [120], head_rows=())
    kb.save(out_key)
    print(f"안 본 문장 {len(pool)} · 고침(한 번이라도) {len(fix)} · 유지 {len(keep)} · 폼 {len(pick)} · A가 재번역인 줄 {sum(r[2] == '후' for r in key)}")
    print("폼 안의 선별 1회차:", dict(Counter(r[4] for r in key)), "· 11/28 Claude 판정:", dict(Counter(r[6] for r in key)))
    return pick


if __name__ == "__main__":
    main(*sys.argv[1:4])
