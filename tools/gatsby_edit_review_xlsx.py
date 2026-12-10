"""한국어 편집 단계 확인 폼(12/11 GPU 실행, 1장): 편집 전과 후를 가린 채 사람이 고른다.

    python tools/gatsby_edit_review_xlsx.py <폼.xlsx> <정답키.xlsx>

대상: 편집이 실제로 바꾼 74문장 가운데, 재확인에서 '없음→minor'로 짚여 되돌린 12문장 전부 + 채택된 54문장에서 무작위 28문장 = 40문장.
(판정을 못 받아 되돌린 5문장, 따옴표 점검으로 되돌린 2문장, minor→major 1문장은 넣지 않음.)
형식은 재번역 확인 폼과 같다(앞뒤 5문장 원문, 인물 관계). 평가자는 어느 쪽이 편집 후인지, 채택됐는지 모른다.
"""
import json, random, sys
from collections import Counter
from pathlib import Path
from openpyxl import Workbook
from openpyxl.worksheet.datavalidation import DataValidation
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from gatsby_retrans_review2_xlsx import BOLD, D, FILL, N_NEXT, N_PREV, PEOPLE, style  # noqa: E402
ROOT = Path(__file__).resolve().parents[1]; RUN = ROOT / "runs/gpu_day_2026-12-11/work_a/out"
SEED, N_ACC = 20261211, 28
jl = lambda p: [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]

def main(out_form, out_key):
    fin = {r["id"]: r for r in jl(RUN / "6_final.jsonl")}; ed = {r["id"]: r for r in jl(RUN / "5_edit.jsonl")}
    flagged = {r["id"] for r in jl(RUN / "2_flags.jsonl")}
    body = [s for s in jl(D + "sentences.jsonl") if s["kind"] == "body" and s.get("translate")]; pos = {s["id"]: n for n, s in enumerate(body)}
    acc = sorted(i for i, r in fin.items() if r["edit"] == "채택")
    rev = sorted(i for i, r in fin.items() if r["edit"] == "되돌림" and r["edit_why"].startswith("재검증에서 짚임(없음"))
    rnd = random.Random(SEED); pick = rev + sorted(rnd.sample(acc, N_ACC)); rnd.shuffle(pick)
    def ctx(i, lo, hi):
        ch = body[pos[i]]["chapter"]
        return "\n".join(body[k]["en"] for k in range(pos[i] + lo, pos[i] + hi) if 0 <= k < len(body) and k != pos[i] and body[k]["chapter"] == ch)
    form, key = [], []
    for n, i in enumerate(pick, 1):
        swap = rnd.random() < 0.5                      # True면 A가 편집 후
        before, after = ed[i]["mt_prev"], ed[i]["mt"]; assert before != after
        a, b = (after, before) if swap else (before, after)
        form.append([n, ctx(i, -N_PREV, 0), ed[i]["en"], a, b, ctx(i, 1, N_NEXT + 1), None, None])
        key.append([n, i, "후" if swap else "전", "전" if swap else "후", fin[i]["edit"], fin[i]["edit_why"], "짚였음" if i in flagged else "", fin[i]["status"]])
    N = len(pick)
    wb = Workbook(); ws = wb.active; ws.title = "안내"
    for t in [f"위대한 개츠비 번역 비교 ({N}문장)", "", "하실 일",
              "· '확인' 시트의 문장마다 번역 A와 번역 B 중 더 나은 쪽을 노란 칸에서 골라 주세요(A / B / 비슷함).",
              '· 원문의 뜻을 제대로 옮겼는지와 한국어 문장으로 자연스러운지를 함께 봐 주세요. 어느 쪽이 나은지 분명하지 않으면 "비슷함"을 고르시면 됩니다.',
              "· 이번에는 두 번역의 차이가 지난번보다 작습니다. 조사 하나, 낱말 하나만 다른 문장도 있습니다.",
              "· 앞 문맥과 뒤 문맥은 판단을 돕기 위한 원문입니다. 등장인물 사이의 관계는 '인물 관계' 시트에 간단히 적어 두었습니다.",
              "· A와 B의 순서는 문장마다 무작위로 섞여 있습니다.",
              "· 고르신 이유나 둘 다 어색한 점이 있으면 메모 칸에 적어 주세요(선택).", "",
              "걸린 시간 (아래 노란 칸에 적어 주세요)", "시작한 시각", "끝낸 시각", "쉬는 시간을 뺀 실제 작업 시간(분)", "",
              "적는 예", '· 더 나은 쪽: B   · 메모: A는 "~" 부분이 원문과 뜻이 다름']:
        ws.append([t])
    style(ws, [70, 24], head_rows=(1, 3, 11, 16))
    for r in (12, 13, 14): ws.cell(r, 2).fill = FILL
    ws2 = wb.create_sheet("확인"); ws2.append(["번호", "앞 문맥 (원문)", "원문", "번역 A", "번역 B", "뒤 문맥 (원문)", "더 나은 쪽 (A / B / 비슷함)", "메모"])
    for r in form: ws2.append(r)
    style(ws2, [6, 50, 42, 42, 42, 40, 16, 30]); ws2.freeze_panes = "A2"
    dv = DataValidation(type="list", formula1='"A,B,비슷함"', allow_blank=True); ws2.add_data_validation(dv); dv.add(f"G2:G{N + 1}")
    for r in range(2, N + 2): ws2.cell(r, 7).fill = FILL; ws2.cell(r, 3).font = BOLD
    ws3 = wb.create_sheet("인물 관계"); ws3.append(["인물", "관계"])
    for p in PEOPLE: ws3.append(list(p))
    style(ws3, [26, 70]); wb.save(out_form)
    kb = Workbook(); k1 = kb.active; k1.title = "정답 키"
    k1.append(["번호", "문장 id", "A는", "B는", "파이프라인 처리", "되돌린 이유", "처음에 엔진이", "재번역 단계"])
    for r in key: k1.append(r)
    style(k1, [6, 10, 8, 8, 14, 30, 14, 12]); k1.freeze_panes = "A2"
    k2 = kb.create_sheet("설명")
    for t in ["이 파일은 평가자에게 보내지 않습니다. 평가가 끝난 뒤 대조할 때만 씁니다.",
              f"· 대상: 12/11 GPU 실행(1장 310문장)에서 한국어 편집이 실제로 바꾼 74문장 중 {N}문장. '전' = 편집 전(재번역·최종 확인까지 끝난 번역), '후' = 편집 후.",
              f"· 채택된 54문장에서 무작위 {N_ACC}문장(seed {SEED}) + 재확인에서 새로 짚여 되돌린 {len(rev)}문장 전부.",
              "· 볼 것 ①: 채택된 문장에서 사람이 '후'를 고르는 비율(편집이 실제로 나아지게 하는가). 차이가 작아 '비슷함'이 많을 수 있음.",
              "· 볼 것 ②: 되돌린 문장에서 사람이 '전'을 고르는 비율(재확인으로 되돌린 것이 옳았는가).",
              "· 돌리기 전에 정한 합격선은 없음(탐색)."]:
        k2.append([t])
    style(k2, [120], head_rows=()); kb.save(out_key)
    print(f"편집으로 바뀐 문장 {sum(1 for r in fin.values() if r['edit'])} · 채택 {len(acc)} · 재확인으로 되돌림 {len(rev)} · 폼 {N} · A가 편집 후인 줄 {sum(r[2] == '후' for r in key)} · 폼 안 {dict(Counter(r[4] for r in key))}")

if __name__ == "__main__":
    main(*sys.argv[1:3])
