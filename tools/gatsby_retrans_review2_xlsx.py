"""재번역 전후 추가 확인(2차): 1차 50문장에 없던 문장 가운데 Claude가 '나아짐'으로 본 것에서 30문장. 2026-12-02.

    python tools/gatsby_retrans_review2_xlsx.py <폼.xlsx> <정답키.xlsx>

1차(tools/gatsby_retrans_review_xlsx.py)와 다른 점
- 대상: "Claude '나아짐'만 교체" 규칙이 처음 보는 문장에서도 맞는지 보려는 것이라 '나아짐' 문장만 뽑는다(평가자는 이를 모른다).
- 문맥: 1차 평가자가 맥락이 부족하다고 해서 앞 5문장·뒤 5문장의 원문을 넣는다(같은 장 안에서). 번역은 넣지 않는다 — 넣으면 한쪽 번역에 유리해질 수 있다.
- 정답 키는 폼과 다른 파일로 만든다(폼에는 전후를 알 수 있는 내용을 넣지 않는다). 걸린 시간을 적는 칸을 둔다.
"""
import csv
import json
import random
import sys

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

D = 'data/book/gatsby/'
SEED1, N1 = 20261128, 50          # 1차 표본을 똑같이 다시 뽑아 제외한다
SEED2, N2 = 20261202, 30
N_PREV, N_NEXT = 5, 5          # 엔진에 준 문맥(앞 5·뒤 5문장)과 같은 범위
FONT, BOLD = Font(name='Arial', size=10), Font(name='Arial', size=10, bold=True)
HEAD = PatternFill('solid', start_color='D9E1F2'); FILL = PatternFill('solid', start_color='FFFF00')
WRAP = Alignment(wrap_text=True, vertical='top')
KO = {'T': '맞는 지적', 'P': '맞지만 사소함', 'F': '엔진 오판', '+': '나아짐', '=': '비슷함', '-': '나빠짐'}
PEOPLE = [('닉 캐러웨이 (Nick)', '이야기를 들려주는 사람("나"). 데이지의 먼 친척, 톰의 대학 동창, 개츠비의 옆집 이웃'),
          ('제이 개츠비 (Gatsby)', '닉의 옆집에 사는 부자. 데이지의 옛 연인'),
          ('데이지 (Daisy)', '톰의 아내'),
          ('톰 뷰캐넌 (Tom)', '데이지의 남편'),
          ('조던 베이커 (Jordan)', '데이지의 친구. 골프 선수'),
          ('머틀 윌슨 (Myrtle)', '톰의 내연녀. 조지 윌슨의 아내'),
          ('조지 윌슨 (Wilson)', '정비소 주인. 머틀의 남편'),
          ('캐서린 (Catherine)', '머틀의 자매'),
          ('미카엘리스 (Michaelis)', '윌슨의 정비소 옆에서 식당을 하는 이웃')]


def style(ws, widths, head_rows=(1,)):
    for row in ws.iter_rows():
        for c in row:
            c.font, c.alignment = FONT, WRAP
    for r in head_rows:
        for c in ws[r]:
            c.font, c.fill = BOLD, HEAD
    for i, w in enumerate(widths):
        ws.column_dimensions[chr(65 + i)].width = w


def main(out_form, out_key):
    rev = {r['id']: r for r in csv.DictReader(open(D + 'retrans/review_claude_pipe_policy_next5.tsv', encoding='utf-8'), delimiter='\t')}
    revb = {r['id']: r for r in csv.DictReader(open(D + 'retrans/review_claude_b_pipe_policy_next5.tsv', encoding='utf-8'), delimiter='\t')}
    re_ = {json.loads(l)['id']: json.loads(l) for l in open(D + 'retrans/retrans_reason_pipe_policy_next5.jsonl', encoding='utf-8')}
    body = [json.loads(l) for l in open(D + 'sentences.jsonl', encoding='utf-8')]
    body = [s for s in body if s['kind'] == 'body' and s.get('translate')]
    pos = {s['id']: n for n, s in enumerate(body)}
    ids = sorted(rev)
    changed = [i for i in ids if re_[i]['changed']]
    first = set(random.Random(SEED1).sample(changed, N1))
    pool = [i for i in changed if i not in first and rev[i]['retrans'] == '+']
    rnd = random.Random(SEED2)
    pick = sorted(rnd.sample(pool, N2))

    def ctx(i, lo, hi):
        ch = body[pos[i]]['chapter']
        return '\n'.join(body[k]['en'] for k in range(pos[i] + lo, pos[i] + hi) if 0 <= k < len(body) and k != pos[i] and body[k]['chapter'] == ch)

    form, key = [], []
    for n, i in enumerate(pick, 1):
        swap = rnd.random() < 0.5                      # True면 A가 재번역 후
        a, b = (re_[i]['mt'], re_[i]['mt_prev']) if swap else (re_[i]['mt_prev'], re_[i]['mt'])
        form.append([n, ctx(i, -N_PREV, 0), re_[i]['en'], a, b, ctx(i, 1, N_NEXT + 1), None, None])
        key.append([n, i, '후' if swap else '전', '전' if swap else '후', KO[rev[i]['retrans']], KO[revb[i]['retrans']], KO[rev[i]['flag']]])

    wb = Workbook(); ws = wb.active; ws.title = '안내'
    for t in ['위대한 개츠비 번역 비교 (30문장)', '',
              '하실 일', "· '확인' 시트의 문장마다 번역 A와 번역 B 중 더 나은 쪽을 노란 칸에서 골라 주세요(A / B / 비슷함).",
              '· 원문의 뜻을 제대로 옮겼는지와 한국어 문장으로 자연스러운지를 함께 봐 주세요. 어느 쪽이 나은지 분명하지 않으면 "비슷함"을 고르시면 됩니다.',
              '· 앞 문맥과 뒤 문맥은 판단을 돕기 위한 원문입니다. 등장인물 사이의 관계는 \'인물 관계\' 시트에 간단히 적어 두었습니다.',
              '· A와 B의 순서는 문장마다 무작위로 섞여 있습니다.',
              '· 고르신 이유나 둘 다 어색한 점이 있으면 메모 칸에 적어 주세요(선택).', '',
              '걸린 시간 (아래 노란 칸에 적어 주세요)', '시작한 시각', '끝낸 시각', '쉬는 시간을 뺀 실제 작업 시간(분)', '',
              '적는 예', '· 더 나은 쪽: B   · 메모: A는 "~" 부분이 원문과 뜻이 다름']:
        ws.append([t])
    style(ws, [70, 24], head_rows=(1, 3, 10, 15))
    for r in (11, 12, 13):
        ws.cell(r, 2).fill = FILL
    ws2 = wb.create_sheet('확인')
    ws2.append(['번호', '앞 문맥 (원문)', '원문', '번역 A', '번역 B', '뒤 문맥 (원문)', '더 나은 쪽 (A / B / 비슷함)', '메모'])
    for r in form:
        ws2.append(r)
    style(ws2, [6, 50, 42, 42, 42, 40, 16, 30])
    ws2.freeze_panes = 'A2'
    dv = DataValidation(type='list', formula1='"A,B,비슷함"', allow_blank=True); ws2.add_data_validation(dv); dv.add(f'G2:G{N2 + 1}')
    for r in range(2, N2 + 2):
        ws2.cell(r, 7).fill = FILL
        ws2.cell(r, 3).font = BOLD
    ws3 = wb.create_sheet('인물 관계')
    ws3.append(['인물', '관계'])
    for p in PEOPLE:
        ws3.append(list(p))
    style(ws3, [26, 70])
    wb.save(out_form)

    kb = Workbook(); k1 = kb.active; k1.title = '정답 키'
    k1.append(['번호', '문장 id', 'A는', 'B는', 'Claude 판정(재번역이)', '두 번째 Claude 판정', '엔진 지적은'])
    for r in key:
        k1.append(r)
    style(k1, [6, 10, 8, 8, 20, 18, 14]); k1.freeze_panes = 'A2'
    k2 = kb.create_sheet('설명')
    for t in ['이 파일은 평가자에게 보내지 않습니다. 평가가 끝난 뒤 대조할 때만 씁니다.',
              f"· 대상: 재번역으로 실제 바뀐 {len(changed)}문장 가운데 1차 50문장을 빼고, Claude가 '나아짐'으로 본 {len(pool)}문장에서 무작위 {N2}문장(seed {SEED2}).",
              "· 30문장 모두 Claude 판정이 '나아짐'입니다. 사람이 재번역(= '후')을 고른 비율이 \"'나아짐'만 교체\" 규칙의 적중률입니다. 1차에서는 25문장 중 21문장(84%)이었습니다.",
              f"· 1차와 다른 점: 앞 {N_PREV}문장·뒤 {N_NEXT}문장의 원문과 인물 관계 표를 줬습니다(1차는 앞 2문장 원문만).",
              "· '두 번째 Claude 판정'은 첫 판정을 보지 않고 따로 한 판정입니다."]:
        k2.append([t])
    style(k2, [120], head_rows=())
    kb.save(out_key)
    from collections import Counter
    print(f'바뀐 문장 {len(changed)} · 1차 {len(first)} · 남은 나아짐 {len(pool)} · 뽑음 {len(pick)} · A가 재번역인 줄 {sum(r[2] == "후" for r in key)}')
    print('두 번째 Claude 판정:', dict(Counter(r[5] for r in key)), '· 엔진 지적:', dict(Counter(r[6] for r in key)))
    return pick, first


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
