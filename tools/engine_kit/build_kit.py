"""검증엔진 묶음(zip)을 만든다. 팀 안에서 파일로 건네는 용도 — 저장소 초대 없이 엔진을 돌려 볼 수 있게.

    python tools/engine_kit/build_kit.py --out <폴더>

들어가는 것: 엔진 코드(bridgecore/), 판정 지침(prompts/v1_1), verify.py, 입력 양식·예시, 예시 결과, Colab 노트북, 사용법.
들어가지 않는 것: API 키, 정답·평가 데이터, 실행 기록.
예시 결과는 API를 새로 부르지 않고, 같은 요청으로 돌렸던 실행(runs/gatsby_pipe_policy_next5_603_prev5next5)의 기록에서 만든다.
요청이 글자까지 같은지 먼저 확인하고, 다르면 멈춘다.
"""
import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KIT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(KIT))
EV = ROOT / "data/book/gatsby/eval"
REC_RUN = ROOT / "runs/gatsby_pipe_policy_next5_603_prev5next5"
REC_RUN_POLICY = ROOT / "runs/gatsby_pipe_policy_next5_603_policysys"
POLICY = ROOT / "data/book/gatsby/profile/gatsby_policy_for_engine_v0.md"
FIRST, N_JUDGE = "S002016", 20      # 예시: 7장 주유소 장면(톰·윌슨 대화)부터 20문장 안팎(문단 끝까지). 짚인 문장이 고루 섞인 구간
ORIG_ITEMS = ("pipe_policy_next5__target603_prev5next5.jsonl", "pipe_policy_next5__target603_prev5next5_policysys.jsonl")
HEADER = ["번호", "장", "문단", "원문", "번역", "제외"]
CONF_ROWS = [("자료명", "문서나 책 이름"), ("저자·기관", "없으면 비워 둠"), ("장르", "예: 출판 콘텐츠, 계약서, 안내문, 교재"),
             ("출처", "없으면 비워 둠"), ("독자", "비우면: 한국어 일반 독자"), ("목적", "비우면: 문서의 내용과 기능을 원문대로 이해"),
             ("매체", "비우면: 문서 본문"), ("관계·상황", "비우면 기본값"), ("허용 범위", "비우면 기본값")]
POLICY_NOTE = ["※ 번역할 때 정해 둔 방침이 있으면 아래에 한 줄에 하나씩 적습니다. 없으면 비워 둡니다. (※로 시작하는 줄은 읽지 않습니다)",
               "※ 예: 고유명사 표기 — Michaelis 미카엘리스 / old sport는 언제나 \"친구\" / 닉은 톰에게 반말, 그 밖에는 존댓말",
               "※ 방침을 주면 엔진은 방침대로 옮긴 것을 오류로 짚지 않고, 방침을 어긴 곳을 짚습니다. 방침_예시_개츠비.md 참고"]


def rows(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def example_rows():
    allr = sorted(rows(EV / "pipe_policy_next5__all.jsonl"), key=lambda r: r["book_sentence_id"])
    pos = {r["book_sentence_id"]: i for i, r in enumerate(allr)}
    i0 = pos[FIRST]
    j = i0 + N_JUDGE
    while allr[j]["src_paragraph"] == allr[j - 1]["src_paragraph"]:      # 문단 끝까지
        j += 1
    judged = allr[i0:j]
    lo = i0
    need = 5
    while need:                                                          # 앞 문맥 5문장 (같은 문단 문장은 세지 않음)
        lo -= 1
        need -= allr[lo]["src_paragraph"] != allr[i0]["src_paragraph"]
    hi, need = j, 5
    while need:
        need -= allr[hi]["src_paragraph"] != allr[j - 1]["src_paragraph"]
        hi += 1
    out, pno, lastp = [], 0, None
    for k in range(lo, hi):
        r = allr[k]
        if r["src_paragraph"] != lastp:
            pno += 1
            lastp = r["src_paragraph"]
        out.append([r["item_id"], "VII", pno, r["src"], r["tgt"], "" if i0 <= k < j else "문맥"])
    return out, [r["item_id"] for r in judged]


def write_xlsx(path, sent_rows, conf, policy_lines):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    wb = Workbook()
    ws = wb.active
    ws.title = "문장"
    ws.append(HEADER)
    for r in sent_rows:
        ws.append(r)
    for c, w in zip("ABCDEF", (10, 7, 7, 70, 70, 8)):
        ws.column_dimensions[c].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row[3:5]:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    cs = wb.create_sheet("설정")
    cs.append(["항목", "값", "설명"])
    for k, d in CONF_ROWS:
        cs.append([k, conf.get(k, ""), d])
    for c, w in zip("ABC", (14, 50, 50)):
        cs.column_dimensions[c].width = w
    ps = wb.create_sheet("방침")
    for l in POLICY_NOTE + list(policy_lines):
        ps.append([l])
    ps.column_dimensions["A"].width = 120
    for s in (ws, cs):
        for c in s[1]:
            c.font = Font(name="Arial", bold=True)
            c.fill = PatternFill("solid", fgColor="DDDDDD")
        s.freeze_panes = "A2"
    wb.save(path)


NOTEBOOK = [
    ("markdown", "# 브릿지코어 6축 검증엔진\n\n위에서부터 한 칸씩 실행합니다(칸을 누르고 Shift+Enter). 팀 내부용입니다."),
    ("markdown", "## 1. 준비 (처음 한 번)\n실행하면 파일 고르는 버튼이 나옵니다. `bridgecore_engine.zip`을 고릅니다."),
    ("code", "from google.colab import files\nimport zipfile, os\nos.chdir('/content')\nup = files.upload()\nname = next(n for n in up if n.endswith('.zip'))\n"
             "zipfile.ZipFile(name).extractall('.')\nos.chdir('/content/bridgecore_engine')\n"
             "!pip -q install 'anthropic>=0.40' 'openpyxl>=3.1'\nprint('준비 끝')"),
    ("markdown", "## 2. API 키 입력\n붙여 넣고 Enter를 누릅니다. 화면에 보이지 않고, 이 노트북에 저장되지 않습니다."),
    ("code", "import getpass, os\nos.environ['ANTHROPIC_API_KEY'] = getpass.getpass('Anthropic API 키: ').strip()\n"
             "print('입력됨' if os.environ['ANTHROPIC_API_KEY'] else '비어 있음')"),
    ("markdown", "## 3. 검증할 엑셀 올리고 실행\n`입력_양식.xlsx`에 문장을 채운 파일을 올립니다. 처음에는 `입력_예시.xlsx`를 그대로 올려 봐도 됩니다(21문장, 약 0.25달러).\n\n"
                 "문장 수와 예상 비용이 나오면 `y`를 입력하고 Enter를 누릅니다."),
    ("code", "from google.colab import files\nup = files.upload()\nmine = next(iter(up))\n%run verify.py \"$mine\""),
    ("markdown", "## 4. 결과 보기·내려받기"),
    ("code", "import glob, os\nfrom IPython.display import HTML\nlatest = max(glob.glob('결과/*_poc.html'), key=os.path.getmtime)\nprint(latest)\nHTML(open(latest, encoding='utf-8').read())"),
    ("code", "from google.colab import files\nfiles.download(latest)\nfiles.download(latest.replace('_poc.html', '_poc_review.xlsx'))"),
    ("markdown", "다른 파일을 검증하려면 3번 칸부터 다시 실행합니다. 같은 파일을 다시 올리면 이미 판정한 문장은 다시 부르지 않습니다."),
    ("markdown", "## 5. (선택) 11/28 개츠비 시험을 같은 명령으로 다시 돌리기\n민서가 돌린 명령과 문항 파일 그대로입니다. 문항 파일이 zip 안에 들어 있어서 엑셀을 올릴 필요가 없습니다. 1번(zip 올리기)과 2번(API 키) 칸만 먼저 실행해 두면 됩니다.\n\n"
                 "아래 첫 칸은 2문장만 돌립니다(약 0.1달러). 603문장 전체는 그 아래 칸이고 약 7달러, 15분쯤 걸립니다."),
    ("code", "!python -m bridgecore.cli run --items-file data/book/gatsby/eval/pipe_policy_next5__target603_prev5next5.jsonl --items GF1346,GF1366 --model claude-sonnet-5-5 --version v1_1 --live --name gatsby_2\n"
             "!python -m bridgecore.cli poc runs/gatsby_2 --title '개츠비 2문장'\n"
             "from IPython.display import HTML\nHTML(open('reports/gatsby_2_poc.html', encoding='utf-8').read())"),
    ("code", "# 603문장 전체 (약 7달러). 돌리려면 아래 두 줄 맨 앞의 # 를 지우고 실행합니다.\n"
             "#!python -m bridgecore.cli run --items-file data/book/gatsby/eval/pipe_policy_next5__target603_prev5next5.jsonl --model claude-sonnet-5-5 --version v1_1 --live --workers 4 --name gatsby_603\n"
             "#!python -m bridgecore.cli poc runs/gatsby_603 --title '개츠비 603문장'"),
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    kit = out / "bridgecore_engine"
    if kit.exists():
        shutil.rmtree(kit)
    (kit / "bridgecore").mkdir(parents=True)
    for p in (ROOT / "bridgecore").glob("*.py"):
        shutil.copy(p, kit / "bridgecore" / p.name)
    shutil.copytree(ROOT / "prompts/v1_1", kit / "prompts/v1_1")
    shutil.copy(ROOT / "prices.json", kit / "prices.json")
    (kit / "requirements.txt").write_text("openpyxl>=3.1\nanthropic>=0.40\n", encoding="utf-8")
    (kit / ".env.example").write_text("ANTHROPIC_API_KEY=\n", encoding="utf-8")
    shutil.copy(KIT / "verify.py", kit / "verify.py")
    shutil.copy(KIT / "사용법.md", kit / "사용법.md")
    shutil.copy(POLICY, kit / "방침_예시_개츠비.md")
    (kit / "data/book/gatsby/eval").mkdir(parents=True)
    for f in ORIG_ITEMS:                                   # 11/28 시험에 쓴 문항 파일 — 같은 명령으로 그대로 다시 돌릴 수 있게
        shutil.copy(EV / f, kit / "data/book/gatsby/eval" / f)
    gconf = {"자료명": "The Great Gatsby", "저자·기관": "F. Scott Fitzgerald", "장르": "출판 콘텐츠",
             "출처": "Project Gutenberg #64317 (1925, 퍼블릭 도메인)", "목적": "책의 내용과 서술의 기능을 이해", "매체": "출판물 본문"}
    ex, judged = example_rows()
    write_xlsx(kit / "입력_예시.xlsx", ex, gconf, [])
    write_xlsx(kit / "입력_양식.xlsx", [], {}, [])
    nb = {"cells": [{"cell_type": t, "metadata": {}, "source": s.splitlines(keepends=True),
                     **({"outputs": [], "execution_count": None} if t == "code" else {})} for t, s in NOTEBOOK],
          "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    (kit / "검증엔진.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")

    # 묶음 안의 verify.py로 요청을 만들어, 평가 때 보낸 요청과 같은지 본다
    import subprocess
    def dry(extra, name):
        subprocess.run([sys.executable, "verify.py", "입력_예시.xlsx", "--dry", "--name", name, *extra], cwd=kit, check=True,
                       stdout=subprocess.DEVNULL)
        return {r["item_id"]: r["request"] for r in rows(kit / "runs" / name / "requests.jsonl")}
    for extra, rec, label in (([], REC_RUN, "방침 없음"), (["--policy", "방침_예시_개츠비.md"], REC_RUN_POLICY, "방침 있음")):
        mine = dry(extra, "chk")
        ref = {r["item_id"]: r["request"] for r in rows(rec / "requests.jsonl")}
        same = [i for i in judged if mine.get(i) == ref.get(i)]
        print(f"요청 대조({label}): 예시 {len(judged)}문장 중 {len(same)}문장이 평가 때 요청과 같음")
        if len(same) != len(judged) or set(mine) != set(judged):
            sys.exit("요청이 다릅니다. 묶음을 만들지 않습니다.")
        shutil.rmtree(kit / "runs" / "chk")
        (kit / "runs" / "chk__items.jsonl").unlink()

    for f, rec in zip(ORIG_ITEMS, (REC_RUN, REC_RUN_POLICY)):
        subprocess.run([sys.executable, "-m", "bridgecore.cli", "run", "--items-file", f"data/book/gatsby/eval/{f}",
                        "--model", "claude-sonnet-5-5", "--version", "v1_1", "--name", "chk"], cwd=kit, check=True,
                       stdout=subprocess.DEVNULL)
        mine = {r["item_id"]: r["request"] for r in rows(kit / "runs/chk/requests.jsonl")}
        ref = {r["item_id"]: r["request"] for r in rows(rec / "requests.jsonl")}
        same = sum(mine.get(i) == ref[i] for i in ref)
        print(f"원래 명령 대조({f}): {len(ref)}문장 중 {same}문장이 시험 때 요청과 같음")
        if same != len(ref) or len(mine) != len(ref):
            sys.exit("요청이 다릅니다. 묶음을 만들지 않습니다.")
        shutil.rmtree(kit / "runs/chk")

    # 예시 결과: 같은 요청으로 돌렸던 기록에서 만든다 (API 호출 없음)
    sys.path.insert(0, str(kit))
    import verify
    from bridgecore.poc_report import make_poc_report
    sents, conf, _ = verify.read_book(kit / "입력_예시.xlsx")
    for rec, policy, name, what in ((REC_RUN, "", "예시", "방침 없이"),
                                    (REC_RUN_POLICY, POLICY.read_text(encoding="utf-8").strip(), "예시_방침있음", "방침_예시_개츠비.md를 주고")):
        items = verify.build_items(sents, conf, policy, 5)
        tmp = out / "개츠비_7장_2026-11-28"
        if tmp.exists():
            shutil.rmtree(tmp)
        (tmp / "raw").mkdir(parents=True)
        meta = json.loads((rec / "meta.json").read_text(encoding="utf-8"))
        meta["items"] = judged
        meta.pop("items_source", None)
        (tmp / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        recs = {r["item_id"]: r for r in rows(rec / "outputs.jsonl") if r["item_id"] in judged}
        (tmp / "outputs.jsonl").write_text("".join(json.dumps(recs[i], ensure_ascii=False) + "\n" for i in judged), encoding="utf-8")
        make_poc_report(tmp, items, kit / "결과_예시", title=f"번역 검증 결과 — 입력_예시 (위대한 개츠비 7장 {len(judged)}문장, {what})",
                        note=f"입력_예시.xlsx를 {what} 넣었을 때 나오는 결과입니다. 2026-11-28에 같은 요청으로 실제 판정한 기록으로 만들었습니다. "
                             "엔진 판정은 틀릴 수 있습니다.", name=name)
        (kit / "결과_예시" / f"{name}_poc_summary.json").unlink(missing_ok=True)
        shutil.rmtree(tmp)
    shutil.rmtree(kit / "runs")
    for p in kit.rglob("__pycache__"):
        shutil.rmtree(p)
    z = out / "bridgecore_engine.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for p in sorted(kit.rglob("*")):
            if p.is_file():
                f.write(p, p.relative_to(out).as_posix())
    print(f"묶음: {z} ({z.stat().st_size // 1024} KB) · 예시 판정 {len(judged)}문장 · 줄 {len(ex)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
