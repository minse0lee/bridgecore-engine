"""실행 기록의 인용 구간이 실제 원문·번역문에 있는지 훑어본다 (API 호출 없음).

    python tools/span_check.py runs/<실행> [--items-file <문항 jsonl>] [--show 10]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bridgecore.span_check import span_problems  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--items-file")
    ap.add_argument("--show", type=int, default=8)
    a = ap.parse_args(argv)
    run = Path(a.run)
    src = a.items_file or json.loads((run / "meta.json").read_text(encoding="utf-8")).get("items_source")
    items = {}
    for l in open(src, encoding="utf-8"):
        if l.strip():
            d = json.loads(l); items[d["item_id"]] = d
    last = {}
    for l in open(run / "outputs.jsonl", encoding="utf-8"):
        r = json.loads(l); last[r["item_id"]] = r
    n_out = n_err = n_bad_items = n_bad = 0
    shown = []
    for iid, r in last.items():
        if not r.get("output") or iid not in items:
            continue
        n_out += 1
        n_err += len(r["output"].get("errors") or [])
        p = span_problems(r["output"], items[iid])
        if p:
            n_bad_items += 1; n_bad += len(p)
            shown += [f"{iid} {x}" for x in p]
    print(f"{run.name}: 판정 {n_out}건 · 오류 항목 {n_err}개 · 인용이 문항에 없는 것 {n_bad}개 ({n_bad_items}건)")
    for s in shown[:a.show]:
        print("  ", s)
    return n_out, n_err, n_bad, n_bad_items


if __name__ == "__main__":
    main()
