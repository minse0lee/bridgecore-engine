"""GPU 서버에 올릴 묶음을 만든다: 영→한 파이프라인이 도는 데 필요한 파일만 gpu_day/ 아래에 모은다.

    python tools/gpu_day/make_bundle.py [out.zip]        # 기본: gpu_day_bundle.zip

.env(API 키)와 실행 기록, 평가 자료, 민음사 대조, 다른 책 자료는 넣지 않는다.
판정 지침(prompts/v1_1)과 선별 기준(bridgecore/triage_specs)은 들어간다 — 한 기계에서 끝까지 돌리려면 필요하다.
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = ["translation/en2ko_pipeline.py", "translation/gatsby_full_gpu.py", "translation/gatsby_policy_gpu.py",
         "translation/gatsby_retranslate_gpu.py", "translation/gemma_translate.py", "tools/engine_kit/verify.py",
         "data/book/gatsby/sentences.jsonl", "data/book/gatsby/profile/gatsby_policy_for_engine_v0.md",
         "data/book/gatsby/profile/gatsby_policy_for_engine_v1.md", "data/book/gatsby/profile/gatsby_policy_translate_v1.txt",
         "data/book/gatsby/triage/book_intro.txt", "data/book/gatsby/triage/people.txt"]
DIRS = ["bridgecore", "prompts/v1_1"]
TOP = {"tools/gpu_day/gpu_day.sh": "gpu_day.sh", "tools/gpu_day/GPU_DAY.md": "GPU_DAY.md",
       "tools/gpu_day/requirements_gpu.txt": "requirements_gpu.txt"}
VOTE = ROOT / "data/book/gatsby/profile/vote_policy_reviewed_2026-12-09"   # 12/9 자동 초안(다수결) + 사람이 볼 5개만 사람 값
VOTE_FILES = ["book.json", "policy_translate.txt", "policy_engine.md", "terms.tsv", "decide.md", "triage/book_intro.txt", "triage/people.txt"]
SKIP = ("__pycache__", ".pyc", ".env")


def members():
    out = {f: ROOT / f for f in FILES}
    for d in DIRS:
        for p in sorted((ROOT / d).rglob("*")):
            if p.is_file() and not any(s in str(p) for s in SKIP):
                out[str(p.relative_to(ROOT))] = p
    out.update({dst: ROOT / src for src, dst in TOP.items()})
    out.update({f"presets/vote_policy/{f}": VOTE / f for f in VOTE_FILES})
    return out


def build(dest: Path) -> list[str]:
    ms = members()
    missing = [k for k, p in ms.items() if not p.exists()]
    if missing:
        sys.exit(f"없는 파일: {missing}")
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for name, p in ms.items():
            info = zipfile.ZipInfo.from_file(p, f"gpu_day/{name}")
            info.compress_type = zipfile.ZIP_DEFLATED
            if name.endswith(".sh"):
                info.external_attr = 0o755 << 16
            z.writestr(info, p.read_bytes())
    return sorted(ms)


if __name__ == "__main__":
    dest = Path(sys.argv[1] if len(sys.argv) > 1 else "gpu_day_bundle.zip")
    names = build(dest)
    print(f"{dest} · 파일 {len(names)}개 · {dest.stat().st_size / 1e6:.1f}MB")
