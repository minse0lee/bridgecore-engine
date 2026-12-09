#!/usr/bin/env bash
# GPU 서버에서 영→한 파이프라인을 돌리는 날 쓰는 스크립트. 묶음을 푼 폴더에서 실행한다. 순서는 GPU_DAY.md 참고.
#   bash gpu_day.sh check      환경 점검(GPU, 패키지, API 키, 모델) + 모델 없이 연결 확인
#   bash gpu_day.sh smoke      1장 앞 3문단만 실제로 끝까지(Gemma + Claude, 몇십 원) — 처음 돌리는 코드의 오류를 먼저 잡는다
#   bash gpu_day.sh a          1장 전체: 자동 초안(다수결) + 규칙상 사람이 볼 항목만 사람 값 → 번역·검증·선별·재번역·최종 확인·한국어 편집·산출
#   bash gpu_day.sh b          (계획에 없음, 필요할 때만) 1장 전체: 사람이 정한 방침 v1(11/28 + 12/9 수안님 결정)로 같은 과정
#   bash gpu_day.sh all        (a가 끝난 뒤, 선택) 같은 번역·같은 검증 결과에서 선별 없이 짚인 문장을 전부 재번역 — 선별을 쓴 경우와 비교용
#   bash gpu_day.sh status     진행 상황 보기
#   bash gpu_day.sh pack       결과를 내려받을 파일 하나로 묶기(.env는 넣지 않음)
# 모델·API 없이 흐름만 확인하려면 앞에 DRY=1 을 붙인다(예: DRY=1 bash gpu_day.sh smoke).
set -u
cd "$(dirname "$0")"
export LC_ALL=C.UTF-8 LANG=C.UTF-8 PYTHONUNBUFFERED=1
PY=${PY:-python}
CH=${CH:-I}
PL="$PY translation/en2ko_pipeline.py"
EXTRA=""; [ "${DRY:-0}" = "1" ] && EXTRA="--mt fake --api fake"
now() { date '+%H:%M'; }

init_human() {   # 사람이 정한 방침(v1: 11/28 방침 + 12/9 수안님 결정)으로 작업 폴더 만들기
  [ -f "$1/sentences.jsonl" ] || $PL --work "$1" --init-gatsby --gatsby-policy v1 || exit 1
}
init_auto() {   # 12/9 자동 초안(다수결) + 규칙상 사람이 볼 항목만 사람 값인 방침으로 작업 폴더 만들기
  if [ ! -f "$1/sentences.jsonl" ]; then
    mkdir -p "$1" && cp -r presets/vote_policy/. "$1/" && cp data/book/gatsby/sentences.jsonl "$1/" || exit 1
    echo "[$(now)] 작업 폴더를 채웠습니다(자동 초안 + 사람이 볼 항목): $1"
  fi
}
link_env() { [ -f .env ] && [ ! -e "$1/.env" ] && ln -s "$(pwd)/.env" "$1/.env"; true; }

case "${1:-}" in
check)
  echo "== GPU"; nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader 2>/dev/null || echo "  GPU가 보이지 않습니다"
  echo "== 디스크(모델 약 62GB + 여유 필요)"; df -h . "${HF_HOME:-$HOME}" 2>/dev/null | sed 's/^/  /'
  echo "== 패키지"
  $PY - <<'PYEOF'
import importlib
for m in ("torch", "transformers", "accelerate", "PIL", "torchvision", "huggingface_hub", "anthropic", "openpyxl"):
    try:
        print(f"  {m:16s} {getattr(importlib.import_module(m), '__version__', '있음')}")
    except Exception as e:
        print(f"  {m:16s} 없음 ← 설치 필요 ({type(e).__name__})")
PYEOF
  echo "== API 키(값은 출력하지 않습니다)"
  $PY - <<'PYEOF'
import os, sys
sys.path.insert(0, ".")
from bridgecore.runner import load_env
load_env()
k = os.environ.get("ANTHROPIC_API_KEY", "")
if not k:
    print("  .env 에 ANTHROPIC_API_KEY 가 없습니다 ← GPU_DAY.md 3번"); sys.exit(0)
try:
    import anthropic
    anthropic.Anthropic().models.list(limit=1)
    print("  키가 작동합니다(조회만 해서 비용 없음)")
except Exception as e:
    print("  키 확인 실패:", type(e).__name__, str(e)[:200].replace(k, "***"))
PYEOF
  echo "== Gemma 모델"
  $PY -c "import sys; sys.path.insert(0,'translation'); import gatsby_full_gpu as g; p=g.local_snapshot(); print('  받아 둠:' , p) if p else print('  아직 없음 ← python translation/gatsby_full_gpu.py --download-only')" 2>/dev/null \
    || echo "  확인하지 못했습니다(huggingface_hub 설치 뒤 다시)"
  echo "== 모델·API 없이 연결 확인"
  rm -rf work_dry && init_auto work_dry >/dev/null && $PL --work work_dry --chapters "$CH" --limit 3 --edit --yes --mt fake --api fake > work_dry.log 2>&1 \
    && echo "  통과(work_dry.log)" || { echo "  실패 ← work_dry.log 의 마지막 20줄을 Claude에게 보여 주세요"; tail -n 20 work_dry.log; }
  rm -rf work_dry
  ;;
smoke)
  init_auto work_smoke; link_env work_smoke
  echo "[$(now)] 1장 앞 3문단을 끝까지 돌립니다(로그: smoke.log)"
  $PL --work work_smoke --chapters "$CH" --limit 3 --edit --yes $EXTRA 2>&1 | tee smoke.log
  echo "[$(now)] 끝. 위에 '7 산출'이 보이면 통과입니다. 오류가 보이면 smoke.log 를 Claude에게 보여 주세요."
  ;;
a|b)
  for x in a b all; do
    if [ -f "run_$x.pid" ] && kill -0 "$(cat run_$x.pid)" 2>/dev/null && [ "${DRY:-0}" != "1" ]; then
      echo "지금 $x 실행이 도는 중입니다. 끝난 뒤에 다시 실행하세요(bash gpu_day.sh status). GPU 한 벌에 모델 하나만 올라갑니다."; exit 1
    fi
  done
  W="work_$1"
  if [ "$1" = a ]; then init_auto "$W"; else init_human "$W"; fi
  link_env "$W"
  echo "[$(now)] 1장 전체를 돌립니다($W). 터미널을 닫아도 계속 돕니다. 진행 보기: bash gpu_day.sh status"
  nohup $PL --work "$W" --chapters "$CH" --edit --yes $EXTRA > "run_$1.log" 2>&1 &
  echo $! > "run_$1.pid"
  sleep 5; tail -n 5 "run_$1.log"
  ;;
all)
  [ -f work_a/out/7_요약.json ] || { echo "먼저 a 실행이 끝나야 합니다(bash gpu_day.sh status 에서 '7 산출' 확인)."; exit 1; }
  for x in a b all; do
    if [ -f "run_$x.pid" ] && kill -0 "$(cat run_$x.pid)" 2>/dev/null && [ "${DRY:-0}" != "1" ]; then
      echo "지금 $x 실행이 도는 중입니다. 끝난 뒤에 다시 실행하세요."; exit 1
    fi
  done
  if [ ! -d work_a_all ]; then   # a의 번역과 검증 결과만 가져오고, 선별 뒤의 결과는 가져오지 않는다
    mkdir -p work_a_all/out && cp -r work_a/triage work_a_all/ \
      && cp work_a/sentences.jsonl work_a/book.json work_a/policy_translate.txt work_a/policy_engine.md work_a/terms.tsv work_a/decide.md work_a_all/ \
      && cp work_a/out/1_translation.jsonl work_a/out/2_items.jsonl work_a/out/2_flags.jsonl work_a_all/out/ \
      && cp -r work_a/out/2_verify work_a_all/out/ || exit 1
  fi
  link_env work_a_all
  echo "[$(now)] 선별 없이 짚인 문장을 전부 재번역합니다(work_a_all, 한국어 편집은 하지 않음). 진행 보기: bash gpu_day.sh status"
  nohup $PL --work work_a_all --chapters "$CH" --no-triage --yes $EXTRA > run_all.log 2>&1 &
  echo $! > run_all.pid
  sleep 5; tail -n 5 run_all.log
  ;;
status)
  for x in a b all; do
    [ -f "run_$x.log" ] || continue
    if [ -f "run_$x.pid" ] && kill -0 "$(cat run_$x.pid)" 2>/dev/null; then s="도는 중"; else s="멈춤(끝났거나 오류)"; fi
    echo "== $x: $s"; grep -E "^\[[0-9:]+\] [0-9] |산출|오류|Error|Traceback|실행하지" "run_$x.log" | tail -n 12; echo "  ..."; tail -n 3 "run_$x.log"
  done
  nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>/dev/null | sed 's/^/  GPU /'
  ;;
pack)
  OUT="gpu_day_result_$(date '+%m%d_%H%M').zip"
  $PY - "$OUT" <<'PYEOF'
import sys, zipfile
from pathlib import Path
out = sys.argv[1]; n = 0
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(Path(".").glob("work_*/**/*")) + sorted(Path(".").glob("*.log")):
        if p.is_file() and not p.is_symlink() and p.name != ".env" and p.name != "sentences.jsonl":
            z.write(p); n += 1
print(f"{out} · 파일 {n}개 · {Path(out).stat().st_size / 1e6:.1f}MB (.env 는 넣지 않았습니다)")
PYEOF
  echo "이 파일을 내려받아 Claude에게 올려 주세요."
  ;;
*)
  sed -n 2,9p "$0" ;;
esac
