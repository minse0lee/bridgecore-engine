"""GPU 서버용 묶음: 묶음만 따로 풀어도 모델·API 없이 끝까지 돌고, 키 파일이 들어가지 않는다."""
import os
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "gpu_day"))
import make_bundle  # noqa: E402


def test_bundle_runs_alone_without_model_or_api(tmp_path):
    z = tmp_path / "b.zip"
    names = make_bundle.build(z)
    assert not any(".env" in n or n.startswith("runs/") or "eval" in n for n in names)
    with zipfile.ZipFile(z) as f:
        f.extractall(tmp_path)
    d = tmp_path / "gpu_day"
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "ANTHROPIC_API_KEY")}
    env.update(PY=sys.executable, DRY="1", CH="I")
    r = subprocess.run(["bash", "gpu_day.sh", "smoke"], cwd=d, env=env, capture_output=True, text=True, timeout=300)
    assert "7 산출" in r.stdout, r.stdout[-2000:] + r.stderr[-2000:]
    assert (d / "work_smoke/out/7_번역본.xlsx").exists() and (d / "work_smoke/out/5_edit.jsonl").exists()
    r = subprocess.run(["bash", "gpu_day.sh", "pack"], cwd=d, env=env, capture_output=True, text=True, timeout=120)
    packed = list(d.glob("gpu_day_result_*.zip"))
    assert len(packed) == 1, r.stdout + r.stderr
    (d / ".env").write_text("ANTHROPIC_API_KEY=x\n", encoding="utf-8")
    with zipfile.ZipFile(packed[0]) as f:
        assert not any(n.endswith(".env") for n in f.namelist())
