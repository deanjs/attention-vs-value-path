"""실험 스크립트 공통 부분 — 모델 목록, 조건 도우미, 실행 루프.

각 stepN_*.py 는 `build(model, blocks)` 로 (결과 폴더, 조건 목록, run() 인자, RQ) 묶음을 만들고
`main(build, __doc__)` 를 부른다. 실행 루프는 여기 하나뿐이다.

- 조건마다 결과를 바로 저장하고, 이미 저장된 조건은 건너뛴다. 중간에 끊겨도 같은 명령을 다시
  실행하면 남은 조건부터 이어서 돈다.
- 기본 저장 위치는 reproduced/ 다. results/ 에는 논문 결과가 이미 있어 그대로 두면 전부 건너뛴다.
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # pip install -e . 없이도 harness 를 찾도록

from harness import ResultRecord, result_path, save_result  # noqa: E402
from harness.conditions import (  # noqa: E402
    Composition,
    Condition,
    Instruction,
    InstructionForm,
    ModelSpec,
    Notation,
    PrecedingCode,
)

MODELS = {
    "qwen":      ModelSpec(name="Qwen/Qwen2.5-Coder-3B-Instruct",          family="qwen",      dtype="float16"),
    "deepseek":  ModelSpec(name="deepseek-ai/deepseek-coder-6.7b-instruct", family="deepseek",  dtype="float16"),
    "llama":     ModelSpec(name="unsloth/Llama-3.2-3B-Instruct",            family="llama",     dtype="float16"),
    "stability": ModelSpec(name="stabilityai/stable-code-instruct-3b",      family="stability", dtype="float16"),
}
N_BLOCKS = 42   # 함수 이름 504개 = 12개씩 42묶음
SEED = 42
DIRECTIONS = (Notation.CAMEL, Notation.SNAKE)


@dataclass
class Job:
    step: str                 # results/ 아래 폴더 (예: "step5/cause")
    conditions: list[Condition]
    run_kwargs: dict          # harness.run() 에 넘길 인자 (mode, max_new_tokens, ...)
    rq: str


def preceding(n_compliant: int, block: int) -> PrecedingCode:
    """선행 코드: 함수 12개 중 n_compliant 개가 지침을 따르고, 이름은 묶음 block 에서 가져온다."""
    return PrecedingCode(n_compliant=n_compliant, n_functions=12,
                         composition=Composition.POOL, pool_block=block)


def instruction(target: Notation) -> Instruction:
    """지침: target 표기로 함수 이름을 지으라는 긍정형 지시."""
    return Instruction(form=InstructionForm.POSITIVE, target_notation=target)


# ── 실행 ──────────────────────────────────────────────────────────────────

def _parse_blocks(text: str | None) -> list[int]:
    if not text:
        return list(range(N_BLOCKS))
    out: list[int] = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return sorted(set(out))


def _check_versions() -> None:
    """개입이 transformers 의 KV 캐시 자료구조를 직접 편집하므로, 고정 버전과 다르면 멈춘다."""
    import accelerate
    import torch
    import transformers

    want = {}
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if "==" in line:
            k, v = line.split("==")
            want[k.strip()] = v.strip()
    have = {"torch": torch.__version__.split("+")[0],
            "transformers": transformers.__version__,
            "accelerate": accelerate.__version__}
    for k, v in have.items():
        print(f"  {k:<13} 요구 {want.get(k)}  /  지금 {v}")
    bad = [k for k, v in have.items() if want.get(k) not in (None, v)]
    if bad:
        sys.exit("버전이 requirements.txt 와 다릅니다: " + ", ".join(bad)
                 + "\n  pip install -r requirements.txt 로 맞추거나, 알고 진행하려면 --ignore-versions")
    print("  GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "없음")


def main(build: Callable[[ModelSpec, list[int]], list[Job]], doc: str | None) -> None:
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=[*MODELS, "all"],
                    help="돌릴 모델. all 이면 네 모델을 차례로 돌린다")
    ap.add_argument("--results", type=Path, default=Path("reproduced"),
                    help="결과를 쓸 폴더 (기본 reproduced/)")
    ap.add_argument("--blocks", default=None,
                    help="일부 묶음만 돌린다. 예: 0-9 또는 0,5,7 (기본 0-41 전부)")
    ap.add_argument("--dry-run", action="store_true",
                    help="모델을 올리지 않고 조건 수와 이미 있는 결과 수만 센다")
    ap.add_argument("--ignore-versions", action="store_true",
                    help="torch·transformers·accelerate 버전이 달라도 진행한다")
    args = ap.parse_args()

    blocks = _parse_blocks(args.blocks)
    keys = list(MODELS) if args.model == "all" else [args.model]

    if not args.dry_run and not args.ignore_versions:
        _check_versions()

    for key in keys:
        model = MODELS[key]
        jobs = build(model, blocks)
        todo = [(job, c) for job in jobs for c in job.conditions
                if not result_path(c, step=job.step, results_dir=args.results).exists()]
        total = sum(len(job.conditions) for job in jobs)
        detail = " · ".join(f"{job.step} {len(job.conditions)}" for job in jobs)
        print(f"[{key}] 조건 {total}개 ({detail}) — 이미 있음 {total - len(todo)}, 남음 {len(todo)}"
              f"  → {args.results}/")
        if args.dry_run or not todo:
            continue

        import torch

        from harness import run
        from harness.model import load_model

        handle = load_model(model)
        t0 = time.time()
        for i, (job, c) in enumerate(todo, 1):
            out = run(c, handle=handle, **job.run_kwargs)
            save_result(ResultRecord(condition=out.condition, metrics=out.metrics,
                                     step=job.step, rq=job.rq),
                        results_dir=args.results)
            if i % 25 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"  [{i}/{len(todo)}] {job.step} · {el / 60:.0f}분 경과"
                      f" · 남은 예상 {el / i * (len(todo) - i) / 60:.0f}분", flush=True)
        del handle
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
