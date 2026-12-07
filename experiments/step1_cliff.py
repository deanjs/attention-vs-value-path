"""step1 — 선행 코드의 위반 수에 따른 지침 준수율 (RQ1 · 그림 1)

측정 방식  실제 생성 (greedy, temperature 0). 모델이 새로 쓴 첫 함수 이름의 표기를 판정한다.
조건       지침 방향 2 (camelCase / snake_case) × 선행 코드의 준수 함수 수 13 (0~12) × 묶음 42
           = 모델당 1,092개
결과       results/step1/  4,368개 (4모델)

생성 방식은 논문 결과가 실제로 만들어진 그대로 둔다.
  Qwen2.5-Coder · StableCode   접두 없이 자유 생성, 최대 100토큰
  DeepSeek-Coder · Llama-3.2   응답 자리를 "def "(끝 공백 포함)로 채운 뒤 생성, 최대 20토큰

예:
  python experiments/step1_cliff.py --model qwen
  python experiments/step1_cliff.py --model all --dry-run
"""

from common import DIRECTIONS, SEED, Job, main, instruction, preceding
from harness.conditions import Condition


def build(model, blocks):
    conditions = [Condition(model=model, preceding=preceding(nc, b),
                            instruction=instruction(t), seed=SEED)
                  for t in DIRECTIONS for nc in range(13) for b in blocks]
    if model.family in ("deepseek", "llama"):
        gen = dict(max_turns=1, max_new_tokens=20, forced_prefix="def ")
    else:
        gen = dict(max_turns=1, max_new_tokens=100)
    return [Job("step1", conditions, gen, "RQ1")]


if __name__ == "__main__":
    main(build, __doc__)
