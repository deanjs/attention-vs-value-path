"""step4 — 지침 구간의 어텐션 비중 (RQ2 · 그림 2)

측정 방식  어텐션 관측. 생성하지 않고 프롬프트 + "def " 를 한 번 순전파해, 함수 이름 직전 위치에서
           지침 구간이 받는 어텐션을 층마다 잰다.
조건       선행 코드 준수 6 / 위반 6, 지침 방향 2 × 묶음 42 = 모델당 84개
결과       results/step4/  336개

예:
  python experiments/step4_instr_attention.py --model qwen
"""

from common import DIRECTIONS, SEED, Job, main, instruction, preceding
from harness.conditions import Condition


def build(model, blocks):
    conditions = [Condition(model=model, preceding=preceding(6, b),
                            instruction=instruction(t), seed=SEED)
                  for t in DIRECTIONS for b in blocks]
    return [Job("step4", conditions, dict(mode="observe"), "RQ2")]


if __name__ == "__main__":
    main(build, __doc__)
