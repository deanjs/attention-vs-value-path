"""step2 — 선행 코드 구간의 어텐션 비중 (RQ2 · 본문 서술)

측정 방식  어텐션 관측. 생성하지 않고 프롬프트 + "def " 를 한 번 순전파해, 함수 이름 직전 위치에서
           각 구간(지침 · 준수 함수 · 위반 함수 …)이 받는 어텐션을 층마다 잰다.
조건       선행 코드 준수 6 / 위반 6, 지침 camelCase × 묶음 42 × 배치 시드 2 (42 / 67) = 모델당 84개
결과       results/step2/  334개 (시드 67 의 Qwen·StableCode 묶음 0 이 하나씩 빠져 있다)

예:
  python experiments/step2_code_attention.py --model qwen
"""

from common import Job, main, instruction, preceding
from harness.conditions import Condition, Intervention, Notation


def build(model, blocks):
    conditions = [Condition(model=model, preceding=preceding(6, b),
                            instruction=instruction(Notation.CAMEL),
                            intervention=Intervention(), seed=seed)
                  for seed in (42, 67) for b in blocks]
    return [Job("step2", conditions, dict(mode="observe"), "RQ2")]


if __name__ == "__main__":
    main(build, __doc__)
