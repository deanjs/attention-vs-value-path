"""step3 — 선행 코드의 Key·Value 치환 (RQ2 · 그림 3(가), 그림 2 회색 파선)

측정 방식  teacher forcing 로그확률. 생성하지 않는다. 프롬프트 + "def " 뒤에 고정 후보
           removeDuplicates / remove_duplicates 를 넣어 로그확률 차 S 를 잰다.
           위반 함수의 K·V 를 공여 함수의 K·V 평균으로 바꾼 뒤 S 가 얼마나 되돌아오는지(R)를
           층마다 · Key / Value / Key+Value 별로 잰다 (조건 하나 = 전 층 sweep).
조건       공여 3 (준수 함수 / 무관 camel / 무관 snake) × 묶음 42 = 모델당 126개
결과       results/step3/  504개

예:
  python experiments/step3_code_kv.py --model qwen
"""

from common import SEED, Job, main, instruction, preceding
from harness.conditions import Condition, Intervention, InterventionKind, Notation

DONORS = ("compliant", "unrelated_camel", "unrelated_snake")


def build(model, blocks):
    conditions = [Condition(model=model, preceding=preceding(6, b),
                            instruction=instruction(Notation.CAMEL),
                            intervention=Intervention(kind=InterventionKind.KEY_VALUE, layers="sweep",
                                                      donor=donor, target="code"),
                            token_unit="mean", seed=SEED)
                  for donor in DONORS for b in blocks]
    return [Job("step3", conditions, dict(), "RQ2")]


if __name__ == "__main__":
    main(build, __doc__)
