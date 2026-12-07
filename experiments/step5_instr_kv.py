"""step5 — 지침 구간의 Key·Value 치환 (RQ2 · 그림 3(나), 그림 2 빨간 파선)

측정 방식  teacher forcing 로그확률. 생성하지 않는다 (방식은 step3 과 같고 치환 대상만 지침 구간).
조건       처치  지침 지시어의 K·V 를 반대 지시어(camel ↔ snake)의 것으로 덮는다
                 지침 방향 2 × 묶음 42 = 모델당 84개 → results/step5/cause/   336개
           통제  같은 지시어로 다시 덮는다 (치환 자체의 효과를 빼기 위함), Key / Value / Key+Value
                 지침 방향 2 × 묶음 42 = 모델당 84개 → results/step5/control/ 336개

예:
  python experiments/step5_instr_kv.py --model qwen
"""

from common import DIRECTIONS, SEED, Job, main, instruction, preceding
from harness.conditions import Condition, Intervention, InterventionKind


def cond(model, target, block, donor):
    kinds = None if donor == "opposite" else ("key", "value", "key_value")
    return Condition(model=model, preceding=preceding(6, block),
                     instruction=instruction(target),
                     intervention=Intervention(kind=InterventionKind.KEY_VALUE, layers="sweep",
                                               donor=donor, target="instruction", kinds=kinds),
                     token_unit="mean", seed=SEED)


def build(model, blocks):
    treat = [cond(model, t, b, "opposite") for t in DIRECTIONS for b in blocks]
    control = [cond(model, t, b, "self") for b in blocks for t in DIRECTIONS]
    return [Job("step5/cause", treat, dict(), "RQ2"),
            Job("step5/control", control, dict(), "RQ2")]


if __name__ == "__main__":
    main(build, __doc__)
