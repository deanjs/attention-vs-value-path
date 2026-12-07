"""step6 — 잔차 조향과 어텐션 증폭 (RQ3 · 그림 4)

선행 코드 12개가 모두 지침을 위반하는(준수 0) 조건에서, 두 가지 개입으로 지침 준수가 회복되는지 본다.
  잔차 조향    step3 에서 Value 순효과가 가장 큰 층의 잔차에 방향 벡터 d = h̄(준수) − h̄(위반) 를
               α ∈ {1, 2, 4, 8} 배로 더한다
  어텐션 증폭  지침 구간(지시어 / 지침 전체)의 어텐션 비중을 ψ* ∈ {0.1, 0.3} 으로 높인다 (전 층)
조건 9개 (무개입 1 + 조향 4 + 증폭 4) × 묶음 42 = 모델당 378개를 두 방식으로 잰다.

측정 방식  teacher forcing 로그확률 → results/step6/steer/    1,512개 (그림 4(나))
           실제 생성 ("def " 뒤 최대 24토큰) → results/step6/generate/ 1,512개 (그림 4(가))

예:
  python experiments/step6_steer.py --model qwen
"""

from common import SEED, Job, main, instruction, preceding
from harness.conditions import Condition, Intervention, InterventionKind, Notation

PEAK = {"qwen": 25, "deepseek": 20, "llama": 15, "stability": 18}   # step3 의 Value 순효과 최대 층
ALPHAS = (1.0, 2.0, 4.0, 8.0)
SPANS = ("rule_word", "instruction")
PSIS = (0.1, 0.3)


def build(model, blocks):
    conditions = []
    for b in blocks:
        base = dict(model=model, preceding=preceding(0, b),
                    instruction=instruction(Notation.CAMEL), seed=SEED, tag="cliff")
        conditions.append(Condition(**base, intervention=Intervention()))
        for a in ALPHAS:
            conditions.append(Condition(**base, intervention=Intervention(
                kind=InterventionKind.VALUE_ADD, layers=[PEAK[model.family]],
                strength=a, steer_source="code_contrast")))
        for span in SPANS:
            for psi in PSIS:
                conditions.append(Condition(**base, intervention=Intervention(
                    kind=InterventionKind.ATTENTION_AMPLIFY, layers="all", amplify=psi, span=span)))
    return [Job("step6/steer", conditions, dict(mode="steer"), "RQ3"),
            Job("step6/generate", conditions, dict(mode="steer_generate", max_new_tokens=24), "RQ3")]


if __name__ == "__main__":
    main(build, __doc__)
