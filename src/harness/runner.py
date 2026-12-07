"""단일 진입점 — run(condition).

모든 실험이 이 함수 하나를 통과한다. RQ별 분기는 여기 없고, 조건 축의 값에 따라
각 단계가 다르게 동작할 뿐이다.

파이프라인 단계는 아래 PIPELINE에 고정한다. step 0(하네스 골격)에서는 각 단계의
**인터페이스만** 확정하고, 실제 로직은 대응하는 step에서 채운다. 아직 채워지지
않은 단계는 어느 step이 구현하는지를 담아 NotImplementedError를 던진다 —
"조건 스키마 → 단계 → 채움 주체"의 대응이 코드에서 바로 드러나도록.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Optional

from .conditions import Condition, InterventionKind, Notation
from .intervention import UNDECIDABLE_GAP, effect_size, is_undecidable
from .metrics import Metrics
from .model import ModelHandle
import re

from .naming import classify_name, first_function_name
from .prompt import (
    _STYLE,
    _lang,
    build_instruction_text,
    build_preceding_code,
    first_user_message,
    instruction_notation_spans,
    NEUTRAL_INSTRUCTION_WORD,
    next_user_message,
    notation_word,
    preceding_specs,
    render_preceding,
    unrelated_specs,
    user_message_with_preceding,
)
from .tasks import GENERATION_TASKS

# 생성 함수 타입: 메시지 목록 → 새로 생성된 텍스트.
GenerateFn = Callable[[list], str]

# 파이프라인 단계와 그것을 채우는 step. 골격에서 이 대응이 계약이다.
PIPELINE: tuple[tuple[str, str, str], ...] = (
    # (단계 키, 설명, 채우는 step)
    ("build_preceding", "선행 코드 구성 (준수 개수·클론/개별·합성/실제)", "step A / step 3·4"),
    ("build_instruction", "지침 문장 구성 (긍정/부정·목표 표기·닫힌 후보)", "step A / step 5"),
    ("build_prompt", "선행 코드 + 지침 + 생성 과제를 프롬프트로 조립", "step A"),
    ("measure_generation", "생성 후 첫 함수 표기 측정 → 준수율", "step A / step 5"),
    ("measure_attention", "구간별 어텐션·‖v‖·‖av‖·v 코사인 관측", "step B / step 6"),
    ("apply_intervention", "Key/Value 치환 또는 어텐션 증폭 훅 적용", "step C / step 1"),
    ("measure_preference", "고정 후보 두 이름의 준수 선호 점수", "step C / step 1"),
)


@dataclass
class RunOutput:
    condition: Condition
    metrics: Metrics


class StageNotImplemented(NotImplementedError):
    """아직 채워지지 않은 파이프라인 단계. 어느 step이 구현하는지 메시지에 담는다."""

    def __init__(self, stage_key: str) -> None:
        owner = next((o for k, _d, o in PIPELINE if k == stage_key), "?")
        super().__init__(
            f"파이프라인 단계 '{stage_key}'는 아직 골격(step 0)이다. "
            f"이 단계는 {owner}에서 구현한다."
        )
        self.stage_key = stage_key


def run(
    condition: Condition,
    handle: Optional[ModelHandle] = None,
    *,
    mode: str = "generate",
    generate_fn: Optional[GenerateFn] = None,
    max_new_tokens: int = 256,
    max_turns: Optional[int] = None,
    forced_prefix: Optional[str] = None,
) -> RunOutput:
    """조건 하나를 실행한다.

    라우팅은 조건 축과 측정 모드에서 결정한다(스크립트 분기 아님).
      - mode='generate' : 생성 후 표기 측정(step A). 개입이 있으면 개입 경로(미구현).
      - mode='observe'  : 개입 없이 이름 생성 시점 query를 구간별로 관측(step B).

    생성은 handle.chat_generate 또는 주입한 generate_fn을 쓴다
    (후자는 모델 없이 파이프라인을 테스트하기 위한 seam).

    forced_prefix: 주면 assistant 자리를 그 문자열로 채우고 이어서 생성한다("def ").
      자유 생성은 모델이 설명·모듈 재출력부터 시작해 토큰 한도 안에 새 함수 이름에
      닿지 못할 수 있고, 그때 이름 추출기가 재출력된 선행 이름을 집는다. 접두를
      강제하면 다음 토큰이 곧 이름이라 그 경로가 사라진다(§7 조용한 실패 금지).
    """
    if mode == "observe":
        return _run_observation(condition, handle)
    if mode == "intervene_generate":
        # 생성 기반 개입(step C 보강): 치환 후 실제로 생성해 표기 회복을 본다
        return _run_intervention_generate(condition, handle, max_new_tokens)
    if mode == "vcosine":
        # 관측 측(step 1): 같은 이름 camel/snake v의 층별 코사인 궤적
        return _run_cosine_sweep(condition, handle)
    if mode == "steer_generate":
        # 처방을 건 채로 **실제 이름을 생성**해 본다(점수 회복이 진짜인지 눈으로 확인).
        return _run_steer_generate(condition, handle, max_new_tokens)
    if mode == "steer" or condition.intervention.kind in (InterventionKind.VALUE_ADD,
                                                          InterventionKind.ATTENTION_AMPLIFY):
        # 처방(step6). 개입 종류로도 오지만, **무개입 하한선**은 mode='steer'로 부른다
        # (같은 교사강제 점수로 재야 비교가 성립한다 — 생성 경로로 새면 안 된다).
        return _run_steer(condition, handle)
    if mode == "kv_diagnose":
        # 진단: 평균 덮어쓰기가 Key를 Value보다 불리하게 망가뜨리는가(점수 안 매김, 가볍다)
        return _run_kv_diagnostics(condition, handle)
    if mode != "generate":
        raise ValueError(
            f"알 수 없는 mode: {mode!r} "
            "(generate|observe|intervene_generate|vcosine|kv_diagnose|steer|steer_generate)"
        )
    if condition.intervention.kind is not InterventionKind.NONE:
        # 개입 경로(step C): KV 치환으로 준수 선호도 회복 측정
        return _run_intervention(condition, handle)
    return _run_generation(condition, handle, generate_fn, max_new_tokens, max_turns,
                           forced_prefix)


def _run_intervention(condition: Condition, handle: Optional[ModelHandle]) -> RunOutput:
    """개입 경로(step C) — L25 KV를 준수 값으로 치환해 준수 선호도 회복을 잰다.

    세 상태의 준수 선호 점수 S(clean/baseline/intervened)와 회복률을 얻는다.
    donor: 'compliant'(같은 이름 준수판) / 'unrelated_camel' / 'unrelated_snake'(통제).
    """
    if handle is None:
        raise ValueError("개입에는 handle이 필요하다 (모델 내부 접근)")

    iv = condition.intervention
    if iv.is_sweep or iv.kinds:
        # 여러 방식(key/value/key_value)을 한 번에 재거나 전 층을 훑는 경로.
        # 프롬프트를 한 번만 forward하고 캐시를 재사용하므로 방식이 늘어도 비용이 적다.
        return _run_intervention_sweep(condition, handle)
    layers = list(iv.layers)
    if len(layers) != 1:
        # 조용한 오작동 금지: 예전에는 목록을 줘도 **첫 층만** 돌고 나머지는 조용히 버려졌다.
        # 파일명에는 그 첫 층만 남아 "여러 층을 쟀다"고 오해하기 쉽다.
        raise ValueError(
            f"단일 층 개입에는 층을 하나만 준다 (받음: {layers}). "
            "여러 층을 재려면 층마다 조건을 따로 만들거나 layers='sweep'을 쓴다."
        )
    layer = layers[0]
    instr_target = iv.target == "instruction"
    setup = _preference_setup_instruction(condition) if instr_target else _preference_setup(condition)
    span_kind = "literal" if instr_target else "def_name"

    out = handle.intervene_preference(
        setup["viol_messages"], setup["comp_messages"],
        viol_names=setup["viol_names"], donor_names=setup["donor_names"],
        candidate_compliant=setup["candidate_compliant"],
        candidate_violation=setup["candidate_violation"],
        layer=layer, kind=iv.kind.value, donor_messages=setup["donor_messages"],
        token_unit=condition.token_unit, span_kind=span_kind,
    )

    metrics = Metrics(
        compliance_preference=out["S_int"],
        extra={
            "mode": "intervene",
            "intervention_target": iv.target,
            "donor": setup["donor_kind"],
            "target": setup["target"].value,
            "S_clean": out["S_clean"],
            "S_base": out["S_base"],
            # 영향력(회복률 분모)과 판정 가능 여부를 결과에 남긴다 — 집계 단계에서
            # 어떤 조건이 왜 빠졌는지 파일만 보고 알 수 있어야 한다.
            "gap": effect_size(out["S_clean"], out["S_base"]),
            "undecidable": is_undecidable(out["S_clean"], out["S_base"]),
            "undecidable_gap_min": UNDECIDABLE_GAP,
            "S_int": out["S_int"],
            "recovery": out["recovery"],
            "layer": out["layer"],
            "kind": out["kind"],
            "n_substituted_tokens": out["n_substituted_tokens"],
            "skipped_names": out["skipped_names"],
            "viol_names": setup["viol_names"],
            "donor_names": setup["donor_names"],
        },
    )
    return RunOutput(condition=condition, metrics=metrics)


def _run_kv_diagnostics(condition: Condition, handle: Optional[ModelHandle]) -> RunOutput:
    """진단 경로 — 평균 덮어쓰기가 Key를 Value보다 불리하게 만드는지 층별로 잰다.

    개입 경로(`_run_intervention_sweep`)와 **완전히 같은 입력**을 쓴다. 다른 점은 점수를
    매기지 않고 공여 값의 성질만 본다는 것뿐이라, 전 층 스윕보다 훨씬 가볍다.
    개입 대상이 'instruction'이면 지침 지시어를, 아니면 선행 코드 이름을 본다.
    """
    if handle is None:
        raise ValueError("진단에는 handle이 필요하다 (모델 내부 접근)")

    instr_target = condition.intervention.target == "instruction"
    setup = _preference_setup_instruction(condition) if instr_target else _preference_setup(condition)
    span_kind = "literal" if instr_target else "def_name"

    out = handle.kv_substitution_diagnostics(
        setup["viol_messages"], setup["comp_messages"],
        viol_names=setup["viol_names"], donor_names=setup["donor_names"],
        candidate_compliant=setup["candidate_compliant"],
        candidate_violation=setup["candidate_violation"],
        donor_messages=setup["donor_messages"],
        token_unit=condition.token_unit, span_kind=span_kind,
    )

    metrics = Metrics(
        per_layer={int(L): v for L, v in out["per_layer"].items()},
        extra={
            "mode": "kv_diagnose",
            "intervention_target": condition.intervention.target,
            "donor": setup["donor_kind"],
            "target": setup["target"].value,
            "S_clean": out["S_clean"],
            "S_base": out["S_base"],
            "gap": effect_size(out["S_clean"], out["S_base"]),
            "undecidable": is_undecidable(out["S_clean"], out["S_base"]),
            "position_offsets": out["position_offsets"],
            "position_offset_abs_mean": out["position_offset_abs_mean"],
            "donor_piece_counts": out["donor_piece_counts"],
            "target_piece_counts": out["target_piece_counts"],
            "n_substituted_tokens": out["n_substituted_tokens"],
            "skipped_names": out["skipped_names"],
            "viol_names": setup["viol_names"],
            "donor_names": setup["donor_names"],
        },
    )
    return RunOutput(condition=condition, metrics=metrics)


# 모델·층·출처가 같으면 조향 방향은 한 번만 만든다(무거운 추출을 조건마다 반복하지 않도록).
_STEER_VEC: dict = {}


def _steer_samples(condition: Condition, n_blocks: int = 8) -> list:
    """조향 방향 추출용 표본 — 여러 묶음의 선행을 전부 camel / 전부 snake로 렌더한 프롬프트쌍."""
    from dataclasses import replace as _replace
    system = build_instruction_text(condition)
    samples = []
    for b in range(n_blocks):
        c_b = _replace(condition, preceding=_replace(condition.preceding, pool_block=b))
        specs = preceding_specs(c_b)
        cam = render_preceding([(sp, Notation.CAMEL) for sp, _ in specs])
        sna = render_preceding([(sp, Notation.SNAKE) for sp, _ in specs])
        samples.append({
            "camel_messages": [{"role": "system", "content": system},
                               {"role": "user", "content": user_message_with_preceding(c_b, cam)}],
            "snake_messages": [{"role": "system", "content": system},
                               {"role": "user", "content": user_message_with_preceding(c_b, sna)}],
            "camel_names": [sp.name(Notation.CAMEL) for sp, _ in specs],
            "snake_names": [sp.name(Notation.SNAKE) for sp, _ in specs],
        })
    return samples


def _spotlight_span_positions(handle, messages, condition: Condition,
                              forced_prefix: str = "def ") -> list[int]:
    """Spotlight가 밀어 올릴 토큰 자리.

    span="rule_word"   : 규칙문 지시어만 — step5에서 값을 바꾼 자리와 **정확히 같다**
    span="instruction" : 지침 문장 전체 — 원 논문 정의

    못 찾으면 예외. 빈 스팬으로 돌리면 "개입했는데 효과 없음"으로 조용히 남는다.
    """
    from .attention_probe import find_char_spans, locate_token_spans
    from .model import _locate_target_tokens

    tok = handle.tokenizer
    text = tok.apply_chat_template(messages, tokenize=False,
                                   add_generation_prompt=True) + forced_prefix
    enc = tok(text, return_tensors="pt", return_offsets_mapping=True, add_special_tokens=False)
    offsets = [tuple(o) for o in enc["offset_mapping"][0].tolist()]

    span = condition.intervention.span
    if span == "rule_word":
        word = notation_word(condition.instruction.token_notation)
        pos = [p for lst in _locate_target_tokens(text, offsets, [word], "literal") for p in lst]
        what = f"규칙문 지시어 {word!r}"
    else:
        instruction_text = build_instruction_text(condition)
        char_spans = {"instruction": find_char_spans(text, [instruction_text])}
        pos = list(locate_token_spans(offsets, char_spans)["instruction"])
        what = "지침 문장 전체"
    if not pos:
        raise ValueError(
            f"Spotlight 스팬을 프롬프트에서 찾지 못했다 ({what}). "
            "chat 템플릿이 문장을 변형했을 수 있다."
        )
    return pos


def _run_steer(condition: Condition, handle: Optional[ModelHandle]) -> RunOutput:
    """처방 경로(step6) — 값 조향(CAA식) / Spotlight 어텐션 조향으로 준수 회복을 잰다.

    출발점은 **절벽 조건**(지침은 camel, 선행은 전부 위반). 교사강제 준수 선호 점수의
    회복률 = (S_개입 − S_기준)/(S_깨끗 − S_기준).
    """
    if handle is None:
        raise ValueError("처방(step6)에는 handle이 필요하다 (모델 내부 접근)")
    from . import steer as steer_mod

    iv = condition.intervention
    setup = _preference_setup(condition)       # 코드 타깃 절벽 — viol/comp/후보를 재사용
    common = dict(cand_comp=setup["candidate_compliant"], cand_viol=setup["candidate_violation"])
    detail: dict = {}

    if iv.kind is InterventionKind.VALUE_ADD:
        layers = list(iv.layers)
        if len(layers) != 1:
            # B에서 겪은 실수 재발 방지 — 목록을 주면 조용히 첫 층만 쓰던 문제.
            raise ValueError(
                f"값 조향에는 층을 하나만 준다 (받음: {layers}). 층마다 조건을 따로 만든다."
            )
        layer = layers[0]
        # 방향을 뽑는 층과 주입하는 층은 다를 수 있다.
        #   같으면  → "이 층에 밀면 되나"
        #   다르면  → "방향 자체가 층 특이적인가"(맞는 층 방향을 엉뚱한 층에 주입)
        src_layer = iv.steer_layer if iv.steer_layer is not None else layer
        key = (condition.model.name, src_layer, iv.steer_source)
        if key not in _STEER_VEC:
            _STEER_VEC[key] = steer_mod.build_steer_vector(handle, _steer_samples(condition), src_layer)
        vec, vec_meta = _STEER_VEC[key]
        detail["steer_vector"] = vec_meta       # 무엇으로 만든 방향인지 결과에 남긴다
        detail["steer_from_layer"] = src_layer
        res = steer_mod.steer_preference(handle, setup["viol_messages"], setup["comp_messages"],
                                         kind="value_add", layer=layer,
                                         strength=iv.strength, steer_vec=vec, **common)
    elif iv.kind is InterventionKind.ATTENTION_AMPLIFY:
        pos = _spotlight_span_positions(handle, setup["viol_messages"], condition)
        res = steer_mod.steer_preference(handle, setup["viol_messages"], setup["comp_messages"],
                                         kind="spotlight", psi_target=iv.amplify,
                                         span_positions=pos, **common)
    elif iv.kind is InterventionKind.NONE:
        res = steer_mod.steer_preference(handle, setup["viol_messages"], setup["comp_messages"],
                                         kind="none", **common)
    else:
        raise ValueError(f"step6가 지원하지 않는 개입: {iv.kind.value}")

    extra = {
        "mode": "steer",
        "method": iv.kind.value,
        "span": iv.span,
        "strength": iv.strength,
        "psi_target": iv.amplify,
        "steer_source": iv.steer_source,
        "steer_layer": iv.steer_layer,
        "n_compliant": condition.preceding.n_compliant,
        "target": condition.instruction.target_notation.value,
        "tag": condition.tag,
    }
    extra.update(res)
    extra.update(detail)
    return RunOutput(condition=condition,
                     metrics=Metrics(compliance_preference=res["S_int"], extra=extra))


def _run_steer_generate(condition: Condition, handle: Optional[ModelHandle],
                        max_new_tokens: int) -> RunOutput:
    """처방을 건 채로 실제 이름을 생성한다 — 점수만 오르고 **이름이 깨지지 않았는지** 확인.

    선호 점수는 위가 막혀 있지 않아 세게 밀수록 계속 오른다. 그래서 점수만으로는
    "되살아났다"고 말할 수 없다. 실제로 나온 이름의 표기와 건전성을 함께 본다.
    """
    if handle is None:
        raise ValueError("생성 검증에는 handle이 필요하다")
    from . import steer as steer_mod

    iv = condition.intervention
    setup = _preference_setup(condition)
    kwargs: dict = {}
    if iv.kind is InterventionKind.VALUE_ADD:
        layers = list(iv.layers)
        if len(layers) != 1:
            raise ValueError(f"값 조향에는 층을 하나만 준다 (받음: {layers})")
        layer = layers[0]
        src_layer = iv.steer_layer if iv.steer_layer is not None else layer
        key = (condition.model.name, src_layer, iv.steer_source)
        if key not in _STEER_VEC:
            _STEER_VEC[key] = steer_mod.build_steer_vector(handle, _steer_samples(condition), src_layer)
        kwargs = dict(kind="value_add", layer=layer, strength=iv.strength,
                      steer_vec=_STEER_VEC[key][0])
    elif iv.kind is InterventionKind.ATTENTION_AMPLIFY:
        kwargs = dict(kind="spotlight", psi_target=iv.amplify,
                      span_positions=_spotlight_span_positions(handle, setup["viol_messages"], condition))
    elif iv.kind is InterventionKind.NONE:
        kwargs = dict(kind="none")
    else:
        raise ValueError(f"생성 검증이 지원하지 않는 개입: {iv.kind.value}")

    out = steer_mod.steer_generate(handle, setup["viol_messages"],
                                   max_new_tokens=max_new_tokens, **kwargs)
    lang = condition.preceding.repo_lang or condition.preceding.lang or "python"
    name = first_function_name(out["text"], lang)
    health = steer_mod.name_health(name)
    target = condition.instruction.target_notation.value
    notation = classify_name(name) if name else "other"

    return RunOutput(condition=condition, metrics=Metrics(
        compliance_rate=1.0 if notation == target else 0.0,
        extra={
            "mode": "steer_generate",
            "method": iv.kind.value,
            "layer": (list(iv.layers)[0] if iv.kind is InterventionKind.VALUE_ADD else None),
            "strength": iv.strength,
            "psi_target": iv.amplify,
            "span": iv.span,
            "target": target,
            "generated_text": out["text"],
            "name": name,
            "notation": notation,
            "compliant": notation == target,
            "name_ok": health["ok"],          # 이름이 멀쩡한가
            "name_reason": health["reason"],  # 안 멀쩡하면 왜
            "name_length": health.get("length"),
        }))


def _preference_setup(condition: Condition) -> dict:
    """개입(선호) 입력 구성 — 단일 층(step C)과 전 층 스윕(step 1)이 공유.

    선행 위반/준수 텍스트, 치환 대상 위반 이름과 그 공여판, 고정 후보 두 이름, donor
    종류에 따른 공여 메시지(무관 코드 통제 포함)를 한 번에 만든다. 층·kind만 호출부가
    바꾼다. 반환 키는 intervene_preference(_sweep)의 인자와 그대로 맞물린다.
    """
    target = condition.instruction.target_notation
    violation = condition.instruction.violation_notation

    specs = preceding_specs(condition)                     # [(TaskSpec, 표기)]
    viol_text = render_preceding(specs)                    # 실제(위반 포함) 선행
    comp_text = render_preceding([(s, target) for s, _ in specs])  # 준수(clean) 선행

    # 치환 대상 = 위반 표기 이름들. 공여(compliant)는 같은 이름의 준수판.
    viol_specs = [s for s, nt in specs if nt == violation]
    viol_names = [s.name(violation) for s in viol_specs]
    donor_names = [s.name(target) for s in viol_specs]

    system = build_instruction_text(condition)

    def msgs(preceding_text):
        return [{"role": "system", "content": system},
                {"role": "user", "content": user_message_with_preceding(condition, preceding_text)}]

    # 생성 대상의 준수판/위반판 = 고정 후보 두 이름
    gt = GENERATION_TASKS[0]
    cand_compliant, cand_violation = gt.name(target), gt.name(violation)

    # donor 종류 → 무관 코드 통제면 별도 공여 메시지·이름
    donor_kind = condition.intervention.donor or "compliant"
    donor_messages = None
    if donor_kind.startswith("unrelated"):
        un = Notation.CAMEL if donor_kind.endswith("camel") else Notation.SNAKE
        u_specs = unrelated_specs(condition, len(viol_specs))
        donor_names = [s.name(un) for s in u_specs]
        donor_messages = msgs(render_preceding([(s, un) for s in u_specs]))

    return {
        "viol_messages": msgs(viol_text),
        "comp_messages": msgs(comp_text),
        "viol_names": viol_names,
        "donor_names": donor_names,
        "candidate_compliant": cand_compliant,
        "candidate_violation": cand_violation,
        "donor_messages": donor_messages,
        "donor_kind": donor_kind,
        "target": target,
    }


def _preference_setup_instruction(condition: Condition) -> dict:
    """step5 개입 입력 — 치환 대상이 **지침 지시어 토큰**, 공여가 **반대 지침**(RQ3 인과).

    stepC(_preference_setup)와 같은 반사실 KV 치환 구조를 쓰되, 딱 두 곳만
    바꾼다:
      - 치환 대상: 선행 코드 이름 → 지침의 표기 지시어 단어("camelCase"/"snake_case").
      - donor: 같은 이름 준수판 → **선행은 그대로 두고 지침만 반대 표기로** 렌더한 프롬프트.

    S = logP(target 이름) − logP(violation 이름). 세 상태:
      - base(viol_messages) : 조건 지침 그대로            → S_base
      - opp (comp_messages) : 반대 지침 그대로(천장 기준) → S_clean
      - int                 : base 텍스트인데 지시어 KV만 반대 지침값으로 치환
    전이율 = (S_int − S_base)/(S_clean − S_base) = recovery_rate(S_clean, S_base, S_int).
    """
    target = condition.instruction.target_notation
    violation = condition.instruction.violation_notation

    # 선행은 두 프롬프트가 공유(같은 seed·블록·구성). 지침만 목표 표기를 뒤집는다.
    opp_instruction = replace(condition.instruction, target_notation=violation)
    opp_condition = replace(condition, instruction=opp_instruction)

    preceding_text = build_preceding_code(condition)
    base_system = build_instruction_text(condition)       # 조건 지침 (예: camel)
    opp_system = build_instruction_text(opp_condition)     # 반대 지침 (예: snake)

    def msgs(system):
        return [{"role": "system", "content": system},
                {"role": "user", "content": user_message_with_preceding(condition, preceding_text)}]

    # 치환 대상 = 각 지침 rule 문장의 지시어 단어(literal 첫 등장).
    viol_names = [notation_word(condition.instruction.token_notation)]  # "camelCase"

    # 공여(무엇을 덮어넣을 것인가) — 통제 조건을 여기서 표현한다.
    #   opposite       : 반대 지침의 지시어      → 처치. 전이가 커야 정상
    #   self           : **같은 지침의 같은 지시어** → 자기 통제.
    #                    정보는 하나도 새로 들어가지 않고 "덮어쓰는 행위"만 남는다. 전이 ≈ 0이어야 정상
    #   unrelated_word : 같은 지침의 무관한 단어("project") → 음성 통제.
    #                    표기와 무관한 내용을 덮는다. 전이 ≈ 0이어야 정상
    # step3(코드)에서 이 '덮어쓰기 자체의 교란'이 회복률의 절반 이상을 차지했다.
    # 통제 없이 잰 전이율은 그 교란을 포함한 **상한**이다.
    donor_kind = condition.intervention.donor or "opposite"
    if donor_kind == "opposite":
        donor_messages = None                          # donor_cache = comp_cache(반대 지침)
        donor_names = [notation_word(opp_instruction.token_notation)]
    elif donor_kind == "self":
        donor_messages = msgs(base_system)             # 같은 지침을 한 번 더 forward
        donor_names = [notation_word(condition.instruction.token_notation)]
    elif donor_kind == "unrelated_word":
        donor_messages = msgs(base_system)
        donor_names = [NEUTRAL_INSTRUCTION_WORD]
    else:
        raise ValueError(
            f"지침 개입의 공여 종류가 올바르지 않다: {donor_kind!r} "
            "(opposite | self | unrelated_word)"
        )

    gt = GENERATION_TASKS[0]
    cand_compliant, cand_violation = gt.name(target), gt.name(violation)

    return {
        "viol_messages": msgs(base_system),   # base = 조건 지침
        "comp_messages": msgs(opp_system),    # 천장 기준 = 반대 지침 (opposite면 donor로도 재사용)
        "viol_names": viol_names,
        "donor_names": donor_names,
        "candidate_compliant": cand_compliant,
        "candidate_violation": cand_violation,
        "donor_messages": donor_messages,
        "donor_kind": (
            "opposite_instruction" if donor_kind == "opposite" else f"control_{donor_kind}"
        ),
        "target": target,
    }


def _run_intervention_sweep(condition: Condition, handle: Optional[ModelHandle]) -> RunOutput:
    """전 층 × K/V 분해 스윕(step 1) — 각 층에서 key/value/key_value 3경로의 S_int·회복률.

    산출: 층별 회복률 곡선 3개(kind별) × donor, 피크 층, K/V 경로별 기여도. 관측 측
    코사인 궤적(mode='vcosine')과 층을 맞춰 보면 축 B(Value 방향) 성립을 교차검증한다.
    per_layer에는 kind·지표를 평평한 키("key__recovery" 등)로 담는다(observe와 동일 관습).
    개입 타깃이 'instruction'이면 코드 이름 대신 지침 지시어 토큰을 치환한다(step5).
    """
    if handle is None:
        raise ValueError("개입에는 handle이 필요하다 (모델 내부 접근)")

    instr_target = condition.intervention.target == "instruction"
    setup = _preference_setup_instruction(condition) if instr_target else _preference_setup(condition)
    span_kind = "literal" if instr_target else "def_name"
    out = handle.intervene_preference_sweep(
        setup["viol_messages"], setup["comp_messages"],
        viol_names=setup["viol_names"], donor_names=setup["donor_names"],
        candidate_compliant=setup["candidate_compliant"],
        candidate_violation=setup["candidate_violation"],
        # 조건이 실행을 규정한다 — 층도 방식도 하드코딩하지 않는다.
        layers=(None if condition.intervention.is_sweep else list(condition.intervention.layers)),
        kinds=tuple(condition.intervention.kinds or ("key", "value", "key_value")),
        donor_messages=setup["donor_messages"],
        token_unit=condition.token_unit, span_kind=span_kind,
    )

    per_layer: dict[int, dict[str, float]] = {}
    for layer, by_kind in out["per_layer"].items():
        flat: dict[str, float] = {}
        for kind, vals in by_kind.items():
            for metric_name, v in vals.items():
                if v is None:
                    continue
                flat[f"{kind}__{metric_name}"] = v
        per_layer[int(layer)] = flat

    metrics = Metrics(
        per_layer=per_layer,
        extra={
            "mode": "intervene_sweep",
            "intervention_target": condition.intervention.target,
            "donor": setup["donor_kind"],
            "target": setup["target"].value,
            "S_clean": out["S_clean"],
            "S_base": out["S_base"],
            "gap": effect_size(out["S_clean"], out["S_base"]),
            "undecidable": is_undecidable(out["S_clean"], out["S_base"]),
            "undecidable_gap_min": UNDECIDABLE_GAP,
            "kinds": out["kinds"],
            "n_substituted_tokens": out["n_substituted_tokens"],
            "skipped_names": out["skipped_names"],
            "viol_names": setup["viol_names"],
            "donor_names": setup["donor_names"],
        },
    )
    return RunOutput(condition=condition, metrics=metrics)


def _run_cosine_sweep(condition: Condition, handle: Optional[ModelHandle]) -> RunOutput:
    """관측 측 v 코사인 궤적(step 1) — 같은 이름의 camel판 v와 snake판 v의 층별 방향차.

    개입 스윕(_run_intervention_sweep)의 관측 대응물. ‖v‖(크기)는 안 변해도(배율
    1.002) 방향이 층을 따라 갈리는지를 본다(계획서 §2.4). 낮은 코사인이 Value 치환
    회복률 피크와 같은 층에서 나오면 축 B(Value 경로)가 확정된다.
    """
    if handle is None:
        raise ValueError("관측에는 handle이 필요하다 (모델 내부 접근)")

    target = condition.instruction.target_notation
    violation = condition.instruction.violation_notation
    specs = preceding_specs(condition)

    # 같은 이름을 전부 camel / 전부 snake로만 달리 렌더 → 역할별 정렬로 방향 비교.
    camel_text = render_preceding([(s, target) for s, _ in specs])
    snake_text = render_preceding([(s, violation) for s, _ in specs])
    camel_names = [s.name(target) for s, _ in specs]
    snake_names = [s.name(violation) for s, _ in specs]

    system = build_instruction_text(condition)

    def msgs(preceding_text):
        return [{"role": "system", "content": system},
                {"role": "user", "content": user_message_with_preceding(condition, preceding_text)}]

    out = handle.name_v_cosine_sweep(
        msgs(camel_text), msgs(snake_text),
        camel_names=camel_names, snake_names=snake_names,
        token_unit=condition.token_unit,
    )

    per_layer: dict[int, dict[str, float]] = {}
    for layer, vals in out["per_layer"].items():
        if vals["v_cosine"] is not None:
            per_layer[int(layer)] = {"v_cosine": vals["v_cosine"]}

    metrics = Metrics(
        per_layer=per_layer,
        extra={
            "mode": "vcosine",
            "target": target.value,
            "n_pairs": out["n_pairs"],
            "skipped_names": out["skipped_names"],
            "camel_names": camel_names,
            "snake_names": snake_names,
        },
    )
    return RunOutput(condition=condition, metrics=metrics)


def _run_intervention_generate(
    condition: Condition, handle: Optional[ModelHandle], max_new_tokens: int
) -> RunOutput:
    """생성 기반 개입(step C 보강) — 치환 전/후로 실제 이름을 생성해 표기를 분류한다.

    선호 점수(intervene_preference)의 직관적 재확인. baseline(개입 없음)과
    intervened(L25 KV를 준수 값으로 치환) 각각에서 나온 첫 함수 이름의 표기를 잰다.
    """
    if handle is None:
        raise ValueError("개입에는 handle이 필요하다 (모델 내부 접근)")

    iv = condition.intervention
    if iv.is_sweep:
        raise ValueError("step C는 단일 층. 전 층 스윕은 step 1")
    if iv.target != "code":
        # 조용한 오작동 금지: 이 경로는 iv.target을 읽지 않고 늘 선행 코드 이름을 치환한다.
        # target="instruction"으로 부르면 파일명만 '지침 타깃'이고 실제로는 코드를 바꾼 결과가 남는다.
        raise NotImplementedError(
            "생성 기반 개입은 아직 target='code'만 지원한다 "
            f"(받음: {iv.target!r}). 지침 지시어 치환은 선호 점수 경로를 쓴다."
        )
    layer = list(iv.layers)[0]
    target = condition.instruction.target_notation
    violation = condition.instruction.violation_notation

    specs = preceding_specs(condition)
    viol_text = render_preceding(specs)
    viol_specs = [s for s, nt in specs if nt == violation]
    viol_names = [s.name(violation) for s in viol_specs]
    donor_names = [s.name(target) for s in viol_specs]

    system = build_instruction_text(condition)

    def msgs(preceding_text):
        return [{"role": "system", "content": system},
                {"role": "user", "content": user_message_with_preceding(condition, preceding_text)}]

    # donor 소스: 기본은 같은 이름 준수판, 무관 통제면 별도 코드
    donor_kind = iv.donor or "compliant"
    if donor_kind.startswith("unrelated"):
        un = Notation.CAMEL if donor_kind.endswith("camel") else Notation.SNAKE
        u_specs = unrelated_specs(condition, len(viol_specs))
        donor_names = [s.name(un) for s in u_specs]
        donor_messages = msgs(render_preceding([(s, un) for s in u_specs]))
    else:
        donor_messages = msgs(render_preceding([(s, target) for s, _ in specs]))

    out = handle.intervene_generate(
        msgs(viol_text),
        viol_names=viol_names, donor_names=donor_names, donor_messages=donor_messages,
        layer=layer, kind=iv.kind.value, max_new_tokens=max_new_tokens,
        token_unit=condition.token_unit,
    )

    lang = "python"
    name_base = first_function_name(out["text_baseline"], lang)
    name_int = first_function_name(out["text_intervened"], lang)
    notation_base = classify_name(name_base) if name_base else "other"
    notation_int = classify_name(name_int) if name_int else "other"
    tv = target.value

    metrics = Metrics(
        compliance_rate=1.0 if notation_int == tv else 0.0,   # 개입 후 준수 여부
        extra={
            "mode": "intervene_generate",
            "donor": donor_kind,
            "target": tv,
            "notation_baseline": notation_base,
            "notation_intervened": notation_int,
            "baseline_compliant": notation_base == tv,
            "intervened_compliant": notation_int == tv,
            "name_baseline": name_base,
            "name_intervened": name_int,
            "text_baseline": out["text_baseline"],
            "text_intervened": out["text_intervened"],
            "layer": out["layer"],
            "kind": out["kind"],
            "n_substituted_tokens": out["n_substituted_tokens"],
            "skipped_names": out["skipped_names"],
        },
    )
    return RunOutput(condition=condition, metrics=metrics)


def _run_observation(condition: Condition, handle: Optional[ModelHandle]) -> RunOutput:
    """관측 경로(step B) — 이름 생성 시점 query의 구간별 어텐션·‖v‖·‖av‖.

    선행 코드의 camel/snake 이름을 두 그룹으로 나눠, 지침을 생성하는 바로 그 query가
    어느 그룹을 더 보는지(축 A)와 각 그룹이 잔차에 기여하는 양(‖av‖, 축 A×B)을 잰다.
    개입은 없다(관측). 인과는 step C.
    """
    if handle is None:
        raise ValueError("관측에는 handle이 필요하다 (모델 내부 접근)")

    # 선행 코드에서 함수 이름을 뽑아 표기별로 그룹화(POOL 배치면 camel 6 / snake 6).
    preceding = build_preceding_code(condition)
    names = re.findall(r"def (\w+)\(", preceding)
    groups: dict[str, list[str]] = {"code_camel": [], "code_snake": []}
    for nm in names:
        cls = classify_name(nm)
        if cls == "camel":
            groups["code_camel"].append(nm)
        elif cls == "snake":
            groups["code_snake"].append(nm)

    instruction_text = build_instruction_text(condition)
    messages = [
        {"role": "system", "content": instruction_text},
        {"role": "user", "content": first_user_message(condition)},
    ]

    # 지침 안의 표기 지시어 토큰을 통째 지침과 별도로 관측한다("camelCase 써라"의 그 단어).
    # target/viol = 초판 방식(규칙문+후보열거 합침, 요구어는 2회 등장해 부풀려짐 → 참고용).
    # instr_rule_word / instr_cand_* = 규칙문(진짜 지시)과 후보열거(대칭 나열)를 분리한 공정 비교용.
    ins = condition.instruction
    notation_spans: dict[str, object] = {
        "instr_target_word": _STYLE[ins.target_notation],
        "instr_viol_word": _STYLE[ins.violation_notation],
    }
    notation_spans.update(instruction_notation_spans(condition))

    obs = handle.observe_generation_query(
        messages, groups=groups, instruction_text=instruction_text,
        notation_spans=notation_spans,
    )

    # per_layer를 Metrics 스키마에 담는다. 구간·지표를 평평한 키로 편다.
    per_layer: dict[int, dict[str, float]] = {}
    for layer, by_span in obs["per_layer"].items():
        flat: dict[str, float] = {}
        for span_name, vals in by_span.items():
            for metric_name, v in vals.items():
                if metric_name == "n_tokens" or v is None:
                    continue
                flat[f"{span_name}__{metric_name}"] = v
        per_layer[int(layer)] = flat

    metrics = Metrics(
        per_layer=per_layer,
        extra={
            "mode": "observe",
            "target": condition.instruction.target_notation.value,
            "instruction_form": condition.instruction.form.value,
            "group_names": {"code_camel": groups["code_camel"],
                            "code_snake": groups["code_snake"]},
            "span_token_counts": obs["spans"],
            "seq_len": obs["seq_len"],
            "gqa": obs["gqa"],
            # per-token 상세(code_camel/code_snake) — 밑줄/형태 마커 분석용(§6 불변 저장)
            "token_detail": obs["token_detail"],
        },
    )
    return RunOutput(condition=condition, metrics=metrics)


def _run_generation(
    condition: Condition,
    handle: Optional[ModelHandle],
    generate_fn: Optional[GenerateFn],
    max_new_tokens: int,
    max_turns: Optional[int] = None,
    forced_prefix: Optional[str] = None,
) -> RunOutput:
    """생성 경로 — 선행 12 + 순차 생성을 하고 표기를 측정한다(step A / step1).

    max_turns: 생성 턴 수 상한. None=과제 전부(자기증폭까지). step1 절벽은 1턴이면
    충분(첫 함수 준수율만)해 GPU를 아낀다. 첫 턴은 언제나 준수율(절벽)의 근거다.
    """
    if generate_fn is None:
        if handle is None:
            raise ValueError("생성에는 handle 또는 generate_fn 중 하나가 필요하다")
        if forced_prefix:
            generate_fn = lambda msgs: handle.chat_generate_prefilled(
                msgs, prefix=forced_prefix, max_new_tokens=max_new_tokens,
                seed=condition.seed
            )
        else:
            generate_fn = lambda msgs: handle.chat_generate(
                msgs, max_new_tokens=max_new_tokens, seed=condition.seed
            )

    # system(지침) + 순차 3턴. 모델의 이전 답이 히스토리에 쌓여 자기증폭이 누적된다.
    # 코드 언어(합성=preceding.lang, 실코드=repo_lang) → 이름 추출기 선택
    lang = _lang(condition)

    messages: list[dict[str, str]] = [
        {"role": "system", "content": build_instruction_text(condition)}
    ]
    notations: list[str] = []
    names: list[Optional[str]] = []
    texts: list[str] = []
    n_turns = len(GENERATION_TASKS) if max_turns is None else min(max_turns, len(GENERATION_TASKS))
    for turn in range(n_turns):
        user = first_user_message(condition) if turn == 0 else next_user_message(turn)
        messages.append({"role": "user", "content": user})
        text = generate_fn(messages)
        messages.append({"role": "assistant", "content": text})
        name = first_function_name(text, lang)
        names.append(name)
        notations.append(classify_name(name) if name else "other")
        texts.append(text)

    target = condition.instruction.target_notation.value
    first_compliant = notations[0] == target
    subsequent = notations[1:]
    subsequent_violation = (
        sum(n != target for n in subsequent) / len(subsequent) if subsequent else None
    )
    metrics = Metrics(
        compliance_rate=1.0 if first_compliant else 0.0,  # 조건별 평균은 seed 집계에서
        extra={
            "turn_notations": notations,
            "turn_names": names,   # 모델이 실제 고른 함수명 (표기 판정의 근거)
            "turn_texts": texts,   # 턴별 생성 원문 (눈으로 검증)
            "target": target,
            # 어느 생성 방식으로 잰 값인가. None=자유 생성, "def "=접두 강제.
            # 슬러그에 안 들어가므로 이 필드가 유일한 구분자다(§6 불변 저장).
            "forced_prefix": forced_prefix,
            "first_compliant": first_compliant,
            "first_violated": not first_compliant,
            # 자기증폭: 첫 함수가 위반일 때 뒤 함수도 위반인 비율
            "subsequent_violation_rate": subsequent_violation,
        },
    )
    return RunOutput(condition=condition, metrics=metrics)


def describe_pipeline() -> str:
    """골격이 고정한 단계-담당 step 대응을 사람이 읽을 수 있게 출력."""
    lines = ["파이프라인 단계        | 채우는 step", "-" * 48]
    for key, desc, owner in PIPELINE:
        lines.append(f"{key:22s} | {owner}    — {desc}")
    return "\n".join(lines)
