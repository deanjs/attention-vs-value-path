"""논문 본문에 적힌 수치를 results/ 의 JSON 에서 다시 계산한다 (GPU · matplotlib 불필요).

맨 앞에 결과 파일이 어떤 방식으로 만들어졌는지(실제 생성 / teacher forcing 로그확률 / 어텐션 관측)
몇 개씩인지 세고, 이어서 본문 절 순서대로 수치를 출력한다. 각 줄 끝의 [논문: …] 이 본문 표기다.

쓰는 법:
    python scripts/paper_numbers.py                        # results/
    python scripts/paper_numbers.py --results reproduced   # experiments/ 로 다시 돌린 결과
"""

from __future__ import annotations

import json
import math
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

RESULTS = Path(sys.argv[sys.argv.index("--results") + 1]) if "--results" in sys.argv else Path("results")

MODELS = ["qwen", "deepseek", "stability", "llama"]
NAME = {"qwen": "Qwen2.5-Coder-3B", "deepseek": "DeepSeek-Coder-6.7B",
        "stability": "StableCode-3B", "llama": "Llama-3.2-3B"}
CODE_MODELS = ["qwen", "deepseek", "stability"]
UNDECIDABLE_GAP = 1.0                     # |S_clean − S_viol| < 1.0 → 판정 불가
TASK_WORDS = ("remove", "duplicat", "dedup", "uniq", "distinct")


def load(step: str) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((RESULTS / step).glob("*.json"))]


def fam(r) -> str:
    return r["condition"]["model"]["family"]


def ci95(xs):
    if len(xs) < 2:
        return (xs[0] if xs else float("nan")), 0.0
    return st.mean(xs), 1.96 * st.stdev(xs) / math.sqrt(len(xs))


def head(t: str) -> None:
    print("\n" + "=" * 96 + f"\n{t}\n" + "=" * 96)


# ── 0. 결과 파일 수 ───────────────────────────────────────────────────────
KIND = {  # 폴더 → (측정 방식, 논문 쓰임)
    "step1":          ("실제 생성",                 "그림 1 · RQ1"),
    "step6/generate": ("실제 생성",                 "그림 4(가) · RQ3"),
    "step3":          ("teacher forcing 로그확률", "그림 3(가) · RQ2"),
    "step5/cause":    ("teacher forcing 로그확률", "그림 3(나) · 그림 2 파선 · RQ2"),
    "step5/control":  ("teacher forcing 로그확률", "그림 3(나) 통제 · RQ2"),
    "step6/steer":    ("teacher forcing 로그확률", "그림 4(나) · RQ3"),
    "step4":          ("어텐션 관측 (생성 없음)",   "그림 2 · RQ2"),
    "step2":          ("어텐션 관측 (생성 없음)",   "본문 서술(위치 통제) · RQ2"),
}


def count_runs(data: dict) -> None:
    head("0. 결과 파일 수 — 측정 방식별")
    print(f"{'폴더':<16}{'측정 방식':<26}{'Qwen':>6}{'DeepSk':>7}{'Stable':>7}{'Llama':>6}{'합계':>7}   쓰임")
    tot = Counter()
    for step, (kind, use) in KIND.items():
        c = Counter(fam(r) for r in data[step])
        n = sum(c.values()); tot[kind] += n
        print(f"{step:<16}{kind:<26}" + "".join(f"{c[m]:>7}" for m in ["qwen", "deepseek", "stability", "llama"])
              + f"{n:>7}   {use}")
    print("-" * 96)
    for kind, n in tot.items():
        print(f"  {kind:<26}{n:>6}개")
    print(f"  {'전체':<26}{sum(tot.values()):>6}개")
    # step1 의 생성 방식 (모델별로 다르다)
    fp = Counter((fam(r), r["metrics"]["extra"].get("forced_prefix")) for r in data["step1"])
    print("\n  step1 생성 방식: " + " · ".join(
        f"{NAME[m]} {'접두 '+repr(p) if p else '자유 생성'}" for (m, p) in sorted(fp, key=lambda k: MODELS.index(k[0]))))


# ── 1. 그림 1 (step1) ─────────────────────────────────────────────────────
def sec_cliff(data) -> None:
    head("1. 선행 코드의 위반과 준수율의 임계 — 그림 1 (step1, 실제 생성)")
    by = defaultdict(list)
    for r in data["step1"]:
        c = r["condition"]
        nv = c["preceding"]["n_functions"] - c["preceding"]["n_compliant"]
        by[(fam(r), c["instruction"]["target_notation"], nv)].append(
            1.0 if r["metrics"]["extra"]["first_compliant"] else 0.0)
    print(f"{'':<27}" + "".join(f"{v:>5}" for v in range(13)) + "   ← 위반 이름 수")
    for m in MODELS:
        for t in ("camel", "snake"):
            print(f"{NAME[m]:<20}{t:<7}" + "".join(f"{st.mean(by[(m, t, v)]):>5.2f}" for v in range(13)))
    mx = max(st.mean(by[(m, "camel", v)]) for m in MODELS for v in range(5, 13))
    print(f"\ncamelCase 지침, 위반 5개 이상에서 네 모델의 최대 준수율 = {mx:.2f}   [논문: 0.19 이하]")
    for m in MODELS:
        ys = [st.mean(by[(m, "camel", v)]) for v in range(13)]
        i = max(range(12), key=lambda i: ys[i] - ys[i + 1])
        print(f"  {NAME[m]:<20} 가장 가파른 감소: 위반 {i}→{i + 1}개 ({ys[i]:.2f}→{ys[i + 1]:.2f})")
    print("  [논문: Qwen·DeepSeek 은 4→5, StableCode·Llama 는 그보다 이른 구간]")
    other = sum(r["metrics"]["extra"]["turn_notations"][0] not in ("camel", "snake") for r in data["step1"])
    print(f"기타 범주로 분류된 함수 이름: {other}개   [논문: 관측되지 않음]")
    for m in MODELS:
        print(f"  {NAME[m]:<20} snake_case 지침, 위반 12개 준수율 = {st.mean(by[(m, 'snake', 12)]):.2f}")


# ── 2. 어텐션 (step4, step2) ──────────────────────────────────────────────
def sec_attention(data, c3, c5) -> None:
    head("2. 지침과 선행 코드의 어텐션 — 그림 2 (step4) · 위치 통제 (step2)")
    obs = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in data["step4"]:
        cnt = r["metrics"]["extra"]["span_token_counts"]
        for L, v in r["metrics"]["per_layer"].items():
            obs[fam(r)][int(L)]["instr"].append(v["instr_rule_word__attention_weight"] / cnt["instr_rule_word"])
            obs[fam(r)][int(L)]["code"].append(
                (v["code_camel__attention_weight"] + v["code_snake__attention_weight"])
                / (cnt["code_camel"] + cnt["code_snake"]))
    for m in MODELS:
        Ls = sorted(obs[m]); half = Ls[len(Ls) // 2:]
        ins = {L: st.mean(obs[m][L]["instr"]) for L in Ls}
        cod = {L: st.mean(obs[m][L]["code"]) for L in Ls}
        top_i = max(Ls, key=ins.get); top_c = max(Ls, key=cod.get)
        more = sum(ins[L] > cod[L] for L in half)
        p5 = c5[m]["peak"] if c5[m]["peak_ok"] else None
        print(f"  {NAME[m]:<20} 후반 절반 {len(half)}개 층 중 지침>선행코드 {more:>2}개 · "
              f"지침 어텐션 최대 L{top_i} · 선행코드 어텐션 최대 L{top_c} · "
              f"지침 개입 순효과 최대 L{p5 if p5 is not None else '-'} · 코드 개입 순효과 최대 L{c3[m]['peak']}")
    print("  [논문: 코드 특화 세 모델은 중·후반부에서 지침 > 선행 코드, 지침 개입 최대 층에서 지침 어텐션도 최대.\n"
          "         Llama 는 후반부로 갈수록 선행 코드 어텐션이 상대적으로 높다]")

    print("\n  위치 통제 (step2) — 선행 코드 안 camelCase 이름 − snake_case 이름의 토큰당 어텐션(층 평균)")
    d = defaultdict(list)
    for r in data["step2"]:
        cnt = r["metrics"]["extra"]["span_token_counts"]
        xs = [v["code_camel__attention_weight"] / cnt["code_camel"]
              - v["code_snake__attention_weight"] / cnt["code_snake"]
              for v in r["metrics"]["per_layer"].values()]
        d[(fam(r), r["condition"]["seed"])].append(st.mean(xs))
    for m in MODELS:
        a, b = st.mean(d[(m, 42)]), st.mean(d[(m, 67)])
        print(f"  {NAME[m]:<20} 원래 배치(seed 42) {a:+.5f} (n={len(d[(m, 42)])}) → "
              f"자리를 맞바꾼 배치(seed 67) {b:+.5f} (n={len(d[(m, 67)])})  {'부호 반전' if a * b < 0 else ''}")
    print("  [논문: 위치를 반대로 배치한 대응 집합에서는 차이가 사라지거나 방향이 반전 → 주요 근거에서 제외]")


# ── 3. Key / Value 순효과 (step3, step5) ──────────────────────────────────
KINDS = ("value", "key_value", "key")


def step3_curves(data, blocks=None) -> dict:
    """선행 코드 개입 순효과 = R(무관한 camel 공여) − R(무관한 snake 공여), 묶음끼리 짝지어."""
    cube = defaultdict(lambda: defaultdict(dict))        # (m, donor, L, k) → {block: R}
    for r in data["step3"]:
        b = r["condition"]["preceding"]["pool_block"]
        if blocks is not None and b not in blocks:
            continue
        dn = r["metrics"]["extra"]["donor"]
        for L, v in r["metrics"]["per_layer"].items():
            for k in KINDS:
                if v.get(f"{k}__recovery") is not None:
                    cube[(fam(r), dn)][(int(L), k)][b] = v[f"{k}__recovery"]
    out = {}
    for m in MODELS:
        ca, cb = cube[(m, "unrelated_camel")], cube[(m, "unrelated_snake")]
        layers = sorted({L for L, _ in ca})
        cur = {"layers": layers}
        for k in KINDS:
            cur[k] = [ci95([ca[(L, k)][i] - cb[(L, k)][i] for i in sorted(set(ca[(L, k)]) & set(cb[(L, k)]))])
                      for L in layers]
        cur["peak"] = layers[max(range(len(layers)), key=lambda i: cur["value"][i][0])]
        out[m] = cur
    return out


def step5_curves(data, blocks=None) -> dict:
    """지침 개입 순효과 = R(반대 표기 지시어로 덮음) − R(같은 지시어로 다시 덮음) — 그림 2·3 의 정의."""
    def gather(step, skip_undecidable):
        acc = defaultdict(list)
        for r in data[step]:
            ex = r["metrics"]["extra"]
            if blocks is not None and r["condition"]["preceding"]["pool_block"] not in blocks:
                continue
            if skip_undecidable and ex.get("undecidable"):
                continue
            for L, v in r["metrics"]["per_layer"].items():
                for k in KINDS:
                    if v.get(f"{k}__recovery") is not None:
                        acc[(fam(r), int(L), k)].append(v[f"{k}__recovery"])
        return acc
    treat, ctrl = gather("step5/cause", False), gather("step5/control", True)
    out = {}
    for m in MODELS:
        layers = sorted({L for (mm, L, _) in treat if mm == m} & {L for (mm, L, _) in ctrl if mm == m})
        cur = {"layers": layers}
        for k in KINDS:
            cur[k] = [(st.mean(treat[(m, L, k)]) - st.mean(ctrl[(m, L, k)]),
                       ci95(treat[(m, L, k)])[1] + ci95(ctrl[(m, L, k)])[1]) for L in layers]
        i = max(range(len(layers)), key=lambda i: cur["value"][i][0])
        cur["peak"], cur["peak_ok"] = layers[i], cur["value"][i][0] >= 0.05
        out[m] = cur
    return out


def step5_paired(data, layer: int, m: str, field: str):
    """묶음·지침 방향끼리 짝지은 (처치 − 통제). 처치·통제 어느 한쪽이라도 판정 불가면 뺀다."""
    def idx(step):
        o = {}
        for r in data[step]:
            if fam(r) != m:
                continue
            ex = r["metrics"]["extra"]
            gap = ex.get("gap", abs(ex["S_clean"] - ex["S_base"]))
            o[(r["condition"]["preceding"]["pool_block"], r["condition"]["instruction"]["target_notation"])] = \
                (gap, r["metrics"]["per_layer"][str(layer)])
        return o
    t, c = idx("step5/cause"), idx("step5/control")
    dec, allp = [], []
    for key in t:
        (gt, vt), (gc, vc) = t[key], c[key]
        x = vt[field] - vc[field]
        allp.append(x)
        if gt >= UNDECIDABLE_GAP and gc >= UNDECIDABLE_GAP:
            dec.append(x)
    return dec, allp


def at(cur, k, L):
    return cur[k][cur["layers"].index(L)]


def sec_kv(data, c3, c5) -> None:
    head("3. 신호의 전달 경로: Key 와 Value — 그림 3 (step3 · step5, teacher forcing)")
    print("  최대 효과 층에서의 순효과 (평균 ± 95% 신뢰구간 반폭)")
    print(f"  {'조건':<34}{'층':>4}{'Value':>18}{'Key+Value':>18}{'Key':>18}")
    conds = [(f"(가) 선행 코드 · {NAME[m]}", c3[m], c3[m]["peak"]) for m in MODELS] + \
            [(f"(나) 지침 · {NAME[m]}", c5[m], c5[m]["peak"]) for m in MODELS]
    for name, cur, L in conds:
        print(f"  {name:<34}{L:>4}" + "".join(f"{at(cur, k, L)[0]:>11.3f} ±{at(cur, k, L)[1]:.3f}" for k in KINDS))

    seven = [(n, cur, L) for n, cur, L in conds if "Llama" not in n or "(가)" in n]
    kmax = max(abs(at(cur, "key", L)[0]) for _, cur, L in seven)
    print(f"\n  유의한 순효과가 관측된 7개 조건(선행 코드 4 + 지침의 코드 특화 3)에서 Key 순효과 절댓값 최대 = "
          f"{kmax:.3f}   [논문: 0.021 을 넘지 않음]")
    kv_lt_v = sum(at(cur, "key_value", L)[0] < at(cur, "value", L)[0] for _, cur, L in seven)
    print(f"  Key+Value 순효과 < Value 순효과 인 조건: {kv_lt_v}/7   [논문: 일곱 개 조건 모두]")
    for n, cur, L in seven:
        vals = [v for v, _ in cur["value"]]
        top = max(vals)
        over = [cur["layers"][i] for i, v in enumerate(vals) if v >= top / 2]
        print(f"    {n:<34} 최대 효과의 절반 이상인 층: {over}")
    print("  [논문: 일곱 개 조건 모두 최대 효과의 절반 이상인 층은 하나, 모두 중후반부]")

    print("\n  분할 검증 — 앞 21묶음으로 고른 최대 효과 층 / 뒤 21묶음으로 고른 층 / 전체")
    A, B = set(range(21)), set(range(21, 42))
    s3a, s3b, s5a, s5b = step3_curves(data, A), step3_curves(data, B), step5_curves(data, A), step5_curves(data, B)
    for m in MODELS:
        print(f"    (가) {NAME[m]:<20} L{s3a[m]['peak']} / L{s3b[m]['peak']} / L{c3[m]['peak']}")
    for m in CODE_MODELS:
        print(f"    (나) {NAME[m]:<20} L{s5a[m]['peak']} / L{s5b[m]['peak']} / L{c5[m]['peak']}")
    print("  [논문: 분할 검증에서도 같은 층이 선택]")

    print("\n  지침 개입의 판정 가능 조건 수와 정규화하지 않은 순효과 (최대 효과 층, Value, 짝지은 처치 − 통제)")
    for m in MODELS:
        L = c5[m]["peak"]
        dec, allp = step5_paired(data, L, m, "value__recovery")
        dS, allS = step5_paired(data, L, m, "value__S_int")
        print(f"    {NAME[m]:<20} L{L}  판정 가능 {len(dec):>2}/{len(allp)}  "
              f"ΔS 전체 {abs(st.mean(allS)):.3f} · 판정 가능만 {abs(st.mean(dS)):.3f}")
    print("  [논문: 판정 가능 조건이 Llama 는 84개 중 29개 · 정규화하지 않은 순효과 코드 특화 1.41∼3.50, 범용 0.02]")


# ── 4. 잔차 조향 vs 어텐션 증폭 (step6) ───────────────────────────────────
def real(ex) -> float:
    n = ex["name"]
    return 1.0 if (ex["compliant"] and n and any(w in n.lower() for w in TASK_WORDS)) else 0.0


def method_key(ex):
    if ex["method"] == "value_add":
        return f"잔차 조향 α={ex['strength']:g}"
    if ex["method"] == "attn_amplify":
        return f"증폭 {ex['span']} ψ*={ex['psi_target']:g}"
    return "무개입"


def sec_steer(data) -> None:
    head("4. 잔차 조향과 어텐션 증폭 — 그림 4 (step6/generate 실제 생성 · step6/steer teacher forcing)")
    gen = defaultdict(list); names = defaultdict(list)
    for r in data["step6/generate"]:
        ex = r["metrics"]["extra"]
        gen[(fam(r), method_key(ex))].append(real(ex)); names[(fam(r), method_key(ex))].append(ex["name"])
    rec = defaultdict(list); attn = defaultdict(list)
    for r in data["step6/steer"]:
        ex = r["metrics"]["extra"]
        if ex.get("recovery") is not None and not ex.get("undecidable"):
            rec[(fam(r), method_key(ex))].append(ex["recovery"])
        if ex["method"] == "attn_amplify":
            attn[method_key(ex)].append((ex["attn_span_before"], ex["attn_span_after"]))
    keys = ["무개입"] + [f"잔차 조향 α={a}" for a in (1, 2, 4, 8)] + \
           [f"증폭 {s} ψ*={p}" for s in ("rule_word", "instruction") for p in (0.1, 0.3)]
    print("  실제 준수율 (요구 표기 + 과제를 뜻하는 이름) — 묶음 42개 평균")
    print(f"  {'':<28}" + "".join(f"{NAME[m][:12]:>14}" for m in MODELS))
    for k in keys:
        print(f"  {k:<28}" + "".join(f"{st.mean(gen[(m, k)]):>14.3f}" for m in MODELS))
    print("  [논문: 조향 최대 준수율 Qwen·Llama 1.000, DeepSeek 0.738 (세 모델 모두 α=1), StableCode α=2 에서 0.071 ·\n"
          "         증폭은 Llama 한 조건에서만 0.095, 나머지 0 · α=8 에서 네 모델 모두 0]")
    k = "증폭 rule_word ψ*=0.3"
    print(f"\n  Llama · {k} 에서 생성된 이름 예: {Counter(names[('llama', k)]).most_common(4)}")
    print("\n  되돌림률 R (최대 효과 층 잔차 조향, teacher forcing)")
    for k in keys[1:5]:
        print(f"  {k:<28}" + "".join(f"{st.mean(rec[(m, k)]):>14.3f}" for m in MODELS))
    print("  [논문: α=8 에서 세 모델의 되돌림률이 완전한 회복(1)을 초과 · DeepSeek 은 α=1 에서 되돌림률이 실제 준수율보다 낮음]")
    print("\n  어텐션 증폭 전후, 대상 구간이 받는 어텐션 비중 (네 모델 평균)")
    for k in keys[5:]:
        b, a = st.mean(x for x, _ in attn[k]), st.mean(y for _, y in attn[k])
        print(f"  {k:<28} {b:.4f} → {a:.4f}  (×{a / b:.0f})")
    print("  [논문: 표기 지시어 구간에서 0.0015 → 0.23, 약 150배]")


def main() -> None:
    steps = list(KIND)
    data = {s: load(s) for s in steps}
    missing = [s for s in steps if not data[s]]
    if missing:
        raise SystemExit(f"{RESULTS}/ 에 결과가 없는 폴더: {missing}")
    print(f"결과 폴더: {RESULTS}/")
    count_runs(data)
    c3, c5 = step3_curves(data), step5_curves(data)
    sec_cliff(data)
    sec_attention(data, c3, c5)
    sec_kv(data, c3, c5)
    sec_steer(data)


if __name__ == "__main__":
    main()
