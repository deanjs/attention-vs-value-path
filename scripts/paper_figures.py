"""논문 그림 1~4 를 results/ 의 JSON 에서 다시 그린다 (GPU 불필요).

  figures/fig1_cliff           그림 1  선행 코드의 위반 수에 따른 지침 준수율        step1
  figures/fig2_attention       그림 2  지침 지시어 · 선행 코드 이름의 층별 어텐션    step4 (+ step5 최대 효과 층)
  figures/fig3_kv_net_effect   그림 3  최대 효과 층의 Key / Value 순효과             step3 (가) · step5 (나)
  figures/fig4_steering        그림 4  잔차 조향 세기별 실제 준수율 · 되돌림률      step6/generate (가) · step6/steer (나)

그림 규격은 HCLT 템플릿(A4·2단) 단 폭 3.3in. 캡션은 LaTeX 에서 단다.
한글 글꼴(Nanum Myeongjo 등)이 없으면 글자가 깨진 그림을 남기지 않도록 멈춘다.

쓰는 법:
    python scripts/paper_figures.py                          # results/ → figures/
    python scripts/paper_figures.py --results reproduced     # experiments/ 로 다시 돌린 결과로
    python scripts/paper_figures.py --out <폴더>
"""

from __future__ import annotations

import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt


def _install_korean_font() -> str:
    """본문(LaTeX)이 명조 계열이므로 그림도 세리프로 맞춘다.

    고딕으로 뽑으면 발표 자료처럼 보이고 본문과 따로 논다.
    """
    for path, name in (("/usr/share/fonts/truetype/nanum/NanumMyeongjo.ttf", "NanumMyeongjo"),
                       ("/root/.fonts/NanumMyeongjo.ttf", "NanumMyeongjo"),
                       ("/usr/share/fonts/truetype/nanum/NanumGothic.ttf", "NanumGothic"),
                       ("/root/.fonts/NanumGothic.ttf", "NanumGothic")):
        if Path(path).exists():
            fm.fontManager.addfont(path)
            return name
    have = {f.name for f in fm.fontManager.ttflist}
    for name in ("NanumMyeongjo", "Nanum Myeongjo", "Noto Serif CJK KR",
                 "NanumGothic", "Nanum Gothic", "AppleMyungjo"):
        if name in have:
            return name
    raise RuntimeError(
        "한글 글꼴이 없다. 글자가 네모로 깨진 그림을 남기지 않으려고 여기서 멈춘다.\n"
        "  Ubuntu/Colab: apt-get install -y fonts-nanum\n"
        "  macOS: brew install --cask font-nanum-myeongjo  (또는 기본 글꼴 AppleMyungjo)")


KO = _install_korean_font()
matplotlib.rcParams.update({
    "font.family": KO,
    "axes.unicode_minus": False,
    "font.size": 8,
    "axes.labelsize": 8.5,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7,
    # 논문 그림 — 얇은 축, 위·오른쪽 테두리 없음, 가로선만 옅게
    "axes.linewidth": 0.6,
    "axes.edgecolor": "black",
    "axes.labelcolor": "black",
    "text.color": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "grid.color": "#CCCCCC",
    "grid.linewidth": 0.4,
    "grid.alpha": 0.6,
    "axes.axisbelow": True,
    "lines.linewidth": 1.3,
    "legend.frameon": False,
    "legend.handlelength": 1.4,
    "legend.columnspacing": 1.1,
    "legend.handletextpad": 0.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    # 로그 눈금의 지수·음수 기호는 한글 글꼴에 없다. 수식 글꼴을 따로 준다
    "mathtext.fontset": "dejavuserif",
})

# 색은 둘만 쓴다. 모델은 판을 나눠 구분하므로 색으로 가를 필요가 없다.
RED, GRAY = "#B03A3A", "#8C8C8C"
PINK = "#D9A3A3"                      # 그림 3 의 Key+Value 막대
C = {m: RED for m in ("qwen", "deepseek", "stability", "llama")}
ORDER = ["qwen", "deepseek", "stability", "llama"]   # 범용 모델을 맨 뒤로


def _tidy(ax, ygrid=True):
    if ygrid:
        ax.yaxis.grid(True)
    ax.xaxis.grid(False)
    ax.tick_params(labelcolor="black")


MODELS = ["qwen", "deepseek", "llama", "stability"]
SHORT = {"qwen": "Qwen2.5", "deepseek": "DeepSeek",
         "llama": "Llama", "stability": "StableCode"}
C_VAL, C_KEY = "#2e6fbf", "#b0b0b0"


RESULTS = Path("results")      # --results 로 바꾼다 (예: experiments/ 로 다시 돌린 reproduced/)


def load(step: str):
    return [json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((RESULTS / step).glob("*.json"))]


def ci95(xs):
    if not xs:
        return float("nan"), 0.0
    if len(xs) < 2:
        return xs[0], 0.0
    return st.mean(xs), 1.96 * st.stdev(xs) / math.sqrt(len(xs))


# ── 그림 1. 문맥의 위반이 준수율을 무너뜨린다 (step1) ────────────────────
def fig_cliff(out: Path):
    """지침이 모델의 기본 선호와 부딪힐 때에만 무너진다 — 모델당 판 하나.

    판을 모델로 가르면 두 지침 방향이 **한 판 안에서** 갈라지는 것이 보인다. 이 스텝의
    주장이 곧 그 갈라짐이므로 비교가 판 사이를 건너뛰지 않는다. 세 판은 빨강만 무너지고
    회색은 평탄한데, Llama 판만 둘 다 무너진다 — 판 하나가 통째로 달라 보인다.

    판당 선이 둘뿐이라 색은 모델이 아니라 **지침 방향**을 뜻한다(그림 2~4와 같은
    빨강·회색 대비). 그림 2와 판 배치도 같다.
    """
    by = defaultdict(lambda: defaultdict(list))
    for r in load("step1"):
        c = r["condition"]
        n_viol = c["preceding"]["n_functions"] - c["preceding"]["n_compliant"]
        by[(c["model"]["family"], c["instruction"]["target_notation"])][n_viol].append(
            1.0 if r["metrics"]["extra"]["first_compliant"] else 0.0)

    # 상자를 **논문에 실제로 실린 그림 2**(가로:세로 = 1.4174)에 맞춘다. 저장소의
    # fig_attention은 1.233이라 다르다 — 투고본 그림은 저장소에 없는 판으로 뽑혔다.
    # 폭 247.07pt 기준 높이 174.31pt이며, _save의 box_pt로 그 크기에 못 박는다.
    fig, axes = plt.subplots(2, 2, figsize=(3.3, 2.285))
    for ax, m in zip(axes.ravel(), ORDER):
        # 색이 두 지침 방향을 가르고, 표식이 흑백 인쇄에서 그 역할을 대신한다.
        # 두 칸마다 찍는다 — 절벽이 위반 4와 6 사이라 그 앞뒤 점이 모두 표식을 받는다.
        for tgt, color, lw, mk, lab in (("snake", GRAY, 1.0, "s", "snake_case 지침"),
                                        ("camel", RED, 1.2, "o", "camelCase 지침")):
            k = (m, tgt)
            if k not in by:
                continue
            xs = sorted(by[k])
            ax.plot(xs, [st.mean(by[k][x]) for x in xs], color=color, linewidth=lw,
                    marker=mk, ms=2.4, markevery=2, markerfacecolor=color,
                    markeredgecolor=color, label=lab)
        ax.set_title(SHORT[m], fontsize=7.5, pad=2.5)
        ax.set_ylim(-0.05, 1.07)
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_xticks(range(0, 13, 4))
        ax.set_xlim(-0.4, 12.4)
        ax.tick_params(labelsize=6.2)
        _tidy(ax)
    for ax in axes[1]:
        ax.set_xlabel("위반 이름의 수", fontsize=7.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("표기 지침 준수율", fontsize=7)
    # 그림 2와 같이 첫 판 안에 둔다. Qwen 판은 회색이 1.0에, 빨강이 위반 5개부터
    # 0.0에 붙어 오른쪽 위가 비어 있다. 범례 순서는 빨강이 위로 오게 뒤집는다.
    h, l = axes[0][0].get_legend_handles_labels()
    axes[0][0].legend(h[::-1], l[::-1], fontsize=6.0, loc="upper right",
                      bbox_to_anchor=(1.015, 0.955), handlelength=1.1,
                      labelspacing=0.35, framealpha=1.0)
    fig.tight_layout(pad=0.3, h_pad=0.7, w_pad=0.9)
    _save(fig, out, "fig1_cliff", box_pt=(247.07, 174.31))   # 그림 2와 같은 상자


# ── 그림 2·3 에 쓰는 층별 순효과 (step3 + step5) ─────────────────────────
def _step3_curves():
    """선행 코드 쪽 층별 순효과 = (camel을 덮었을 때) − (snake를 덮었을 때)."""
    cube = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(dict))))
    for r in load("step3"):
        m = r["condition"]["model"]["family"]
        b = r["condition"]["preceding"]["pool_block"]
        d = r["metrics"]["extra"]["donor"]
        for L, v in r["metrics"]["per_layer"].items():
            for k in ("key", "value", "key_value"):
                x = v.get(f"{k}__recovery")
                if x is not None:
                    cube[m][d][int(L)][k][b] = x
    out = {}
    for m in MODELS:
        layers = sorted(cube[m]["unrelated_camel"])
        cur = {"layers": layers}
        for k in ("value", "key_value", "key"):
            ys, cs = [], []
            for L in layers:
                a_, b_ = cube[m]["unrelated_camel"][L][k], cube[m]["unrelated_snake"][L][k]
                d = [a_[i] - b_[i] for i in sorted(set(a_) & set(b_))]
                mu, c = ci95(d); ys.append(mu); cs.append(c)
            cur[k], cur[k + "_ci"] = ys, cs
        out[m] = cur
    return out


def _step5_curves():
    """지침 쪽 층별 순효과 = (반대 표기를 덮었을 때) − (같은 지시어를 덮었을 때)."""
    def gather(steps, donor=None):
        acc = defaultdict(lambda: defaultdict(list))
        rows = [r for st_ in steps for r in load(st_)]
        for r in rows:
            ex = r["metrics"]["extra"]
            if ex.get("undecidable") or (donor and ex.get("donor") != donor):
                continue
            m = r["condition"]["model"]["family"]
            for L, v in r["metrics"]["per_layer"].items():
                for k in ("value", "key_value", "key"):
                    x = v.get(f"{k}__recovery")
                    if x is not None:
                        acc[m][(int(L), k)].append(x)
        return acc

    treat = gather(["step5/cause"])
    ctrl = gather(["step5/control"], "control_self")
    out = {}
    for m in MODELS:
        layers = sorted({L for L, _ in treat[m]} & {L for L, _ in ctrl[m]})
        if not layers:
            continue
        cur = {"layers": layers}
        for k in ("value", "key_value", "key"):
            cur[k] = [st.mean(treat[m][(L, k)]) - st.mean(ctrl[m][(L, k)]) for L in layers]
            # 두 실행분의 구간을 보수적으로 더한다
            cur[k + "_ci"] = [ci95(treat[m][(L, k)])[1] + ci95(ctrl[m][(L, k)])[1]
                              for L in layers]
        out[m] = cur
    return out


PEAK_MIN = 0.05      # 이 아래면 봉우리라 부르지 않는다


def _peak(cur):
    """Value 순효과가 가장 큰 층. 효과 자체가 없으면 None.

    곡선이 통째로 0 근처인 모델(지침이 행동을 좌우하지 않는 경우)에서 argmax를
    그대로 쓰면 잡음 중 최댓값이 봉우리로 둔갑한다. 그런 경우는 층을 특정하지 않는다.
    """
    i = max(range(len(cur["layers"])), key=lambda i: cur["value"][i])
    return i if cur["value"][i] >= PEAK_MIN else None


def _attention_curves():
    """지침 지시어와 앞선 코드 이름이 층마다 받는 토큰당 어텐션."""
    obs = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in load("step4"):
        m = r["condition"]["model"]["family"]
        cnt = r["metrics"]["extra"].get("span_token_counts", {})
        for L, v in r["metrics"]["per_layer"].items():
            x, n = v.get("instr_rule_word__attention_weight"), cnt.get("instr_rule_word")
            if x is not None and n:
                obs[m][int(L)]["instr"].append(x / n)
            # 코드 쪽은 camel과 snake 12개를 전부 합친다. 한쪽만 쓰면 비가 부풀려진다.
            xs = [(v.get(f"{sp}__attention_weight"), cnt.get(sp))
                  for sp in ("code_camel", "code_snake")]
            if all(a_ is not None and b_ for a_, b_ in xs):
                obs[m][int(L)]["code"].append(sum(a_ for a_, _ in xs) / sum(b_ for _, b_ in xs))
    return obs


def fig_attention(out: Path):
    """관측 — 지침과 앞선 코드를 층마다 얼마나 보는가. 모델당 판 하나."""
    obs = _attention_curves()
    c3, c5 = _step3_curves(), _step5_curves()

    fig, axes = plt.subplots(2, 2, figsize=(3.3, 2.65))
    for ax, m in zip(axes.ravel(), ORDER):
        L = sorted(obs[m])
        ins = [st.mean(obs[m][i]["instr"]) for i in L]
        cod = [st.mean(obs[m][i]["code"]) for i in L]
        ax.plot(L, cod, color=GRAY, linewidth=1.0, label="선행 코드")
        ax.plot(L, ins, color=RED, linewidth=1.2, label="지침")
        # 세로 파선 = 같은 색 개입의 순효과가 가장 큰 층. 회색은 선행 코드 개입(step3),
        # 빨강은 지침 개입(step5). 지침 개입 효과가 없는 범용 모델은 빨강 파선을 생략한다.
        k3 = max(range(len(c3[m]["layers"])), key=lambda i: c3[m]["value"][i])
        ax.axvline(c3[m]["layers"][k3], color=GRAY, linewidth=0.8, linestyle="--",
                   alpha=0.75, zorder=0)
        k5 = _peak(c5[m]) if m in c5 else None
        if k5 is not None:
            ax.axvline(c5[m]["layers"][k5], color=RED, linewidth=0.8, linestyle="--",
                       alpha=0.75, zorder=0)
        ax.set_title(SHORT[m], fontsize=7.5, pad=2.5)
        ax.tick_params(labelsize=6.2)
        ax.margins(y=0.20)
        _tidy(ax)
    h, l = axes[0][0].get_legend_handles_labels()
    axes[0][0].legend(h[::-1], l[::-1], fontsize=6.2, loc="upper left",
                      handlelength=1.2, borderaxespad=0.25)
    for ax in axes[1]:
        ax.set_xlabel("층", fontsize=7.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("토큰당 어텐션", fontsize=7)
    fig.tight_layout(pad=0.3, h_pad=0.7, w_pad=0.9)
    _save(fig, out, "fig2_attention")


def fig_intervene(out: Path):
    """개입 — 최대 효과 층에서 Value · Key+Value · Key 를 각각 치환했을 때의 순효과."""
    code, instr = _step3_curves(), _step5_curves()

    fig, axes = plt.subplots(1, 2, figsize=(3.3, 2.0))
    for ax, (src, title) in zip(axes, ((code, "(가) 선행 코드를 바꿈"),
                                       (instr, "(나) 지침을 바꿈"))):
        x = list(range(len(ORDER)))
        for off, key, face, lab in ((-1, "value", RED, "Value"),
                                    (0, "key_value", PINK, "Key+Value"),
                                    (1, "key", GRAY, "Key")):
            ys, es, cols = [], [], []
            for m in ORDER:
                if m not in src:
                    ys.append(float("nan")); es.append(0.0); cols.append(GRAY); continue
                k = max(range(len(src[m]["layers"])), key=lambda i: src[m]["value"][i])
                ys.append(src[m][key][k]); es.append(src[m][key + "_ci"][k])
                cols.append(face)
            ax.bar([i + off * 0.27 for i in x], ys, 0.27, yerr=es, capsize=1.2,
                   color=cols, linewidth=0, label=lab,
                   error_kw={"linewidth": 0.6, "ecolor": "black"})
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_xticks(x)
        TIGHT = {"qwen": "Qwen", "deepseek": "DeepSeek",
                 "stability": "Stable", "llama": "Llama"}
        ax.set_xticklabels([f"{TIGHT[m]}\nL{src[m]['layers'][max(range(len(src[m]['layers'])), key=lambda i: src[m]['value'][i])]}"
                            if m in src else TIGHT[m] for m in ORDER], fontsize=6.0)
        ax.set_title(title, fontsize=7.5, pad=3)
        ax.tick_params(axis="y", labelsize=6.5)
        ax.margins(y=0.16)
        _tidy(ax)
    axes[0].set_ylabel("순효과", fontsize=7.5)
    axes[0].legend(fontsize=6.4, loc="upper left", handlelength=1.1, borderaxespad=0.25)
    fig.tight_layout(pad=0.3, w_pad=1.0)
    _save(fig, out, "fig3_kv_net_effect")


# ── 그림 4. step6 ────────────────────────────────────────────────────────
TASK_WORDS = ("remove", "duplicat", "dedup", "uniq", "distinct")


def _real(ex) -> float:
    n = ex["name"]
    return 1.0 if (ex["compliant"] and n and any(w in n.lower() for w in TASK_WORDS)) else 0.0


def fig_score_vs_real(out: Path):
    """같은 개입을 두 자로 잰다 — 세기를 올릴수록 두 자가 갈라진다.

    왼쪽은 세기 1~2에서 봉우리를 만들고 8에서 무너지는데, 오른쪽은 그동안 계속 오른다.
    """
    ste = load("step6/steer")
    peak = {}
    for r in ste:
        ex = r["metrics"]["extra"]
        if ex["method"] == "value_add":
            m = r["condition"]["model"]["family"]
            peak[m] = max(peak.get(m, -1), ex["layer"])
    rc = defaultdict(lambda: defaultdict(list))
    for r in ste:
        ex = r["metrics"]["extra"]
        m = r["condition"]["model"]["family"]
        if ex["method"] == "value_add" and ex["layer"] == peak[m]:
            rc[m][float(ex["strength"])].append(ex["recovery"])
    for m in MODELS:
        rc[m][0.0] = [0.0]                    # 개입하지 않으면 되돌릴 것도 없다
    gn = defaultdict(lambda: defaultdict(list))
    for r in load("step6/generate"):
        ex = r["metrics"]["extra"]
        if ex["method"] == "value_add":
            gn[r["condition"]["model"]["family"]][float(ex["strength"])].append(_real(ex))

    S = [0.0, 1.0, 2.0, 4.0, 8.0]
    MARK = {"qwen": "o", "deepseek": "s", "stability": "D", "llama": "^"}
    STYLE = {"qwen": (RED, "-"), "deepseek": (GRAY, "-"),
             "stability": (RED, "--"), "llama": (GRAY, "--")}

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.35, 1.95))
    x = list(range(len(S)))
    for m in ORDER:
        col, ls = STYLE[m]
        kw = dict(color=col, linestyle=ls, marker=MARK[m], ms=2.8, linewidth=1.1,
                  markeredgewidth=0)
        a1.plot(x, [st.mean(gn[m][v]) if gn[m].get(v) else 0.0 for v in S],
                label=SHORT[m], **kw)
        a2.plot(x, [st.mean(rc[m][v]) if rc[m].get(v) else 0.0 for v in S], **kw)
    a1.set_ylabel("실제 준수율", fontsize=7.5)
    a1.set_ylim(-0.04, 1.06); a1.set_yticks([0, 0.5, 1.0])
    a1.set_title("(가) 생성한 이름", fontsize=7.5, pad=3)
    a2.set_ylabel("되돌림률", fontsize=7.5)
    a2.set_ylim(-0.15, 4.7); a2.set_yticks([0, 2, 4])
    a2.set_title("(나) 지침 준수 선호도", fontsize=7.5, pad=3)
    for ax in (a1, a2):
        ax.set_xticks(x)
        ax.set_xticklabels([f"{v:g}" for v in S], fontsize=6.8)
        ax.tick_params(axis="y", labelsize=6.8)
        _tidy(ax)
    fig.supxlabel(r"조향 세기 $\alpha$   (0 = 개입하지 않음)", fontsize=7.5, y=0.02)
    fig.legend(ncol=4, fontsize=6.6, handlelength=1.2, columnspacing=0.9,
               loc="lower center", bbox_to_anchor=(0.5, 0.985))
    fig.tight_layout(pad=0.25, rect=(0, 0.04, 1, 1))
    _save(fig, out, "fig4_steering")


def _save(fig, out: Path, name: str, tight: bool = True,
          box_pt: tuple[float, float] | None = None) -> None:
    """tight=False면 여백을 잘라내지 않고 figsize를 **그대로** 상자 크기로 쓴다.

    bbox_inches="tight"는 내용에 맞춰 여백을 깎으므로, 축 라벨 길이가 다른 두 그림은
    같은 figsize를 줘도 저장 크기가 달라진다. 논문에서 나란히 놓일 그림끼리 높이를
    정확히 맞춰야 할 때는 잘라내기를 끄고 figsize로 상자를 못 박는다.
    """
    out.mkdir(parents=True, exist_ok=True)
    if box_pt is not None:
        # 잘라내기 위치는 눈금 글자 폭에 좌우되어 그림마다 0.2pt쯤 어긋난다. 나란히 놓을
        # 그림끼리는 그 차이도 보이므로, 잘라낸 상자를 목표 크기(pt)로 늘려 못 박는다.
        from matplotlib.transforms import Bbox
        tb = fig.get_tightbbox(fig.canvas.get_renderer())
        cx, cy = (tb.x0 + tb.x1) / 2, (tb.y0 + tb.y1) / 2
        w, h = box_pt[0] / 72 / 2, box_pt[1] / 72 / 2
        bb = Bbox([[cx - w, cy - h], [cx + w, cy + h]])
    else:
        bb = "tight" if tight else None
    fig.savefig(out / f"{name}.pdf", bbox_inches=bb)
    fig.savefig(out / f"{name}.png", bbox_inches=bb)
    plt.close(fig)
    print(f"  {out}/{name}.pdf")


def main() -> None:
    global RESULTS
    if "--results" in sys.argv:
        RESULTS = Path(sys.argv[sys.argv.index("--results") + 1])
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("figures")
    print(f"결과 {RESULTS}/ → 그림 {out}/")
    for fn in (fig_cliff, fig_attention, fig_intervene, fig_score_vs_real):
        fn(out)


if __name__ == "__main__":
    main()
