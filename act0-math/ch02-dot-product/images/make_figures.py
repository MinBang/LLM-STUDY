"""0.2 README의 개념 그림을 그리는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python act0-math/ch02-dot-product/images/make_figures.py

그림 1~6은 이 스크립트가, 그림 7~8(높은 차원의 무작위 벡터, 그림에 미끄러지는 내적)은 노트북 01이 그립니다.
색은 STYLE_GUIDE.md 6절의 색표를 따릅니다. 첫 번째 벡터는 보라, 두 번째 벡터는 주황, 결과는 진회색입니다.
"""
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕) 설정
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, FancyArrowPatch, Rectangle

OUT = Path(__file__).resolve().parent

INK, INK_2 = "#191919", "#666666"
NEUTRAL_FILL = "#efefef"
FADED = "#b3b3b3"
DATA, DATA_SOFT = "#6a4ce2", "#e4ddfb"
ACCENT, ACCENT_SOFT = "#f47230", "#fde3d6"
GOOD, GOOD_SOFT = "#00b894", "#d4f3ec"

plt.rcParams.update({
    "font.family": ["NanumGothic", "DejaVu Sans"],
    "figure.dpi": 100, "savefig.dpi": 200, "axes.unicode_minus": False,
    "font.size": 11, "axes.edgecolor": INK_2, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlesize": 12, "axes.titlecolor": INK,
})


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def vec(ax, start, end, color=DATA, lw=2.4, ms=16, ls="-", alpha=1.0, z=3):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw,
                                 linestyle=ls, shrinkA=0, shrinkB=0, alpha=alpha, zorder=z))


def plane(ax, xlim, ylim, ticks=False):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.grid(True, color="#ececec", lw=0.8, zorder=0)
    ax.axhline(0, color=FADED, lw=1, zorder=1)
    ax.axvline(0, color=FADED, lw=1, zorder=1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if not ticks:
        ax.set_xticklabels([])
        ax.set_yticklabels([])
    ax.tick_params(length=0)


def fig01_receipt():
    """내적 = 같은 자리끼리 곱해 더하기: 장보기 영수증."""
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.axis("off")
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.6)
    items = [("사과", 3, 500), ("배", 2, 1000), ("귤", 5, 200)]
    ax.text(0.2, 4.25, "산 개수 (벡터 a)", fontsize=11, color=DATA, weight="bold")
    ax.text(3.0, 4.25, "한 개 값 (벡터 b)", fontsize=11, color=ACCENT, weight="bold")
    ax.text(6.2, 4.25, "같은 자리끼리 곱하기", fontsize=11, color=INK_2)
    for i, (name, n, p) in enumerate(items):
        y = 3.4 - i * 0.95
        ax.add_patch(Rectangle((0.2, y - 0.3), 2.2, 0.62, fc=DATA_SOFT, ec=DATA))
        ax.text(1.3, y, f"{name} {n}개", ha="center", va="center", fontsize=11)
        ax.text(2.7, y, "×", ha="center", va="center", fontsize=14, color=INK_2)
        ax.add_patch(Rectangle((3.0, y - 0.3), 2.4, 0.62, fc=ACCENT_SOFT, ec=ACCENT))
        ax.text(4.2, y, f"{p:,}원", ha="center", va="center", fontsize=11)
        ax.text(5.8, y, "→", ha="center", va="center", fontsize=14, color=INK_2)
        ax.text(6.2, y, f"{n} × {p:,} = {n * p:,}원", va="center", fontsize=11)
    ax.plot([6.15, 9.6], [0.98, 0.98], color=INK_2, lw=1)
    total = sum(n * p for _, n, p in items)
    ax.text(6.2, 0.62, f"모두 더하면 {total:,}원  = a · b", va="center", fontsize=13, weight="bold")
    ax.text(0.2, 0.2, "a = (3, 2, 5), b = (500, 1000, 200)  →  a · b = 3×500 + 2×1000 + 5×200 = 4,500", fontsize=10.5, color=INK_2)
    save(fig, "fig01_receipt.png")


def fig02_shadow():
    """내적 = 그림자 길이 × 바닥 길이."""
    fig, ax = plt.subplots(figsize=(9.6, 5.6))
    plane(ax, (-0.6, 6.6), (-0.9, 4.4))
    a = np.array([3.0, 3.2])
    b = np.array([5.5, 0.0])
    # 햇빛
    for x in np.linspace(0.6, 3.6, 4):
        ax.annotate("", xy=(x, 0.15), xytext=(x, 4.2), arrowprops=dict(arrowstyle="-|>", color="#f5c542", lw=1.2, alpha=0.7))
    ax.text(4.0, 4.05, "햇빛(위에서 똑바로)", fontsize=10, color="#b8860b")
    vec(ax, (0, 0), b, ACCENT, lw=2.6)
    vec(ax, (0, 0), a, DATA, lw=2.8)
    ax.plot([a[0], a[0]], [0, a[1]], color=INK_2, ls="--", lw=1.2)
    ax.plot([0, a[0]], [-0.08, -0.08], color=INK, lw=6, solid_capstyle="butt", alpha=0.75)
    ax.add_patch(Rectangle((a[0] - 0.22, 0), 0.22, 0.22, fill=False, ec=INK_2))
    ax.add_patch(Arc((0, 0), 1.6, 1.6, theta1=0, theta2=np.degrees(np.arctan2(a[1], a[0])), color=INK_2, lw=1.4))
    ax.text(0.95, 0.32, "θ", fontsize=13)
    ax.text(1.15, 2.1, "a  (길이 |a|)", color=DATA, fontsize=12, rotation=46)
    ax.text(5.0, 0.18, "b  (길이 |b|)", color=ACCENT, fontsize=12)
    ax.text(1.5, -0.55, "a의 그림자: |a| cos θ", ha="center", fontsize=11.5, color=INK)
    ax.set_title("내적 a · b = (b 위에 드리운 a의 그림자 길이) × (b의 길이) = |a| |b| cos θ", fontsize=12)
    save(fig, "fig02_shadow.png")


def fig03_angles():
    """각도에 따라 내적의 부호가 바뀐다."""
    fig = plt.figure(figsize=(13, 6.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1])
    b = np.array([2.0, 0.0])
    cases = [(35, "같은 쪽(예각)", "+", GOOD), (90, "직각", "0", INK_2), (145, "반대쪽(둔각)", "−", ACCENT)]
    for k, (deg, name, sign, col) in enumerate(cases):
        ax = fig.add_subplot(gs[0, k])
        plane(ax, (-2.3, 2.6), (-0.9, 2.3))
        t = np.radians(deg)
        a = 2.0 * np.array([np.cos(t), np.sin(t)])
        vec(ax, (0, 0), b, ACCENT, lw=2.4)
        vec(ax, (0, 0), a, DATA, lw=2.6)
        sh = a[0]
        ax.plot([0, sh], [-0.12, -0.12], color=col, lw=6, solid_capstyle="butt", alpha=0.85)
        ax.plot([a[0], a[0]], [0, a[1]], color=FADED, ls="--", lw=1)
        ax.add_patch(Arc((0, 0), 0.9, 0.9, theta1=0, theta2=deg, color=INK_2, lw=1.2))
        dot = a @ b
        ax.text(0.15, 2.05, (f"θ = {deg}°  ·  a · b = {dot:+.2f}".replace("-", "−")) if deg != 90 else "θ = 90°  ·  a · b = 0", fontsize=11, color=col)
        ax.text(0, -0.62, {"+": "그림자가 b 쪽에 → 양수", "0": "그림자가 없다 → 0", "−": "그림자가 b의 반대쪽에 → 음수"}[sign],
                fontsize=10, ha="center" if deg != 145 else "center", color=col)
        ax.set_title(name, fontsize=12, color=col)
    ax = fig.add_subplot(gs[1, :])
    th = np.linspace(0, 180, 361)
    ax.plot(th, np.cos(np.radians(th)), color=DATA, lw=2.4)
    ax.axhline(0, color=FADED, lw=1)
    for deg, _, _, col in cases:
        ax.plot(deg, np.cos(np.radians(deg)), "o", ms=9, color=col, zorder=4)
    ax.fill_between(th, 0, np.cos(np.radians(th)), where=th < 90, color=GOOD_SOFT, alpha=0.7)
    ax.fill_between(th, 0, np.cos(np.radians(th)), where=th > 90, color=ACCENT_SOFT, alpha=0.7)
    ax.set_xticks([0, 30, 60, 90, 120, 150, 180], ["0°", "30°", "60°", "90°", "120°", "150°", "180°"])
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xlabel("두 화살표 사이의 각 θ")
    ax.set_ylabel("cos θ")
    ax.text(5, 0.72, "같은 방향: 1", fontsize=10, color=GOOD)
    ax.text(150, -0.62, "정반대: −1", fontsize=10, color=ACCENT)
    ax.text(92, 0.12, "직각: 0", fontsize=10, color=INK_2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title("cos θ: 같은 방향이면 1, 직각이면 0, 정반대면 −1 (중학교 삼각비의 cos를 90° 너머로 넓힌 것)", fontsize=11)
    plt.tight_layout()
    save(fig, "fig03_angles.png")


def fig04_cosine():
    """코사인 유사도: 길이는 빼고 방향만 견준다(문서의 단어 횟수)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    ax = axes[0]
    plane(ax, (-0.5, 12.5), (-0.5, 10.5), ticks=True)
    docs = {"짧은 축구 기사": (np.array([4, 1]), DATA), "긴 축구 기사": (np.array([12, 3]), DATA),
            "야구 기사": (np.array([3, 8]), ACCENT)}
    for name, (v, c) in docs.items():
        vec(ax, (0, 0), v, c, lw=2.6 if "긴" not in name else 2.0, alpha=1 if "긴" not in name else 0.55)
        dx, dy = (0.4, -0.75) if name.startswith("짧은") else (0.2, 0.25)
        ax.text(v[0] + dx, v[1] + dy, f"{name} {tuple(int(x) for x in v)}", color=c, fontsize=10.5)
    ax.set_xlabel("'골'이 나온 횟수")
    ax.set_ylabel("'안타'가 나온 횟수")
    ax.set_title("단어 횟수 벡터: 같은 주제면 같은 방향, 긴 글은 길이만 길다", fontsize=10.5)
    ax = axes[1]
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    s, l, y = np.array([4, 1]), np.array([12, 3]), np.array([3, 8])
    cos = lambda u, v: u @ v / np.linalg.norm(u) / np.linalg.norm(v)
    rows = [("", "내적", "코사인 유사도"),
            ("짧은 축구 · 긴 축구", f"{s @ l}", f"{cos(s, l):.2f}"),
            ("짧은 축구 · 야구", f"{s @ y}", f"{cos(s, y):.2f}"),
            ("긴 축구 · 야구", f"{l @ y}", f"{cos(l, y):.2f}")]
    for i, (a, b, c) in enumerate(rows):
        yy = 5.1 - i * 0.9
        w = "bold" if i == 0 else "normal"
        ax.text(0.2, yy, a, fontsize=11.5, weight=w)
        ax.text(5.4, yy, b, fontsize=11.5, weight=w, ha="center")
        ax.text(8.2, yy, c, fontsize=11.5, weight=w, ha="center", color=GOOD if c == "1.00" else INK)
    ax.text(0.2, 1.05, "내적은 긴 글일수록 커져서 '긴 축구 기사 · 야구'(60)가\n'짧은 축구 · 야구'(20)보다 커 보인다. 코사인 유사도는 길이로 나눠\n방향만 견주므로 주제가 같으면 1.00이다.", fontsize=10.5, color=INK_2)
    plt.tight_layout()
    save(fig, "fig04_cosine.png")


def fig05_query():
    """내적으로 고르기: 쿼리와 가장 같은 쪽을 가리키는 키 찾기(어텐션 미리보기)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0), gridspec_kw={"width_ratios": [1, 1.1]})
    ax = axes[0]
    plane(ax, (-2.6, 2.8), (-2.2, 2.8))
    q = np.array([1.6, 1.2])
    keys = {"고양이": np.array([2.0, 0.4]), "강아지": np.array([0.9, 2.0]), "자동차": np.array([-1.6, 1.4]),
            "구름": np.array([-0.6, -1.8])}
    cols = {"고양이": GOOD, "강아지": GOOD, "자동차": INK_2, "구름": ACCENT}
    for w, k in keys.items():
        vec(ax, (0, 0), k, cols[w], lw=2.0, alpha=0.9)
        ax.text(k[0] * 1.08 + (0.05 if k[0] > 0 else -0.05), k[1] * 1.08, w, color=cols[w], fontsize=11,
                ha="left" if k[0] > 0 else "right")
    vec(ax, (0, 0), q, DATA, lw=3.2)
    ax.text(q[0] + 0.12, q[1] + 0.05, "질문(쿼리)\n'귀여운 동물'", color=DATA, fontsize=11, weight="bold", va="bottom")
    ax.set_title("쿼리와 키들: 같은 쪽을 가리킬수록 관계가 깊다", fontsize=11)
    ax = axes[1]
    names = list(keys)
    scores = [q @ keys[w] for w in names]
    bars = ax.barh(names[::-1], scores[::-1], color=[cols[w] for w in names[::-1]], height=0.55)
    ax.axvline(0, color=INK_2, lw=1)
    for b_, sc in zip(bars, scores[::-1]):
        ax.text(sc + (0.08 if sc >= 0 else -0.08), b_.get_y() + b_.get_height() / 2, f"{sc:+.2f}".replace("-", "−"), va="center",
                ha="left" if sc >= 0 else "right", fontsize=11)
    ax.set_xlim(-4.4, 4.8)
    ax.set_xlabel("쿼리 · 키 (내적 점수)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title("점수가 큰 키에 더 '주목'한다 — 1.8~1.9의 어텐션", fontsize=11)
    plt.tight_layout()
    save(fig, "fig05_query.png")


def fig06_sliding():
    """미끄러지는 내적(합성곱): 작은 무늬를 신호 위로 밀며 내적."""
    x = np.array([0, 0, 1, 3, 1, 0, 0, 0, 2, 2, 2, 0, 0], dtype=float)
    w = np.array([1, 2, 1], dtype=float) / 4
    y = np.convolve(x, w[::-1], mode="valid")
    fig, axes = plt.subplots(3, 1, figsize=(11, 6.6), gridspec_kw={"height_ratios": [1, 0.55, 1]})
    ax = axes[0]
    ax.bar(range(len(x)), x, color=DATA, width=0.7)
    for i, v in enumerate(x):
        ax.text(i, v + 0.1, f"{v:g}", ha="center", fontsize=10)
    pos = 2
    ax.add_patch(Rectangle((pos - 0.45, -0.3), 2.9, 3.7, fill=False, ec=ACCENT, lw=2, ls="--"))
    ax.set_ylim(-0.4, 3.8)
    ax.set_xticks(range(len(x)))
    ax.set_title("신호 x (숫자 13개)", fontsize=11, loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax = axes[1]
    ax.axis("off")
    ax.set_xlim(-0.5, len(x) - 0.5)
    ax.set_ylim(0, 1)
    for j, v in enumerate(w):
        ax.add_patch(Rectangle((pos + j - 0.4, 0.25), 0.8, 0.5, fc=ACCENT_SOFT, ec=ACCENT))
        ax.text(pos + j, 0.5, f"{v:g}", ha="center", va="center", fontsize=11)
    ax.text(pos + 3.0, 0.5, f"← 무늬 w = (0.25, 0.5, 0.25)를 한 칸씩 밀며 내적:  1×0.25 + 3×0.5 + 1×0.25 = {y[pos]:g}",
            va="center", fontsize=10.5)
    ax = axes[2]
    ax.bar(np.arange(len(y)) + 1, y, color=ACCENT, width=0.7)
    for i, v in enumerate(y):
        ax.text(i + 1, v + 0.06, f"{v:g}", ha="center", fontsize=10)
    ax.bar(pos + 1, y[pos], color=ACCENT, edgecolor=INK, lw=2, width=0.7)
    ax.set_xlim(-0.5, len(x) - 0.5)
    ax.set_ylim(0, 2.6)
    ax.set_xticks(range(len(x)))
    ax.set_title("결과 y: 자리마다의 내적 = 부드럽게 다듬은 신호 (2.1의 합성곱, 2.5의 소리 조각과 같은 생각)", fontsize=11, loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    plt.tight_layout()
    save(fig, "fig06_sliding.png")


if __name__ == "__main__":
    fig01_receipt()
    fig02_shadow()
    fig03_angles()
    fig04_cosine()
    fig05_query()
    fig06_sliding()
