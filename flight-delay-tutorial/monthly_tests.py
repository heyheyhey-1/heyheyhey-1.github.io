"""
월별 가설 검정 + 통합: 가설 1·2를 월마다 검정하고, 효과크기를 메타분석으로 하나로 합친다.

입력: data/processed/flights_linked_YYYY-MM.parquet (run_all_months.py의 결과)
출력: monthly_tests.csv (월별 효과크기·신뢰구간·p값), pooled_results.csv (통합 결과),
      figures/monthly_tests_forest.png (월별 추정치와 통합 추정치)
사용법: python monthly_tests.py

통합 방법
  - 효과크기마다 월별 추정치와 표준오차를 구하고, 랜덤효과 메타분석(DerSimonian-Laird)으로 합친다.
    위험비는 로그, 상관은 Fisher z로 바꿔서 합친 뒤 되돌린다. 월 간 차이(I2)도 함께 보고한다.
  - 2x2 표(저녁/아침, 앞 편 지연/정시)는 월을 층으로 한 Mantel-Haenszel 통합 위험비도 구한다.
한계: 신뢰구간은 편들이 서로 독립이라고 가정해서 계산한다. 같은 기체나 같은 날의 편은 서로 비슷해서
      실제 불확실성은 이보다 크다. 그래서 p값보다 '월별 효과크기가 얼마나 일관된가'를 중심으로 읽어야 한다.
'# %%'로 나뉜 셀 단위라서 VS Code나 Jupyter에서 셀별로 실행할 수 있다.
"""
# %% 0. 설정
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from scipy import stats


def use_korean_font():
    """설치된 한글 폰트를 찾아 그래프 기본 글꼴로 지정한다 (Windows: 맑은 고딕, Mac: AppleGothic).
    Colab처럼 한글 폰트가 없는 환경에서는 나눔고딕을 자동으로 설치한다."""
    import glob, os, subprocess, sys
    names = ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR")

    def find():
        installed = {f.name for f in font_manager.fontManager.ttflist}
        return next((n for n in names if n in installed), None)

    found = find()
    on_colab = "google.colab" in sys.modules or any(k.startswith("COLAB_") for k in os.environ)
    if found is None and on_colab:       # python 파일을 !python 으로 돌려도 환경 변수로 Colab을 알아낸다
        subprocess.run(["apt-get", "-qq", "-y", "install", "fonts-nanum"], check=False)
        for path in glob.glob("/usr/share/fonts/truetype/nanum/*.ttf"):
            font_manager.fontManager.addfont(path)
        found = find()
    if found:
        plt.rcParams["font.family"] = found
    else:
        print("한글 폰트를 찾지 못했다. 그래프의 한글이 깨질 수 있다.")
    plt.rcParams["axes.unicode_minus"] = False   # 마이너스 기호 깨짐 방지


use_korean_font()

PROCESSED = Path("data/processed")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)

LATE = 15                  # 지연 기준(분)
MAX_TURN = 240             # 연쇄 분석에 쓰는 최대 예정 회전 여유시간(분)
MORNING, EVENING = (6, 10), (18, 23)   # 예정 출발 시각(시) 구간: 아침 6-9시, 저녁 18-22시
TURN_BINS = [0, 40, 50, 60, 90, 120, MAX_TURN + 1]
N_BOOT = 4000
RNG = np.random.default_rng(42)
Z = 1.96
COLS = ["tail_num", "sched_dep_dt", "actual_dep_dt", "dep_delay", "cancelled", "diverted",
        "valid_link", "sched_turnaround", "prev_arr_delay"]


# %% 1. 작은 통계 함수들
def rr_ci(a, n1, c, n0):
    """위험비(노출군 a/n1 대 비노출군 c/n0)와 95% 신뢰구간"""
    rr = (a / n1) / (c / n0)
    se = np.sqrt(1 / a - 1 / n1 + 1 / c - 1 / n0)       # ln(RR)의 표준오차
    return rr, se


def rd_ci(a, n1, c, n0):
    """위험차(비율 차이)와 표준오차"""
    p1, p0 = a / n1, c / n0
    return p1 - p0, np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)


def rho_z(rho, n):
    """Spearman 상관을 Fisher z로 바꾸고 표준오차를 구한다 (Bonett-Wright 근사)"""
    return np.arctanh(rho), np.sqrt((1 + rho ** 2 / 2) / (n - 3))


def mwu(greater, other):
    """Mann-Whitney 검정: greater 쪽이 더 큰가. 효과크기는 순위 이연상관(-1~1)."""
    u, p = stats.mannwhitneyu(greater, other, alternative="greater")
    return 2 * u / (len(greater) * len(other)) - 1, p


def explained_share_boot(cells):
    """가설 1c: 저녁-아침 격차 중 '앞 편이 늦게 도착한 편의 비율 차이'가 설명하는 몫과 부트스트랩 표준오차.
    cells[시간대] = (연결된 편 수, 앞 편 지연 편 수, 그중 늦게 출발, 앞 편 정시 편 수, 그중 늦게 출발)"""
    def draw(c):
        n, npl, lpl, nok, lok = c
        share = RNG.binomial(n, npl / n, N_BOOT) / n
        return share, RNG.binomial(npl, lpl / npl, N_BOOT) / npl, RNG.binomial(nok, lok / nok, N_BOOT) / nok

    def point(c):
        n, npl, lpl, nok, lok = c
        return npl / n, lpl / npl, lok / nok

    def explained(sm, plm, okm, se_, ple, oke):
        rate_m = sm * plm + (1 - sm) * okm
        rate_e = se_ * ple + (1 - se_) * oke
        cf = ple * sm + oke * (1 - sm)          # 저녁의 앞 편 지연 비율을 아침 수준으로 맞췄을 때의 저녁 지연율
        return 1 - (cf - rate_m) / (rate_e - rate_m)

    est = explained(*point(cells["m"]), *point(cells["e"]))
    boots = explained(*draw(cells["m"]), *draw(cells["e"]))
    return est, boots.std(ddof=1)


def random_effects(est, se):
    """DerSimonian-Laird 랜덤효과 통합. (통합값, 신뢰구간 하한, 상한, tau, I2) -- 신뢰구간은 t 분포(k-1)"""
    est, se = np.asarray(est), np.asarray(se)
    w = 1 / se ** 2
    fixed = (w * est).sum() / w.sum()
    q = (w * (est - fixed) ** 2).sum()
    k = len(est)
    c = w.sum() - (w ** 2).sum() / w.sum()
    tau2 = max(0.0, (q - (k - 1)) / c)
    ws = 1 / (se ** 2 + tau2)
    mu = (ws * est).sum() / ws.sum()
    se_mu = np.sqrt(1 / ws.sum())
    t = stats.t.ppf(0.975, k - 1)
    i2 = max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0
    return mu, mu - t * se_mu, mu + t * se_mu, np.sqrt(tau2), i2


def mantel_haenszel_rr(tables):
    """월을 층으로 한 Mantel-Haenszel 통합 위험비와 95% 신뢰구간. tables: [(a, n1, c, n0), ...]"""
    r = s = num = 0.0
    for a, n1, c, n0 in tables:
        n = n1 + n0
        r += a * n0 / n
        s += c * n1 / n
        num += (n1 * n0 * (a + c) - a * c * n) / n ** 2
    rr = r / s
    se = np.sqrt(num / (r * s))
    return rr, np.exp(np.log(rr) - Z * se), np.exp(np.log(rr) + Z * se)


# %% 2. 한 달의 가설 1·2 검정
def month_tests(path):
    """한 달 파일에서 가설 1·2의 효과크기, 신뢰구간, p값을 계산한다."""
    label = path.stem.replace("flights_linked_", "")
    df = pd.read_parquet(path, columns=COLS)
    op = df[(df["cancelled"] == 0) & (df["diverted"] == 0)].copy()
    op["hour"] = op["sched_dep_dt"].dt.hour
    op["late"] = op["dep_delay"] >= LATE
    row, core, tables = {"month": label}, {}, {}

    # ---- 가설 1a: 저녁 vs 아침 ----
    m = op[(op["hour"] >= MORNING[0]) & (op["hour"] < MORNING[1])]
    e = op[(op["hour"] >= EVENING[0]) & (op["hour"] < EVENING[1])]
    a, n1, c, n0 = int(e["late"].sum()), len(e), int(m["late"].sum()), len(m)
    rr, se_ln = rr_ci(a, n1, c, n0)
    rd, se_rd = rd_ci(a, n1, c, n0)
    r_mw, p_mw = mwu(e["dep_delay"], m["dep_delay"])
    row.update({"h1a_morning_rate": c / n0, "h1a_evening_rate": a / n1, "h1a_rd_pp": rd * 100,
                "h1a_rr": rr, "h1a_chi2_p": stats.chi2_contingency([[a, n1 - a], [c, n0 - c]])[1],
                "h1a_mwu_r": r_mw, "h1a_mwu_p": p_mw})
    core["h1a_rr"], core["h1a_rd_pp"] = (np.log(rr), se_ln), (rd * 100, se_rd * 100)
    tables["h1a"] = (a, n1, c, n0)

    # ---- 가설 1b: 기체의 그날 운항 순서가 뒤일수록 지연이 큰가 ----
    op = op.sort_values(["tail_num", "actual_dep_dt"])
    op["leg"] = op.groupby(["tail_num", op["sched_dep_dt"].dt.normalize()]).cumcount() + 1
    rho, p_rho = stats.spearmanr(op["leg"], op["dep_delay"])
    row.update({"h1b_rho": rho, "h1b_p": p_rho})
    core["h1b_rho"] = rho_z(rho, len(op))

    # ---- 가설 1c와 2: 연결이 확인된 편 ----
    v = op[op["valid_link"] & (op["sched_turnaround"] <= MAX_TURN)].copy()
    v["prev_late"] = v["prev_arr_delay"] >= LATE

    cells, rates = {}, {}
    for key, (lo, hi) in {"m": MORNING, "e": EVENING}.items():
        s = v[(v["hour"] >= lo) & (v["hour"] < hi)]
        pl = s["prev_late"]
        cells[key] = (len(s), int(pl.sum()), int(s.loc[pl, "late"].sum()), int((~pl).sum()), int(s.loc[~pl, "late"].sum()))
        rates[key] = s["late"].mean()
    share, share_se = explained_share_boot(cells)
    row.update({"h1c_gap_pp": (rates["e"] - rates["m"]) * 100, "h1c_explained": share})
    core["h1c_explained"] = (share, share_se)

    # ---- 가설 2a: 앞 편이 늦으면 다음 편도 늦는가 ----
    late_g, ok_g = v[v["prev_late"]], v[~v["prev_late"]]
    a, n1, c, n0 = int(late_g["late"].sum()), len(late_g), int(ok_g["late"].sum()), len(ok_g)
    rr, se_ln = rr_ci(a, n1, c, n0)
    rd, se_rd = rd_ci(a, n1, c, n0)
    r_mw, p_mw = mwu(late_g["dep_delay"], ok_g["dep_delay"])
    rho2, p2 = stats.spearmanr(v["prev_arr_delay"], v["dep_delay"])
    row.update({"h2a_rate_if_prev_ok": c / n0, "h2a_rate_if_prev_late": a / n1, "h2a_rd_pp": rd * 100,
                "h2a_rr": rr, "h2a_chi2_p": stats.chi2_contingency([[a, n1 - a], [c, n0 - c]])[1],
                "h2a_mwu_r": r_mw, "h2a_mwu_p": p_mw, "h2a_rho": rho2, "h2a_rho_p": p2})
    core["h2a_rr"], core["h2a_rho"] = (np.log(rr), se_ln), rho_z(rho2, len(v))
    tables["h2a"] = (a, n1, c, n0)

    # ---- 가설 2b: 회전 여유시간이 길수록 덜 전파되는가 ----
    arrived_late = v[v["prev_arr_delay"] > 0]       # 앞 편이 일찍 도착한 경우는 영향이 없으므로 제외

    def slope(mask):
        """앞 편 도착 지연 1분당 다음 편 출발 지연(분) = 전파 계수와 표준오차"""
        s = arrived_late[mask]
        res = stats.linregress(s["prev_arr_delay"], s["dep_delay"])
        return res.slope, res.stderr

    (s_short, se_short), (s_long, se_long) = slope(arrived_late["sched_turnaround"] < 60), slope(arrived_late["sched_turnaround"] >= 90)
    bins = pd.cut(v.loc[v["prev_late"], "sched_turnaround"], TURN_BINS, right=False)
    groups = [g.to_numpy() for _, g in v.loc[v["prev_late"], "dep_delay"].groupby(bins, observed=True)]
    h, p_h = stats.kruskal(*groups)
    row.update({"h2b_slope_short": s_short, "h2b_slope_long": s_long, "h2b_slope_diff": s_short - s_long,
                "h2b_kruskal_H": h, "h2b_kruskal_p": p_h})
    core["h2b_slope_short"], core["h2b_slope_long"] = (s_short, se_short), (s_long, se_long)
    core["h2b_slope_diff"] = (s_short - s_long, np.sqrt(se_short ** 2 + se_long ** 2))
    row["n_flights_operated"], row["n_linked"] = len(op), len(v)
    return row, core, tables


# %% 3. 모든 달 검정
files = sorted(PROCESSED.glob("flights_linked_20??-??.parquet"))
if len(files) < 2:
    raise SystemExit("월별 파일이 2개 이상 필요하다. run_all_months.py를 먼저 실행할 것.")
rows, cores, all_tables = [], [], []
for f in files:
    print("검정 중:", f.name)
    r, c, t = month_tests(f)
    rows.append(r), cores.append(c), all_tables.append(t)
monthly = pd.DataFrame(rows).set_index("month")
monthly.to_csv("monthly_tests.csv", encoding="utf-8-sig")
months = list(monthly.index)

pd.set_option("display.width", 220)
print("\n[월별 검정] 효과크기 중심 (p값은 표본이 커서 대부분 0에 가깝다)")
show = ["h1a_morning_rate", "h1a_evening_rate", "h1a_rd_pp", "h1a_rr", "h1a_mwu_r", "h1b_rho", "h1c_explained",
        "h2a_rate_if_prev_ok", "h2a_rate_if_prev_late", "h2a_rr", "h2a_mwu_r", "h2a_rho",
        "h2b_slope_short", "h2b_slope_long", "h2b_slope_diff"]
print(monthly[show].round(3).T.to_string())


# %% 4. 메타분석으로 통합
# (이름, 변환 종류, 귀무값(효과 없음), 설명)
SPEC = {
    "h1a_rr": ("H1a 저녁/아침 지연 위험비", "log", 1.0),
    "h1a_rd_pp": ("H1a 저녁-아침 지연율 차이(%p)", "lin", 0.0),
    "h1b_rho": ("H1b 운항 순서-지연 상관", "z", 0.0),
    "h1c_explained": ("H1c 격차 중 앞 편 지연이 설명하는 몫", "lin", 0.0),
    "h2a_rr": ("H2a 앞 편 지연 시 다음 편 지연 위험비", "log", 1.0),
    "h2a_rho": ("H2a 앞 편 도착지연-다음 편 출발지연 상관", "z", 0.0),
    "h2b_slope_short": ("H2b 전파 계수 (회전 60분 미만)", "lin", 0.0),
    "h2b_slope_long": ("H2b 전파 계수 (회전 90~240분)", "lin", 0.0),
    "h2b_slope_diff": ("H2b 전파 계수 차이 (짧음-김)", "lin", 0.0),
}


def back(x, kind):
    """변환된 값을 원래 단위로 되돌린다."""
    return np.exp(x) if kind == "log" else np.tanh(x) if kind == "z" else x


pooled_rows = []
for key, (name, kind, null) in SPEC.items():
    est = np.array([c[key][0] for c in cores])
    se = np.array([c[key][1] for c in cores])
    mu, lo, hi, tau, i2 = random_effects(est, se)
    lo_m, hi_m = back(est - Z * se, kind), back(est + Z * se, kind)
    supports = int((lo_m > null).sum())           # 월별 신뢰구간이 효과 없음(귀무값)보다 확실히 큰 달의 수
    pooled_rows.append({"지표": name, "통합 추정치": back(mu, kind), "95% 하한": back(lo, kind), "95% 상한": back(hi, kind),
                        "월별 최소": back(est.min(), kind), "월별 최대": back(est.max(), kind),
                        "I2(월 간 이질성)": i2, "효과 확인된 달": f"{supports}/{len(est)}"})
pooled = pd.DataFrame(pooled_rows).set_index("지표")

# Mantel-Haenszel 통합 위험비: 월을 층으로 두고 편 전체를 합친 값
mh = {name: mantel_haenszel_rr([t[key] for t in all_tables]) for key, name in [("h1a", "H1a 저녁/아침 지연 위험비"), ("h2a", "H2a 앞 편 지연 시 다음 편 지연 위험비")]}
for name, (rr, lo, hi) in mh.items():
    pooled.loc[name, ["MH 통합 위험비", "MH 하한", "MH 상한"]] = [rr, lo, hi]
pooled.to_csv("pooled_results.csv", encoding="utf-8-sig")
print(f"\n[통합 결과] {months[0]} ~ {months[-1]} {len(months)}개월, 랜덤효과 메타분석 (95% 신뢰구간은 t 분포)")
print(pooled.round(3).to_string())
print("\n읽는 법: '효과 확인된 달'은 그 달 신뢰구간이 효과 없음 기준(위험비 1, 상관·차이 0)을 확실히 넘은 달의 수다.")
print("I2가 높으면 달마다 크기가 많이 다르다는 뜻이다 (방향이 달라서가 아니라 크기가 달라서일 수 있다).")


# %% 5. 그래프: 월별 추정치와 통합 추정치
fig, axes = plt.subplots(3, 3, figsize=(13, 10))
x = np.arange(len(months))
for ax, (key, (name, kind, null)) in zip(axes.flat, SPEC.items()):
    est = np.array([c[key][0] for c in cores])
    se = np.array([c[key][1] for c in cores])
    vals, lo_m, hi_m = back(est, kind), back(est - Z * se, kind), back(est + Z * se, kind)
    mu, lo, hi, _, _ = random_effects(est, se)
    ax.axhspan(back(lo, kind), back(hi, kind), color="tab:blue", alpha=0.15, label="통합 95% 신뢰구간")
    ax.axhline(back(mu, kind), color="tab:blue", lw=1.2, label="통합 추정치")
    ax.axhline(null, color="gray", ls="--", lw=0.8)
    ax.errorbar(x, vals, yerr=[vals - lo_m, hi_m - vals], fmt="o", color="black", capsize=3)
    ax.set_xticks(x, [m[5:] for m in months])
    ax.set_xlabel("월 (2026)")
    ax.set_title(textwrap.fill(name, 22), fontsize=9)
axes[0, 0].legend(fontsize=8)
fig.suptitle("월별 효과크기(검정색, 95% 신뢰구간)와 통합 추정치(파랑)", y=1.0)
fig.tight_layout()
fig.savefig(FIG / "monthly_tests_forest.png", dpi=150)
print("\n저장: monthly_tests.csv, pooled_results.csv, figures/monthly_tests_forest.png")
