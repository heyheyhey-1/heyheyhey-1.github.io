"""
가설 2: 연쇄 지연 - 앞 편의 도착 지연이 같은 기체의 다음 편 출발 지연으로 전파되는가?

세부 가설
  H2a. 앞 편이 15분 이상 늦게 도착하면 다음 편이 15분 이상 늦게 출발할 확률이 더 높다.
  H2b. 예정 회전 여유시간이 길수록 앞 편의 지연이 덜 전파된다.

입력: data/processed/flights_linked_YYYY-MM.parquet (run_all_months.py의 결과, 경로를 안 주면 2026-01)
출력: 콘솔 결과 + figures/ 폴더의 그래프 2개
'# %%'로 나뉜 셀 단위라서 VS Code나 Jupyter에서 셀별로 실행할 수 있다.
"""
# %% 0. 설정
import sys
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

# 사용법: python hypothesis2.py [분석할 parquet 경로]  (생략하면 2026-01 파일)
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/processed/flights_linked_2026-01.parquet")
TAG = DATA.stem.replace("flights_linked", "").strip("_")   # 월별 파일이면 '2026-01' 같은 라벨
SUFFIX = f"_{TAG}" if TAG else ""
FIG = Path("figures")
FIG.mkdir(exist_ok=True)

LATE = 15          # 지연 기준(분): BTS의 '지연' 정의와 같다
MAX_TURN = 240     # 주분석에 쓰는 최대 예정 회전 여유시간(분). 이보다 길면 밤샘 주기로 보고 제외
BINS = [0, 40, 50, 60, 90, 120, MAX_TURN + 1]
LABELS = ["<40", "40-50", "50-60", "60-90", "90-120", "120-240"]


# %% 1. 분석 대상 고르기
df = pd.read_parquet(DATA)
# 취소/회항편은 지연 값이 없으므로 운항편만 사용
op = df[(df["cancelled"] == 0) & (df["diverted"] == 0)].copy()
# 연결이 믿을 만하고(valid_link), 밤샘 주기가 아닌 연결만 분석
v = op[op["valid_link"] & (op["sched_turnaround"] <= MAX_TURN)].copy()
v["prev_late"] = v["prev_arr_delay"] >= LATE
v["dep_late"] = v["dep_delay"] >= LATE
v["turn_bin"] = pd.cut(v["sched_turnaround"], bins=BINS, labels=LABELS, right=False)

print(f"운항편 {len(op):,} -> 분석 대상(연결 유효, 회전 {MAX_TURN}분 이하) {len(v):,}편")
print(f"앞 편이 15분 이상 늦은 비율 {v['prev_late'].mean():.1%}")


# %% 2. H2a: 앞 편이 늦으면 다음 편도 늦게 출발하는가?
table = pd.crosstab(v["prev_late"], v["dep_late"])
rate = v.groupby("prev_late")["dep_late"].mean()
chi2, p_chi, _, _ = stats.chi2_contingency(table)
print("\n[H2a] 다음 편 15분 이상 지연 출발 비율")
print(f"  앞 편 정시(15분 미만): {rate[False]:.1%}   앞 편 지연(15분 이상): {rate[True]:.1%}")
print(f"  차이 {100 * (rate[True] - rate[False]):.1f}%p, 위험비 {rate[True] / rate[False]:.2f}배, 카이제곱 p={p_chi:.2e}")

# 지연 분포가 심하게 치우쳐 있어 t-검정 대신 순위 기반 검정을 사용
late_group = v.loc[v["prev_late"], "dep_delay"]
ok_group = v.loc[~v["prev_late"], "dep_delay"]
u, p_u = stats.mannwhitneyu(late_group, ok_group, alternative="greater")
effect = 2 * u / (len(late_group) * len(ok_group)) - 1   # 순위 이연상관: -1~1, 클수록 효과가 큼
print(f"  출발 지연 중앙값 {late_group.median():.0f}분 vs {ok_group.median():.0f}분, "
      f"Mann-Whitney p={p_u:.2e}, 효과크기 r={effect:.2f}")

rho, p_rho = stats.spearmanr(v["prev_arr_delay"], v["dep_delay"])
print(f"  Spearman 상관(앞 편 도착 지연, 다음 편 출발 지연) rho={rho:.2f}, p={p_rho:.2e}")
print("  주의: 표본이 매우 커서 p값은 거의 항상 0에 가깝다. 효과크기를 함께 봐야 한다.")


# %% 3. H2b: 회전 여유시간별 전파 정도
def slope_ci(sub):
    """앞 편 도착 지연(분)이 1분 늘 때 다음 편 출발 지연이 몇 분 늘어나는지(전파 계수)와 95% 신뢰구간."""
    res = stats.linregress(sub["prev_arr_delay"], sub["dep_delay"])
    return pd.Series({"slope": res.slope, "lo": res.slope - 1.96 * res.stderr,
                      "hi": res.slope + 1.96 * res.stderr, "n": len(sub)})


# 앞 편이 일찍 도착한 경우는 다음 편에 영향이 없으므로 늦게 도착한 경우만 회귀에 사용
late_arr = v[v["prev_arr_delay"] > 0]
slopes = late_arr.groupby("turn_bin", observed=True).apply(slope_ci)
# 앞 편이 15분 이상 늦은 경우, 다음 편도 15분 이상 늦게 출발한 비율
prop = v[v["prev_late"]].groupby("turn_bin", observed=True)["dep_late"].agg(["mean", "size"])

summary = slopes.join(prop.rename(columns={"mean": "late_rate", "size": "n_prev_late"}))
print("\n[H2b] 예정 회전 여유시간(분)별 전파")
print(summary.round(3).to_string())

groups = [g["dep_delay"].to_numpy() for _, g in v[v["prev_late"]].groupby("turn_bin", observed=True)]
h, p_h = stats.kruskal(*groups)
print(f"  Kruskal-Wallis(앞 편 지연 {LATE}분 이상인 편의 출발 지연, 구간 간 차이) H={h:.0f}, p={p_h:.2e}")


# %% 4. 보강 확인 1: 회전 상한을 바꿔도 결과가 유지되는가?
print("\n[보강 1] 회전 여유시간 상한별 Spearman 상관")
base = op[op["valid_link"]]
for cap in (120, 240, 720):
    s = base[base["sched_turnaround"] <= cap]
    r, _ = stats.spearmanr(s["prev_arr_delay"], s["dep_delay"])
    print(f"  {cap:>3}분 이하: n={len(s):,}, rho={r:.2f}")


# %% 5. 보강 2: 같은 공항·같은 날의 공통 원인(악천후 등)을 걷어내도 남는가?
# 앞 편과 다음 편이 둘 다 늦은 이유가 '전파'가 아니라 같은 날 같은 공항의 혼잡일 수 있다.
# 공항-날짜별 평균 출발 지연을 뺀 값으로 다시 상관을 본다 (대략적인 보정이다).
op["dep_adj"] = op["dep_delay"] - op.groupby(["origin", "flight_date"])["dep_delay"].transform("mean")
v = v.join(op["dep_adj"])
r_raw, _ = stats.spearmanr(v["prev_arr_delay"], v["dep_delay"])
r_adj, _ = stats.spearmanr(v["prev_arr_delay"], v["dep_adj"])
print(f"\n[보강 2] 상관 rho: 원래 {r_raw:.2f} -> 공항-날짜 평균 보정 후 {r_adj:.2f}")
print("  보정 후에도 양의 상관이 남으면 단순한 같은 날 혼잡만으로는 설명이 안 된다는 뜻이다. 인과 증명은 아니다.")


# %% 6. 보강 3: BTS가 기록한 지연 사유 중 '늦은 항공기'의 비중
cause_cols = ["carrier_delay", "weather_delay", "nas_delay", "security_delay", "late_aircraft_delay"]
applicable = op[op["delay_cause_applicable"]]   # 도착 지연 15분 이상인 편만 사유가 기록됨
share = applicable[cause_cols].sum() / applicable[cause_cols].sum().sum()
print("\n[보강 3] 지연 사유별 지연 시간 비중 (도착 지연 15분 이상인 편)")
print((share * 100).round(1).to_string())


# %% 7. 그래프 1: 앞 편 도착 지연에 따른 다음 편 출발 지연
fig, ax = plt.subplots(figsize=(7, 4.5))
edges = np.arange(-30, 125, 10)
for name, mask, color in [("회전 60분 미만", v["sched_turnaround"] < 60, "tab:red"),
                          ("회전 90~240분", v["sched_turnaround"] >= 90, "tab:blue")]:
    s = v[mask].copy()
    s["x"] = pd.cut(s["prev_arr_delay"].clip(-30, 120), edges, include_lowest=True)
    g = s.groupby("x", observed=True)["dep_delay"].agg(["median", "size"])
    g = g[g["size"] >= 100]
    xs = [iv.mid for iv in g.index]
    ax.plot(xs, g["median"], marker="o", color=color, label=name)
ax.axhline(0, color="gray", lw=0.8)
ax.set_xlabel("앞 편 도착 지연(분, -30~120분 범위로 자름)")
ax.set_ylabel("다음 편 출발 지연 중앙값(분)")
ax.set_title("회전 시간이 짧을수록 늦은 도착이 더 많이 전파된다")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / f"h2_delay_propagation{SUFFIX}.png", dpi=150)


# %% 8. 그래프 2: 회전 여유시간별 전파 계수
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
x = np.arange(len(summary))
axes[0].errorbar(x, summary["slope"], yerr=[summary["slope"] - summary["lo"], summary["hi"] - summary["slope"]],
                 fmt="o-", capsize=4)
axes[0].set_xticks(x, summary.index)
axes[0].set_xlabel("예정 회전 시간(분)")
axes[0].set_ylabel("도착 지연 1분당 출발 지연(분)")
axes[0].set_title("전파 계수 (95% 신뢰구간)")
axes[1].bar(x, summary["late_rate"] * 100, color="tab:orange")
axes[1].set_xticks(x, summary.index)
axes[1].set_xlabel("예정 회전 시간(분)")
axes[1].set_ylabel("다음 편이 15분 이상 늦게 출발한 비율(%)")
axes[1].set_title("앞 편이 15분 이상 늦게 도착한 경우")
fig.tight_layout()
fig.savefig(FIG / f"h2_turnaround_effect{SUFFIX}.png", dpi=150)
print(f"\n그래프 저장: {FIG}/")
