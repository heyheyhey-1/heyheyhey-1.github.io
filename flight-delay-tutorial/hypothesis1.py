"""
가설 1: 아침 비행기는 제시간에 뜨고 저녁 비행기는 더 늦게 뜨는가? 그 차이는 하루 동안 쌓이는 연쇄 지연 때문인가?

세부 가설
  H1a. 저녁(18-22시) 출발 편의 지연율이 아침(6-9시) 출발 편보다 높다.
  H1b. 같은 기체의 그날 운항 순서(첫 편, 두 번째 편...)가 뒤로 갈수록 지연율이 높아진다.
  H1c. 앞 편 연결이 확인된 편만 보면, 저녁에 앞 편이 늦게 도착하는 비율이 더 높고 이것이 시간대 격차의 상당 부분을 설명한다.

입력: data/processed/flights_linked_YYYY-MM.parquet (run_all_months.py의 결과, 경로를 안 주면 2026-01)
출력: 콘솔 결과 + figures/ 폴더의 그래프 2개
사용법: python hypothesis1.py [분석할 parquet 경로]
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

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/processed/flights_linked_2026-01.parquet")
TAG = DATA.stem.replace("flights_linked", "").strip("_")   # 월별 파일이면 '2026-01' 같은 라벨
SUFFIX = f"_{TAG}" if TAG else ""
FIG = Path("figures")
FIG.mkdir(exist_ok=True)

LATE = 15          # 지연 기준(분): BTS의 '지연' 정의와 같다
MAX_TURN = 240     # '앞 편이 정시'를 판단할 때 쓰는 연결의 최대 예정 회전 여유시간(분)
MORNING = (6, 10)  # 아침: 예정 출발 6시 이상 10시 미만
EVENING = (18, 23) # 저녁: 예정 출발 18시 이상 23시 미만
BLOCKS = ["이른 아침(5-8시)", "오전(9-11시)", "오후(12-16시)", "저녁(17-21시)", "심야(22-4시)"]


# %% 1. 분석 대상 고르기
df = pd.read_parquet(DATA)
# 취소/회항편은 출발 지연이 없으므로 운항편만 사용
op = df[(df["cancelled"] == 0) & (df["diverted"] == 0)].copy()
op["hour"] = op["sched_dep_dt"].dt.hour            # 출발 공항 현지 시각 기준
op["dep_late"] = op["dep_delay"] >= LATE
op["time_block"] = pd.Categorical(
    np.select([op["hour"].between(5, 8), op["hour"].between(9, 11), op["hour"].between(12, 16),
               op["hour"].between(17, 21)], BLOCKS[:4], default=BLOCKS[4]),
    categories=BLOCKS, ordered=True)

# 기체가 그날 몇 번째로 뜬 편인지 (실제 출발 순서 기준)
op = op.sort_values(["tail_num", "actual_dep_dt"])
op["leg_of_day"] = op.groupby(["tail_num", op["sched_dep_dt"].dt.normalize()]).cumcount() + 1

print(f"운항편 {len(op):,}편, 15분 이상 지연 출발 {op['dep_late'].mean():.1%}")


# %% 2. H1a: 아침 vs 저녁
morning = op[(op["hour"] >= MORNING[0]) & (op["hour"] < MORNING[1])]
evening = op[(op["hour"] >= EVENING[0]) & (op["hour"] < EVENING[1])]
rate_m, rate_e = morning["dep_late"].mean(), evening["dep_late"].mean()
table = np.array([[morning["dep_late"].sum(), (~morning["dep_late"]).sum()],
                  [evening["dep_late"].sum(), (~evening["dep_late"]).sum()]])
chi2, p_chi, _, _ = stats.chi2_contingency(table)
# 지연 분포가 심하게 치우쳐 있어 t-검정 대신 순위 기반 검정을 사용
u, p_u = stats.mannwhitneyu(evening["dep_delay"], morning["dep_delay"], alternative="greater")
effect = 2 * u / (len(evening) * len(morning)) - 1   # 순위 이연상관: -1~1, 클수록 효과가 큼

print("\n[H1a] 15분 이상 지연 출발 비율")
print(f"  아침(6-9시) {rate_m:.1%} (n={len(morning):,})  저녁(18-22시) {rate_e:.1%} (n={len(evening):,})")
print(f"  차이 {100 * (rate_e - rate_m):.1f}%p, 위험비 {rate_e / rate_m:.2f}배, 카이제곱 p={p_chi:.2e}")
print(f"  출발 지연 중앙값 {morning['dep_delay'].median():.0f}분 vs {evening['dep_delay'].median():.0f}분, "
      f"평균 {morning['dep_delay'].mean():.1f}분 vs {evening['dep_delay'].mean():.1f}분")
print(f"  Mann-Whitney p={p_u:.2e}, 효과크기 r={effect:.2f}")
print("  주의: 표본이 매우 커서 p값은 거의 항상 0에 가깝다. 효과크기를 함께 봐야 한다.")

# 시간대 구간 전체 비교
by_block = op.groupby("time_block", observed=True).agg(
    flights=("dep_late", "size"), late_rate=("dep_late", "mean"), median_delay=("dep_delay", "median"))
h, p_h = stats.kruskal(*[g["dep_delay"].to_numpy() for _, g in op.groupby("time_block", observed=True)])
print("\n시간대 구간별")
print(by_block.round(3).to_string())
print(f"  Kruskal-Wallis H={h:.0f}, p={p_h:.2e}")


# %% 3. 보강 1: 특정 항공사 때문이 아닌가? (항공사별로 같은 방향인지)
car = op.groupby("carrier").apply(lambda g: pd.Series({
    "n_morning": ((g["hour"] >= MORNING[0]) & (g["hour"] < MORNING[1])).sum(),
    "n_evening": ((g["hour"] >= EVENING[0]) & (g["hour"] < EVENING[1])).sum(),
    "morning_late": g.loc[(g["hour"] >= MORNING[0]) & (g["hour"] < MORNING[1]), "dep_late"].mean(),
    "evening_late": g.loc[(g["hour"] >= EVENING[0]) & (g["hour"] < EVENING[1]), "dep_late"].mean()}))
car = car[(car["n_morning"] >= 1000) & (car["n_evening"] >= 1000)]
car["gap_pp"] = (car["evening_late"] - car["morning_late"]) * 100
print(f"\n[보강 1] 항공사별 저녁-아침 격차(%p): {(car['gap_pp'] > 0).sum()}/{len(car)}개 항공사에서 저녁이 더 높다")
print(car[["morning_late", "evening_late", "gap_pp"]].round(3).sort_values("gap_pp").to_string())


# %% 4. H1b: 그날 몇 번째 편인가에 따른 지연율
op["leg_group"] = op["leg_of_day"].clip(upper=7)
by_leg = op.groupby("leg_group").agg(flights=("dep_late", "size"), late_rate=("dep_late", "mean"),
                                     median_delay=("dep_delay", "median"))
rho, p_rho = stats.spearmanr(op["leg_of_day"], op["dep_delay"])
print("\n[H1b] 기체의 그날 운항 순서별 (7은 7번째 이상)")
print(by_leg.round(3).to_string())
print(f"  Spearman 상관(운항 순서, 출발 지연) rho={rho:.2f}, p={p_rho:.2e}")


# %% 5. H1c: 저녁에는 '앞 편이 늦게 도착한 편'이 더 많아서 격차가 생기는가?
# 연결이 확인된 편(valid_link, 예정 회전 240분 이하)만 대상으로 격차를 두 요인으로 나눈다.
#   (1) 앞 편이 늦게 도착한 편의 비율(구성 차이)  (2) 앞 편 상태가 같을 때의 지연율(조건부 지연율 차이)
# 연결이 없는 편은 기체 이력이 끊겨 있어 해석하지 않는다(아래 coverage 참고).
linked = op["valid_link"] & (op["sched_turnaround"] <= MAX_TURN)
is_m = (op["hour"] >= MORNING[0]) & (op["hour"] < MORNING[1])
is_e = (op["hour"] >= EVENING[0]) & (op["hour"] < EVENING[1])


def parts(mask):
    """연결된 편에서 앞 편 지연 비율과 앞 편 상태별 지연율을 계산."""
    s = op[mask & linked]
    prev_late = s["prev_arr_delay"] >= LATE
    return {"n": len(s), "share_prev_late": prev_late.mean(),
            "late_if_prev_late": s.loc[prev_late, "dep_late"].mean(),
            "late_if_prev_ok": s.loc[~prev_late, "dep_late"].mean(),
            "late_rate": s["dep_late"].mean()}


pm, pe = parts(is_m), parts(is_e)
# 반사실: 저녁 편의 조건부 지연율은 그대로 두고, 앞 편 지연 비율만 아침 수준이라고 가정
cf_evening = pe["late_if_prev_late"] * pm["share_prev_late"] + pe["late_if_prev_ok"] * (1 - pm["share_prev_late"])
gap, gap_cf = pe["late_rate"] - pm["late_rate"], cf_evening - pm["late_rate"]
decomp = pd.DataFrame({"morning": pm, "evening": pe}).T
print("\n[H1c] 연결이 확인된 편만 (앞 편 지연 = 도착 지연 15분 이상)")
print(decomp.round(3).to_string())
print(f"  격차 {gap * 100:.1f}%p -> 저녁에도 앞 편 지연 비율이 아침 수준({pm['share_prev_late']:.1%})이었다면 {gap_cf * 100:.1f}%p")
print(f"  즉 격차의 약 {(1 - gap_cf / gap):.0%}는 '앞 편이 늦게 도착하는 편이 저녁에 더 많아서'로 설명된다.")
print(f"  coverage: 연결이 확인된 편 비율 아침 {linked[is_m].mean():.0%}, 저녁 {linked[is_e].mean():.0%} "
      f"(아침 편은 밤새 쉰 기체의 첫 편이 많아 연결이 적다)")
print(f"  연결이 없는 저녁 편의 지연율 {op.loc[is_e & ~linked, 'dep_late'].mean():.1%} (n={(is_e & ~linked).sum():,}) "
      "- 앞 구간 취소 등으로 이력이 끊긴 편이 섞여 있을 수 있어 해석에서 제외")
print("  반사실 계산은 구성만 바꾼 단순 계산이다. 인과 증명은 아니다.")


# %% 6. 그래프 1: 시간대별 지연율과 운항 순서별 지연율
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
hourly = op[op["hour"].between(5, 23)].groupby("hour")["dep_late"].agg(["mean", "size"])
hourly = hourly[hourly["size"] >= 500]
axes[0].plot(hourly.index, hourly["mean"] * 100, "o-")
axes[0].axvspan(MORNING[0], MORNING[1] - 1, color="tab:blue", alpha=0.12, label="아침")
axes[0].axvspan(EVENING[0], EVENING[1] - 1, color="tab:red", alpha=0.12, label="저녁")
axes[0].set_xticks(range(5, 24, 2))
axes[0].set_xlabel("예정 출발 시각(현지, 시)")
axes[0].set_ylabel("15분 이상 지연 출발 비율(%)")
axes[0].set_title("지연은 하루 동안 쌓인다")
axes[0].legend()
axes[1].bar(by_leg.index, by_leg["late_rate"] * 100, color="tab:orange")
axes[1].set_xticks(by_leg.index, [str(i) if i < 7 else "7+" for i in by_leg.index])
axes[1].set_xlabel("기체의 그날 운항 순서")
axes[1].set_ylabel("15분 이상 지연 출발 비율(%)")
axes[1].set_title("그날 뒤쪽 편일수록 지연이 잦다")
fig.tight_layout()
fig.savefig(FIG / f"h1_time_of_day{SUFFIX}.png", dpi=150)


# %% 7. 그래프 2: 앞 편 지연 비율을 같게 맞추면 격차가 줄어든다
fig, ax = plt.subplots(figsize=(7, 4.5))
names = ["아침(6-9시)", "저녁(18-22시)", "저녁\n(앞 편 지연 비율을\n아침 수준으로 맞춘 경우)"]
vals = [pm["late_rate"] * 100, pe["late_rate"] * 100, cf_evening * 100]
bars = ax.bar(names, vals, color=["tab:blue", "tab:red", "tab:red"])
bars[2].set_alpha(0.45)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}%", ha="center")
ax.set_ylabel("연결된 편 중 15분 이상 지연 출발 비율(%)")
ax.set_title("저녁 격차의 큰 부분은 늦게 도착한 앞 편에서 온다")
fig.tight_layout()
fig.savefig(FIG / f"h1_gap_decomposition{SUFFIX}.png", dpi=150)
print(f"\n그래프 저장: {FIG}/")
