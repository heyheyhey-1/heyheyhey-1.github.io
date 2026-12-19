"""
월별 지표 모아보기: data/processed/flights_linked_YYYY-MM.parquet 들을 한 달씩 읽어
지연·취소·연쇄 지연 지표를 표 한 장(monthly_summary.csv)과 그래프로 정리한다.

사용법: python monthly_summary.py
  먼저 월마다  python preprocess_flights.py --input data/raw/<그달>.csv --full --tag YYYY-MM  을 실행해 둘 것.
메모리를 아끼려고 한 달씩 처리하고 지표만 남긴다 (여러 달 원자료를 한꺼번에 합치지 않는다).
"""
# %% 0. 설정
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

LATE = 15        # 지연 기준(분)
MAX_TURN = 240   # 연쇄 분석에 쓰는 최대 예정 회전 여유시간(분)
COLS = ["flight_date", "origin", "sched_dep_dt", "dep_delay", "arr_delay", "cancelled", "diverted",
        "late_aircraft_delay", "carrier_delay", "weather_delay", "nas_delay", "security_delay",
        "delay_cause_applicable", "prev_arr_delay", "sched_turnaround", "valid_link"]


# %% 1. 한 달의 지표 계산
def month_metrics(path):
    """parquet 한 개(한 달)에서 비교할 지표를 dict로 돌려준다."""
    df = pd.read_parquet(path, columns=COLS)
    label = path.stem.replace("flights_linked_", "")
    op = df[(df["cancelled"] == 0) & (df["diverted"] == 0)]

    # 지연 사유 중 '늦은 항공기' 비중: 도착 지연 15분 이상인 편만 사유가 기록돼 있다
    app = op[op["delay_cause_applicable"]]
    cause = app[["carrier_delay", "weather_delay", "nas_delay", "security_delay", "late_aircraft_delay"]].sum()

    # 연쇄 분석 대상: 연결이 유효하고 밤샘 주기가 아닌 연결
    v = op[op["valid_link"] & (op["sched_turnaround"] <= MAX_TURN)]
    prev_late = v["prev_arr_delay"] >= LATE
    dep_late = v["dep_delay"] >= LATE
    late_rate = dep_late.groupby(prev_late).mean()

    def slope(mask):
        """앞 편이 늦게 도착한 경우 앞 편 지연 1분당 다음 편 출발 지연(분) = 전파 계수"""
        s = v[mask & (v["prev_arr_delay"] > 0)]
        return stats.linregress(s["prev_arr_delay"], s["dep_delay"]).slope

    hour = op["sched_dep_dt"].dt.hour
    dep_late_all = op["dep_delay"] >= LATE
    is_m, is_e = (hour >= 6) & (hour < 10), (hour >= 18) & (hour < 23)

    # 가설 1의 분해: 연결이 확인된 편에서 저녁-아침 격차 중 '앞 편이 늦게 도착한 편의 비율' 차이가 설명하는 몫
    linked = op["valid_link"] & (op["sched_turnaround"] <= MAX_TURN)

    def parts(mask):
        s = op[mask & linked]
        pl = s["prev_arr_delay"] >= LATE
        late = s["dep_delay"] >= LATE
        return pl.mean(), late[pl].mean(), late[~pl].mean(), late.mean()

    share_m, _, _, rate_m = parts(is_m)
    _, e_late, e_ok, rate_e = parts(is_e)
    gap = rate_e - rate_m
    gap_cf = e_late * share_m + e_ok * (1 - share_m) - rate_m   # 저녁의 앞 편 지연 비율을 아침 수준으로 맞췄을 때의 격차
    return {
        "month": label,
        "flights": len(df),
        "cancel_rate": df["cancelled"].mean(),
        "divert_rate": df["diverted"].mean(),
        "dep_late_rate": dep_late_all.mean(),
        "arr_late_rate": (op["arr_delay"] >= LATE).mean(),
        "arr_delay_median": op["arr_delay"].median(),
        "arr_delay_mean": op["arr_delay"].mean(),
        "late_rate_morning(6-9h)": dep_late_all[(hour >= 6) & (hour < 10)].mean(),
        "late_rate_evening(18-22h)": dep_late_all[(hour >= 18) & (hour < 23)].mean(),
        "evening_morning_gap_pp": (dep_late_all[is_e].mean() - dep_late_all[is_m].mean()) * 100,
        "gap_explained_by_inbound": 1 - gap_cf / gap,
        "late_aircraft_share": cause["late_aircraft_delay"] / cause.sum(),
        "weather_share": cause["weather_delay"] / cause.sum(),
        "valid_link_share": op["valid_link"].mean(),
        "late_rate_if_prev_ok": late_rate.get(False, np.nan),
        "late_rate_if_prev_late": late_rate.get(True, np.nan),
        "risk_ratio": late_rate.get(True, np.nan) / late_rate.get(False, np.nan),
        "spearman_rho": stats.spearmanr(v["prev_arr_delay"], v["dep_delay"])[0],
        "slope_turn_lt60": slope(v["sched_turnaround"] < 60),
        "slope_turn_90_240": slope(v["sched_turnaround"] >= 90),
    }


# %% 2. 모든 달 모으기
files = sorted(PROCESSED.glob("flights_linked_20??-??.parquet"))
if not files:
    raise SystemExit("월별 파일이 없다. preprocess_flights.py를 --full --tag YYYY-MM 으로 먼저 실행할 것.")
rows = []
for f in files:
    print("처리 중:", f.name)
    rows.append(month_metrics(f))
summary = pd.DataFrame(rows).set_index("month").sort_index()
summary.to_csv("monthly_summary.csv", encoding="utf-8-sig")   # 엑셀에서 한글/숫자 깨짐 방지
pd.set_option("display.width", 200)
print("\n월별 지표 (비율은 0~1)")
print(summary.round(3).T.to_string())


# %% 3. 그래프: 월별 비교
fig, axes = plt.subplots(3, 2, figsize=(11, 10))
x = np.arange(len(summary))
labels = summary.index

axes[0, 0].bar(x, summary["cancel_rate"] * 100, color="tab:gray")
axes[0, 0].set_title("취소율(%)")

axes[0, 1].plot(x, summary["dep_late_rate"] * 100, "o-", label="전체")
axes[0, 1].plot(x, summary["late_rate_morning(6-9h)"] * 100, "s--", label="아침(6-9시)")
axes[0, 1].plot(x, summary["late_rate_evening(18-22h)"] * 100, "^--", label="저녁(18-22시)")
axes[0, 1].set_title("15분 이상 지연 출발 비율(%)")
axes[0, 1].set_ylim(8, 52)
axes[0, 1].legend(loc="upper left", ncol=3, fontsize=8)

axes[1, 0].plot(x, summary["slope_turn_lt60"], "o-", label="회전 60분 미만")
axes[1, 0].plot(x, summary["slope_turn_90_240"], "s-", label="회전 90~240분")
axes[1, 0].set_title("전파 계수(분/분)")
axes[1, 0].legend()

axes[1, 1].bar(x - 0.2, summary["late_aircraft_share"] * 100, 0.4, label="늦은 항공기")
axes[1, 1].bar(x + 0.2, summary["weather_share"] * 100, 0.4, label="날씨")
axes[1, 1].set_title("지연 사유별 지연 시간 비중(%)")
axes[1, 1].set_ylim(0, 55)
axes[1, 1].legend(loc="upper left")

axes[2, 0].bar(x, summary["evening_morning_gap_pp"], color="tab:red")
axes[2, 0].set_title("저녁-아침 지연 출발 비율 차이(%p)")

axes[2, 1].bar(x, summary["gap_explained_by_inbound"] * 100, color="tab:purple")
axes[2, 1].set_ylim(0, 100)
axes[2, 1].set_title("그 격차 중 늦은 앞 편이 설명하는 몫(%)")

for ax in axes.flat:
    ax.set_xticks(x, labels)
fig.tight_layout()
fig.savefig(FIG / "monthly_trends.png", dpi=150)
print("\n저장: monthly_summary.csv, figures/monthly_trends.png")
