"""
머신러닝: 출발이 15분 이상 늦을지 예측하고, 앞 편 정보(연쇄 지연)가 예측에 얼마나 중요한지 확인한다.

질문: 스케줄 정보만으로 예측할 때보다 '앞 편이 얼마나 늦게 도착했는가'를 알면 예측이 얼마나 좋아지는가?

설계
  - 목표: 운항편의 출발 지연이 15분 이상인가 (1/0)
  - 예측 시점 두 가지
      (가) 앞 편이 착륙한 직후: 앞 편의 도착 지연을 알 수 있다. 다만 회전 시간이 짧으면 출발까지 남은 시간도 짧다.
      (나) 예정 출발 30분 전(기본값): 그 시점에 이미 착륙한 앞 편의 도착 지연만 안다. 아직 착륙 전이면 '모름'으로 둔다.
  - 앞 편은 '예정 출발 순서'로 찾는다. 실제 출발 순서로 찾으면 이번 편이 늦게 뜬 결과가 앞 편 선택에 새어 들어간다.
  - 데이터 누수 방지: 출발 후에야 알 수 있는 값(실제 출발 시각, 지연 사유, 같은 날 공항 평균 지연)은 쓰지 않는다.
  - 분할: 시간 순서. 앞 3개월 학습, 다음 1개월 검증(기준값 정하기), 마지막 2개월 테스트. 무작위로 섞지 않는다.
  - 모델: 로지스틱 회귀(기준 모델)와 히스토그램 그래디언트 부스팅, 스케줄만 쓴 모델 vs 앞 편 정보를 더한 모델

입력: data/processed/flights_linked_YYYY-MM.parquet (run_all_months.py의 결과)
출력: 콘솔 결과 + ml_results.csv + figures/ml_*.png
사용법: python ml_model.py [표본 비율] [예측 시점(분)]
        예: python ml_model.py 0.2 는 빠른 점검용, python ml_model.py 1 60 은 출발 60분 전 시점으로 예측 (생략하면 전체, 30분)
필요: scikit-learn 1.4 이상 (오류가 나면 pip install -U scikit-learn)
'# %%'로 나뉜 셀 단위라서 VS Code나 Jupyter에서 셀별로 실행할 수 있다.
"""
# %% 0. 설정
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.preprocessing import OneHotEncoder


def use_korean_font():
    """설치된 한글 폰트를 찾아 그래프 기본 글꼴로 지정한다 (Windows: 맑은 고딕, Mac: AppleGothic)."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR"):
        if name in installed:
            plt.rcParams["font.family"] = name
            break
    else:
        print("한글 폰트를 찾지 못했다. 그래프의 한글이 깨질 수 있다.")
    plt.rcParams["axes.unicode_minus"] = False   # 마이너스 기호 깨짐 방지


use_korean_font()

PROCESSED = Path("data/processed")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
SAMPLE = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0   # 빠른 점검용 표본 비율
SEED = 42
LATE = 15          # 지연 기준(분)
MAX_TURN = 240     # 연결로 인정하는 최대 예정 회전 시간(분). 이보다 길면 밤샘 주기로 보고 연결 없음 처리
LEAD_MIN = int(sys.argv[2]) if len(sys.argv) > 2 else 30   # (나) 시나리오: 예정 출발 몇 분 전에 예측하는가
TOP_AIRPORTS = 200 # 공항 범주는 학습 데이터에서 많이 나온 상위 N개만 쓰고 나머지는 '기타'
COLS = ["carrier", "origin", "dest", "tail_num", "sched_dep_dt", "sched_arr_dt", "dep_delay", "arr_delay",
        "cancelled", "diverted"]
TRAIN_N, VAL_N = 3, 1     # 월 순서대로 앞 3개월 학습, 다음 1개월 검증, 나머지 테스트
t0 = time.time()


# %% 1. 데이터 읽기와 특징(feature) 만들기
def add_features(d):
    """한 달 데이터에서 예측에 쓸 특징과 목표값을 만든다."""
    d = d[(d["cancelled"] == 0) & (d["diverted"] == 0)].copy()      # 출발 지연이 있는 운항편만
    d["hour"] = d["sched_dep_dt"].dt.hour
    d["dow"] = d["sched_dep_dt"].dt.dayofweek
    # 같은 기체의 편을 '예정 출발 순서'로 줄 세운다 (실제 출발 시각은 출발 후에야 알 수 있으므로 쓰지 않는다)
    d = d.sort_values(["tail_num", "sched_dep_dt"])
    g = d.groupby("tail_num", sort=False)
    d["leg_of_day"] = d.groupby(["tail_num", d["sched_dep_dt"].dt.normalize()]).cumcount() + 1

    # 앞 편 정보: 앞 편의 도착 공항 = 이번 편 출발 공항이고 예정 회전 시간이 0~240분이면 연결로 인정
    prev_dest, prev_sched_arr, prev_delay = g["dest"].shift(1), g["sched_arr_dt"].shift(1), g["arr_delay"].shift(1)
    turn = (d["sched_dep_dt"] - prev_sched_arr).dt.total_seconds() / 60
    link = (prev_dest == d["origin"]) & turn.between(0, MAX_TURN)
    d["has_link"] = link.astype(int)
    d["sched_turnaround"] = turn.where(link)
    d["prev_arr_delay"] = prev_delay.where(link)
    # 앞 편이 실제로 착륙한 시각부터 이번 편의 예정 출발까지 남은 시간(분). 음수면 예정 출발 뒤에 착륙했다는 뜻
    d["lead_min"] = (turn - prev_delay).where(link)
    # (나) 예정 출발 30분 전에 이미 착륙한 앞 편의 지연만 알 수 있다
    d["prev_arr_delay_30"] = d["prev_arr_delay"].where(d["lead_min"] >= LEAD_MIN)
    d["inbound_pending_30"] = (link & (d["lead_min"] < LEAD_MIN)).astype(int)   # 연결은 있지만 아직 착륙 전
    d["y"] = (d["dep_delay"] >= LATE).astype(int)
    return d


files = sorted(PROCESSED.glob("flights_linked_20??-??.parquet"))
if len(files) < TRAIN_N + VAL_N + 1:
    raise SystemExit("월별 파일이 5개 이상 필요하다. run_all_months.py를 먼저 실행할 것.")
frames = []
for f in files:
    d = add_features(pd.read_parquet(f, columns=COLS))
    d["month"] = f.stem.replace("flights_linked_", "")
    if SAMPLE < 1:
        d = d.sample(frac=SAMPLE, random_state=SEED)
    frames.append(d)
data = pd.concat(frames, ignore_index=True)
months = sorted(data["month"].unique())
train_m, val_m, test_m = months[:TRAIN_N], months[TRAIN_N:TRAIN_N + VAL_N], months[TRAIN_N + VAL_N:]
tr, va, te = (data[data["month"].isin(m)].reset_index(drop=True) for m in (train_m, val_m, test_m))
print(f"학습 {train_m}: {len(tr):,}편 | 검증 {val_m}: {len(va):,}편 | 테스트 {test_m}: {len(te):,}편")
print(f"15분 이상 지연 출발 비율: 학습 {tr['y'].mean():.1%}, 검증 {va['y'].mean():.1%}, 테스트 {te['y'].mean():.1%}")
print(f"앞 편 연결이 있는 편: 학습 {tr['has_link'].mean():.0%}, 테스트 {te['has_link'].mean():.0%}")
# 예측을 활용할 수 있는 시간: 앞 편이 15분 이상 늦게 도착한 편이 예정 출발 몇 분 전에 착륙했는가
late_in = te[(te["has_link"] == 1) & (te["prev_arr_delay"] >= LATE)]
print(f"앞 편이 15분 이상 늦게 도착한 테스트 편 {len(late_in):,}편: 예정 출발 전에 착륙 {(late_in['lead_min'] >= 0).mean():.0%}, "
      f"{LEAD_MIN}분 전에 이미 착륙 {(late_in['lead_min'] >= LEAD_MIN).mean():.0%}, 착륙~예정 출발 여유 중앙값 {late_in['lead_min'].median():.0f}분")


# %% 2. 입력 만들기 (범주는 학습 데이터 기준으로 정한다)
vocab = {"carrier": list(tr["carrier"].unique()),
         "origin": list(tr["origin"].value_counts().index[:TOP_AIRPORTS]),
         "dest": list(tr["dest"].value_counts().index[:TOP_AIRPORTS])}
SCHEDULE = ["hour", "dow", "carrier", "origin", "dest", "leg_of_day"]       # 스케줄만으로 알 수 있는 정보
PREV = ["has_link", "sched_turnaround", "prev_arr_delay"]                    # (가) 앞 편이 착륙한 직후에 아는 정보
PREV30 = ["has_link", "sched_turnaround", "prev_arr_delay_30", "inbound_pending_30"]   # (나) 예정 출발 30분 전에 아는 정보
MAIN = "스케줄+앞 편(착륙 직후)"                                              # 중요도·오류 분석에 쓰는 대표 모델
CATS = ["carrier", "origin", "dest", "dow"]


def make_X(d, cols):
    """모델 입력 표. 범주형은 category 자료형으로 두고, 학습에 없던 값은 '기타'로 묶는다."""
    X = d[cols].copy()
    for c in ("carrier", "origin", "dest"):
        if c in cols:
            X[c] = pd.Categorical(X[c].where(X[c].isin(vocab[c]), "기타"), categories=vocab[c] + ["기타"])
    if "dow" in cols:
        X["dow"] = pd.Categorical(X["dow"], categories=range(7))
    return X


def make_X_linear(d, cols, encoder=None):
    """로지스틱 회귀용 입력: 범주는 원핫, 숫자는 크기를 맞추고 결측은 0(+연결 여부 표시)으로 채운다."""
    X = make_X(d, cols)
    cat_cols = [c for c in CATS + ["hour"] if c in cols]
    for c in cat_cols:
        X[c] = X[c].astype(str)
    if encoder is None:
        encoder = OneHotEncoder(handle_unknown="ignore").fit(X[cat_cols])
    parts = [encoder.transform(X[cat_cols])]
    num = pd.DataFrame(index=X.index)
    if "leg_of_day" in cols:
        num["leg"] = X["leg_of_day"].clip(upper=10) / 10
    if "prev_arr_delay" in cols:
        num["prev_delay"] = X["prev_arr_delay"].clip(-60, 240).fillna(0) / 60
        num["prev_late"] = (X["prev_arr_delay"] >= LATE).astype(float)
        num["turnaround"] = X["sched_turnaround"].clip(0, MAX_TURN).fillna(0) / 60
        num["has_link"] = X["has_link"].astype(float)
    if len(num.columns):
        parts.append(sparse.csr_matrix(num.to_numpy(dtype=float)))
    return sparse.hstack(parts).tocsr(), encoder


# %% 3. 모델 학습과 평가
def best_f1_threshold(y, p):
    """검증 데이터에서 F1이 가장 큰 기준값(확률이 이 값 이상이면 '지연'으로 예측)"""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    return thr[np.argmax(f1)]


def evaluate(name, p_val, p_test):
    """기준값은 검증 데이터에서 정하고, 테스트 데이터에는 그대로 적용한다."""
    thr = best_f1_threshold(va["y"], p_val)
    pred = p_test >= thr
    tp = (pred & (te["y"] == 1)).sum()
    return {"모델": name, "AUC": roc_auc_score(te["y"], p_test), "PR-AUC": average_precision_score(te["y"], p_test),
            "기준값": thr, "정밀도": tp / max(pred.sum(), 1), "재현율": tp / te["y"].sum(),
            "F1": 2 * tp / (pred.sum() + te["y"].sum())}


results, probs = [], {}
LABEL_PRE = f"스케줄+앞 편(출발 {LEAD_MIN}분 전)"
CONFIGS = [("스케줄", SCHEDULE, True), (MAIN, SCHEDULE + PREV, True), (LABEL_PRE, SCHEDULE + PREV30, False)]
for label, cols, with_linear in CONFIGS:
    # 로지스틱 회귀 (기준 모델)
    if with_linear:
        Xtr, enc = make_X_linear(tr, cols)
        lr = LogisticRegression(max_iter=300, C=1.0).fit(Xtr, tr["y"])
        p_val = lr.predict_proba(make_X_linear(va, cols, enc)[0])[:, 1]
        p_test = lr.predict_proba(make_X_linear(te, cols, enc)[0])[:, 1]
        results.append(evaluate(f"로지스틱 회귀 ({label})", p_val, p_test))
        probs[f"로지스틱 회귀 ({label})"] = p_test
        print(f"  학습 완료: 로지스틱 회귀 ({label})  {time.time() - t0:.0f}초")

    # 그래디언트 부스팅
    gb = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, max_leaf_nodes=31, early_stopping=False,
                                        categorical_features="from_dtype", random_state=SEED)
    gb.fit(make_X(tr, cols), tr["y"])
    p_val = gb.predict_proba(make_X(va, cols))[:, 1]
    p_test = gb.predict_proba(make_X(te, cols))[:, 1]
    results.append(evaluate(f"그래디언트 부스팅 ({label})", p_val, p_test))
    probs[f"그래디언트 부스팅 ({label})"] = p_test
    if label == MAIN:
        best_model, best_cols, best_thr = gb, cols, best_f1_threshold(va["y"], p_val)
    print(f"  학습 완료: 그래디언트 부스팅 ({label})  {time.time() - t0:.0f}초")

res = pd.DataFrame(results).set_index("모델")
res.to_csv("ml_results.csv", encoding="utf-8-sig")
print("\n[테스트 성능] (테스트 기간 지연 비율 %.1f%%, 아무렇게나 찍으면 AUC 0.5)" % (te["y"].mean() * 100))
print(res.round(3).to_string())
auc = res["AUC"]
print(f"앞 편 정보를 더하면 그래디언트 부스팅 AUC가 착륙 직후 기준 {auc[f'그래디언트 부스팅 ({MAIN})'] - auc['그래디언트 부스팅 (스케줄)']:+.3f}, "
      f"출발 {LEAD_MIN}분 전 기준 {auc[f'그래디언트 부스팅 ({LABEL_PRE})'] - auc['그래디언트 부스팅 (스케줄)']:+.3f} 달라진다.")


# %% 4. 어떤 정보가 중요한가: 순열 중요도
# 한 특징의 값을 무작위로 섞었을 때 AUC가 얼마나 떨어지는가. 많이 떨어질수록 그 특징에 의존한다는 뜻이다.
sub = te.sample(n=min(150_000, len(te)), random_state=SEED)
imp = permutation_importance(best_model, make_X(sub, best_cols), sub["y"], scoring="roc_auc",
                             n_repeats=3, random_state=SEED, n_jobs=1)
NAMES = {"hour": "예정 출발 시각", "dow": "요일", "carrier": "항공사", "origin": "출발 공항", "dest": "도착 공항",
         "leg_of_day": "그날 운항 순서", "has_link": "앞 편 연결 여부", "sched_turnaround": "예정 회전 시간",
         "prev_arr_delay": "앞 편 도착 지연", "prev_arr_delay_30": "앞 편 도착 지연(예측 시점 기준)",
         "inbound_pending_30": "앞 편 아직 착륙 전"}
importance = pd.Series(imp.importances_mean, index=[NAMES[c] for c in best_cols]).sort_values(ascending=False)
print("\n[순열 중요도] 값을 섞었을 때 AUC 감소량 (테스트 15만 편 표본)")
print(importance.round(4).to_string())


# %% 5. 오류 분석: 어떤 편을 잘 못 맞히는가
p = probs[f"그래디언트 부스팅 ({MAIN})"]
te = te.assign(p=p, pred=(p >= best_thr).astype(int))
te["시간대"] = pd.cut(te["hour"], [-1, 5, 9, 17, 24], labels=["새벽(0-5시)", "아침(6-9시)", "낮(10-17시)", "저녁(18-23시)"])


def segment_table(by):
    g = te.groupby(by, observed=True)
    return pd.DataFrame({"편수": g.size(), "지연 비율": g["y"].mean(),
                         "재현율": g.apply(lambda s: ((s["pred"] == 1) & (s["y"] == 1)).sum() / max(s["y"].sum(), 1)),
                         "AUC": g.apply(lambda s: roc_auc_score(s["y"], s["p"]) if s["y"].nunique() > 1 else np.nan)})


seg_link = segment_table("has_link").rename(index={0: "앞 편 연결 없음", 1: "앞 편 연결 있음"}).rename_axis("앞 편 연결")
seg_time = segment_table("시간대").rename_axis("출발 시간대")
print("\n[오류 분석 1] 앞 편 연결 여부별")
print(seg_link.round(3).to_string())
print("\n[오류 분석 2] 시간대별")
print(seg_time.round(3).to_string())

# 보정: 예측 확률이 높을수록 실제로 더 자주 늦는가
te["확률 구간"] = pd.cut(te["p"], [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0], include_lowest=True)
calib = te.groupby("확률 구간", observed=True).agg(편수=("y", "size"), 예측확률=("p", "mean"), 실제지연비율=("y", "mean"))
print("\n[오류 분석 3] 예측 확률 구간별 실제 지연 비율")
print(calib.round(3).to_string())

# 가장 크게 놓친 편: 2시간 이상 늦게 떴는데 모델은 거의 정시라고 본 편
miss = te[(te["dep_delay"] >= 120) & (te["p"] < best_thr)].sort_values("p").head(8)
print(f"\n[오류 분석 4] 120분 이상 지연됐지만 모델이 지연 확률을 낮게 본 편 (전체 {int(((te['dep_delay'] >= 120) & (te['p'] < best_thr)).sum()):,}편 중 확률이 가장 낮은 8편)")
print(miss[["month", "carrier", "origin", "hour", "leg_of_day", "prev_arr_delay", "dep_delay", "p"]].round(3).to_string(index=False))


# %% 6. 그래프
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for name, pr in probs.items():
    fpr, tpr, _ = roc_curve(te["y"], pr)
    axes[0].plot(fpr, tpr, label=f"{name} (AUC {res.loc[name, 'AUC']:.3f})")
    prec, rec, _ = precision_recall_curve(te["y"], pr)
    axes[1].plot(rec, prec, label=name)
axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
axes[0].set(xlabel="거짓 양성 비율", ylabel="참 양성 비율(재현율)", title="ROC 곡선 (테스트 기간)")
axes[0].legend(fontsize=7, loc="lower right")
axes[1].axhline(te["y"].mean(), color="k", ls="--", lw=0.8)
axes[1].set(xlabel="재현율", ylabel="정밀도", title="정밀도-재현율 곡선 (점선: 아무렇게나 찍은 수준)")
fig.tight_layout()
fig.savefig(FIG / "ml_roc_pr.png", dpi=150)

fig, ax = plt.subplots(figsize=(7, 4.5))
imp_plot = importance[::-1]
ax.barh(imp_plot.index, imp_plot.values, color="tab:purple")
ax.set(xlabel="값을 섞었을 때 AUC 감소량", title="예측에 중요한 정보 (그래디언트 부스팅, 순열 중요도)")
fig.tight_layout()
fig.savefig(FIG / "ml_importance.png", dpi=150)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
x = np.arange(len(seg_time))
axes[0].bar(x - 0.2, seg_time["지연 비율"] * 100, 0.4, label="실제 지연 비율(%)", color="tab:gray")
axes[0].bar(x + 0.2, seg_time["재현율"] * 100, 0.4, label="재현율(%)", color="tab:red")
axes[0].set_xticks(x, seg_time.index)
axes[0].set(title="시간대별 실제 지연 비율과 재현율")
axes[0].legend()
axes[1].bar(seg_link.index, seg_link["AUC"], color=["tab:gray", "tab:blue"])
axes[1].set(ylim=(0.5, 1.0), ylabel="AUC", title="앞 편 연결 여부별 AUC")
fig.tight_layout()
fig.savefig(FIG / "ml_segments.png", dpi=150)
print(f"\n저장: ml_results.csv, figures/ml_roc_pr.png, ml_importance.png, ml_segments.png  (총 {time.time() - t0:.0f}초)")
