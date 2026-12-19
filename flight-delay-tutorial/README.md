<!-- 기존 README.md 맨 위(제목 바로 아래)에 붙여 넣으세요. 기존 '핵심 결과' 내용은 그대로 두면 됩니다. -->

## 📖 튜토리얼 바로 보기

**[▶ 항공편 지연은 어떻게 번지는가: 연쇄 지연(Carryover Delay)의 데이터 분석](https://heyheyhey-1.github.io/flight-delay-tutorial/)**

- 작성자: 20252843 이상민, 20252978 목주찬
- 과목: 숭실대학교 21501755 AI and Data Analysis Practice 기말 튜토리얼
- Markdown 설명과 Python 코드가 섞인 노트북: [`flight_delay_tutorial.ipynb`](flight_delay_tutorial.ipynb) (위 링크는 이 노트북을 HTML로 내보낸 GitHub Pages)
- 개별 스크립트(`preprocess_flights.py`, `hypothesis1.py`, `hypothesis2.py`, `monthly_tests.py`, `ml_model.py` 등)는 노트북의 코드와 같은 로직이며, 터미널에서 단계별로 실행할 때 쓴다.

## 🔁 재현 방법

1. [BTS On-Time 페이지](https://www.transtats.bts.gov/Tables.asp?QO_VQ=EFD)에서 분석할 달의 CSV를 내려받아 압축을 풀고 `flight-delay-tutorial/data/raw/` 에 넣습니다. (용량 때문에 `.gitignore`로 제외되어 GitHub에는 올라가지 않습니다.) 머신러닝은 **최소 5개월**, 월별 검정은 2개월 이상이 필요합니다.
2. `pip install -r requirements.txt`
3. 노트북을 위에서부터 순서대로 실행하거나, 스크립트로 실행합니다.

```bash
cd flight-delay-tutorial
python run_all_months.py     # data/raw/*.csv -> data/processed/ (월별 parquet)
python monthly_summary.py    # 월별 지표
python hypothesis1.py        # 가설 1 (기본: 2026-01)
python hypothesis2.py        # 가설 2
python monthly_tests.py      # 월별 검정 + 메타분석
python ml_model.py           # 머신러닝 (python ml_model.py 0.2 는 빠른 점검용)
```

4. HTML 내보내기: `jupyter nbconvert --to html flight_delay_tutorial.ipynb --output index.html`

## 📚 외부 자료

- 데이터: [BTS On-Time Performance](https://www.transtats.bts.gov/ONTIME/), 지연 원인 보고 방식: [BTS 설명 문서](https://www.bts.gov/topics/airlines-and-airports/understanding-reporting-causes-flight-delays-and-cancellations)
- 통계: [SciPy stats](https://docs.scipy.org/doc/scipy/reference/stats.html), [Meta-analysis](https://en.wikipedia.org/wiki/Meta-analysis), [Cochran–Mantel–Haenszel](https://en.wikipedia.org/wiki/Cochran%E2%80%93Mantel%E2%80%93Haenszel_statistic)
- 머신러닝: [HistGradientBoostingClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html), [roc_auc_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html), [순열 중요도](https://scikit-learn.org/stable/modules/permutation_importance.html)
