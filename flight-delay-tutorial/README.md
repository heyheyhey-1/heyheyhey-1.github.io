# 공항 항공편 지연·결항 데이터로 보는 ‘연쇄 지연(Cascading Delay)’ 구조 분석

이상민, 목주찬

미국 항공편 약 349만 편(2026년 1~6월)으로 "저녁 비행기는 왜 더 늦을까?"를 추적한 데이터 분석 튜토리얼이다.
최종 글(노트북)은 GitHub Pages로 공개한다: https://heyheyhey-1.github.io/flight-delay-tutorial/

## 핵심 결과

- 저녁(18~22시) 출발 편이 아침(6~9시)보다 15분 이상 늦게 뜰 위험이 약 2.8배이고, 6개월 모두 같은 방향이다.
- 저녁 격차의 약 66%는 "앞 편이 늦게 도착한 편이 저녁에 더 많아서"로 설명된다.
- 앞 편이 15분 이상 늦게 도착하면 다음 편이 늦게 출발할 위험이 약 6.5배이고, 예정 회전 시간이 길수록 전파가 줄어든다.
- 앞 편 정보를 더하면 지연 예측 성능(AUC)이 0.69에서 0.87로 오른다.

## 데이터

미국 교통통계국(BTS) On-Time Performance 데이터를 월별 CSV로 받아 사용했다.
다운로드: https://www.transtats.bts.gov/Tables.asp?QO_VQ=EFD (Reporting Carrier On-Time Performance)
기체번호(TAIL_NUM)가 반드시 포함되어야 같은 기체의 앞 편을 연결할 수 있다.
원본 CSV와 처리된 parquet은 용량이 커서 저장소에 올리지 않았다 (`data/` 폴더는 `.gitignore`로 제외).

> ⚠️ `data/` 폴더가 저장소에 없으므로, 제출용 노트북(.ipynb)에도 위 다운로드 링크와 TAIL_NUM 요건을
> 그대로 적어 둘 것 — 독자가 README 없이 노트북만 보고도 데이터를 재현할 수 있어야 한다.

## 재현 방법

```
pip install -r requirements.txt
# 1. data/raw/ 폴더를 만들고 2026년 1~6월 월별 CSV를 넣는다
#    (파일 이름은 상관없다 — 월은 파일명이 아니라 데이터 안 날짜로 자동 인식하고,
#     같은 달 CSV가 중복으로 들어 있어도 한 번만 처리된다)
python run_all_months.py          # 월별 정리 + 이전 편 연결 -> data/processed/
python monthly_summary.py         # 월별 지표 표와 그래프
python monthly_tests.py           # 가설 1·2 월별 검정과 6개월 통합
python hypothesis1.py             # 가설 1 상세 분석 (기본: 2026-01)
python hypothesis2.py             # 가설 2 상세 분석 (기본: 2026-01)
python ml_model.py                # 지연 예측 모델
```

다른 달을 분석하려면 `python hypothesis1.py data/processed/flights_linked_2026-06.parquet`처럼 경로를 준다.
그래프의 한글은 Windows(맑은 고딕)나 Mac(AppleGothic)의 기본 글꼴을 사용한다.

## 파일 설명

| 파일 | 역할 |
|---|---|
| `preprocess_flights.py` | 원본 CSV를 읽어 시각을 변환하고, 같은 기체의 앞 편 정보를 붙인다 |
| `run_all_months.py` | `data/raw/`의 CSV를 월별로 한 번에 처리한다 |
| `monthly_summary.py` | 월별 취소율, 지연율, 연쇄 지표를 표와 그래프로 정리한다 |
| `monthly_tests.py` | 가설 1·2를 월마다 검정하고 메타분석으로 통합한다 |
| `hypothesis1.py` | 가설 1: 저녁에 지연이 쌓이는가, 그 격차를 앞 편 지연이 설명하는가 |
| `hypothesis2.py` | 가설 2: 앞 편의 지연이 다음 편으로 전파되는가, 회전 시간이 완충이 되는가 |
| `ml_model.py` | 15분 이상 지연을 예측하고 어떤 정보가 중요한지 확인한다 |
| `figures/` | 위 스크립트가 만든 그래프 |
| `monthly_summary.csv`, `monthly_tests.csv`, `pooled_results.csv` | 월별 지표, 월별 검정, 통합 결과 |

## 한계

- 미국 2026년 상반기 6개월 데이터이며, 상관 관계이지 인과가 아니다.
- 취소된 편은 기체번호가 비어 있어 연결에서 빠진다.
- 신뢰구간은 편들이 서로 독립이라고 가정하므로 실제 불확실성은 더 크다.
- 연쇄 정보를 이용한 예측은 앞 편이 착륙한 뒤에야 가능해서, 출발까지 남은 시간이 짧을 수 있다.
