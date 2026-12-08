"""
data/raw 폴더의 월별 CSV를 전부 전처리해서 월별 parquet으로 저장한다.

사용법 (flight-delay-tutorial 폴더에서): python run_all_months.py
  - 월 라벨은 파일 이름이 아니라 데이터 안의 날짜로 정한다 (예: 2026-01). 파일 이름이 뭐든 상관없다.
  - 이미 처리된 달은 건너뛴다. 같은 달 CSV가 두 개 있어도 한 번만 처리된다.
  - 결과: data/processed/flights_clean_YYYY-MM.parquet, flights_linked_YYYY-MM.parquet
이어서 python monthly_summary.py 로 월별 지표를 모아본다.
"""
from pathlib import Path

from preprocess_flights import CLEAN_COLS, add_links, clean, read_raw, save

RAW = Path("data/raw")
OUT = Path("data/processed")
OUT.mkdir(parents=True, exist_ok=True)

files = sorted(RAW.glob("*.csv"))
if not files:
    raise SystemExit("data/raw 에 CSV가 없다.")

for f in files:
    raw = read_raw(f)
    tag = raw["flight_date"].min().strftime("%Y-%m")
    linked_path = OUT / f"flights_linked_{tag}.parquet"
    if linked_path.exists():
        print(f"건너뜀: {f.name} -> {tag} (이미 처리됨)")
        continue
    print(f"처리 중: {f.name} -> {tag} ({len(raw):,}행)")
    df = clean(raw)[CLEAN_COLS]
    save(df, OUT / f"flights_clean_{tag}.parquet")
    save(add_links(df), linked_path)
print("완료")
