"""
BTS On-Time 데이터 전처리(A 역할) + 이전 편 연결(B 역할)

사용 예
  # 개발용 샘플(앞 3일)로 실행 (기본)
  python preprocess_flights.py --input data/raw/T_ONTIME_REPORTING.csv
  # 전체 월 처리
  python preprocess_flights.py --input data/raw/원본.csv --full
  # 월별 파일로 저장 (여러 달을 처리할 때 파일이 덮어써지지 않게 --tag 사용)
  python preprocess_flights.py --input data/raw/ontime_2026-01.csv --full --tag 2026-01
  # A가 준 정리 파일에 연결 컬럼만 적용
  python preprocess_flights.py --from-clean data/processed/flights_clean.parquet --full
"""
import argparse
from pathlib import Path

import pandas as pd

# 새 형식(T_ONTIME_REPORTING.csv): 컬럼명이 FL_DATE, TAIL_NUM 같은 대문자 스네이크 형식.
# 이 형식에는 편명(flight_num)과 거리(distance)가 없어서 빈 컬럼으로 채운다.
RENAME_NEW = {
    "FL_DATE": "flight_date",
    "OP_UNIQUE_CARRIER": "carrier",
    "TAIL_NUM": "tail_num",
    "ORIGIN": "origin",
    "DEST": "dest",
    "CRS_DEP_TIME": "crs_dep_time",
    "DEP_TIME": "dep_time",
    "CRS_ARR_TIME": "crs_arr_time",
    "ARR_TIME": "arr_time",
    "DEP_DELAY": "dep_delay",
    "ARR_DELAY": "arr_delay",
    "CANCELLED": "cancelled",
    "DIVERTED": "diverted",
    "CANCELLATION_CODE": "cancel_code",
    "CARRIER_DELAY": "carrier_delay",
    "WEATHER_DELAY": "weather_delay",
    "NAS_DELAY": "nas_delay",
    "SECURITY_DELAY": "security_delay",
    "LATE_AIRCRAFT_DELAY": "late_aircraft_delay",
}

# 기존 형식(On_Time_Reporting_Carrier_...csv): 원본 컬럼 -> 합의한 이름
# (이 목록에 없는 컬럼은 읽지 않음: 메모리 절약 + 빈 마지막 컬럼 자동 제외)
RENAME_OLD = {
    "FlightDate": "flight_date",
    "Reporting_Airline": "carrier",
    "Tail_Number": "tail_num",
    "Flight_Number_Reporting_Airline": "flight_num",
    "Origin": "origin",
    "Dest": "dest",
    "CRSDepTime": "crs_dep_time",   # hhmm, 변환 후 버림
    "DepTime": "dep_time",          # hhmm, 검증용으로만 사용
    "CRSArrTime": "crs_arr_time",   # hhmm, 변환 후 버림
    "ArrTime": "arr_time",          # hhmm, 검증용으로만 사용
    "DepDelay": "dep_delay",
    "ArrDelay": "arr_delay",
    "Cancelled": "cancelled",
    "Diverted": "diverted",
    "CancellationCode": "cancel_code",
    "Distance": "distance",
    "CarrierDelay": "carrier_delay",
    "WeatherDelay": "weather_delay",
    "NASDelay": "nas_delay",
    "SecurityDelay": "security_delay",
    "LateAircraftDelay": "late_aircraft_delay",
}

CLEAN_COLS = [
    "flight_date", "carrier", "tail_num", "flight_num", "origin", "dest",
    "sched_dep_dt", "actual_dep_dt", "sched_arr_dt", "actual_arr_dt",
    "dep_delay", "arr_delay", "cancelled", "diverted", "cancel_code", "distance",
    "carrier_delay", "weather_delay", "nas_delay", "security_delay",
    "late_aircraft_delay", "delay_cause_applicable",
]
LINK_COLS = ["prev_arr_delay", "prev_dest", "prev_sched_arr_dt", "sched_turnaround", "valid_link"]
DT_COLS = ["sched_dep_dt", "actual_dep_dt", "sched_arr_dt", "actual_arr_dt", "prev_sched_arr_dt"]

# 예정 회전 여유시간(분)이 이 범위를 벗어나면 연결을 무효 처리 (시간대/데이터 오류 걸러내기)
MIN_TURN_MIN, MAX_TURN_MIN = 0, 720


def parse_flight_date(series):
    """'2025-10-01' 또는 '1/1/2026 12:00:00 AM' 두 형식을 모두 날짜(자정)로 바꾼다."""
    first = str(series.dropna().iloc[0])
    fmt = "%m/%d/%Y %I:%M:%S %p" if "/" in first else None
    return pd.to_datetime(series, format=fmt).dt.normalize()


def read_raw(path):
    """파일 형식을 자동 판별해서 필요한 컬럼만 읽고 합의한 이름으로 바꾼다."""
    header = pd.read_csv(path, nrows=0).columns
    rename = RENAME_NEW if "FL_DATE" in header else RENAME_OLD
    tail_col = next(k for k, v in rename.items() if v == "tail_num")
    df = pd.read_csv(path, usecols=[c for c in rename if c in header],
                     dtype={tail_col: "string"}, low_memory=False).rename(columns=rename)
    df["flight_date"] = parse_flight_date(df["flight_date"])
    # 없는 컬럼은 빈 값으로 채워 이후 코드가 같은 컬럼 구성을 가정할 수 있게 함
    if "flight_num" not in df:
        df["flight_num"] = pd.array([pd.NA] * len(df), dtype="Int64")
    if "distance" not in df:
        df["distance"] = pd.array([pd.NA] * len(df), dtype="Float64")
    return df


def hhmm_to_timedelta(series):
    """hhmm(예: 615, 2400) -> 자정 기준 경과 시간. 2400은 24시간이 되어 다음 날 00:00으로 자연스럽게 처리된다."""
    v = pd.to_numeric(series, errors="coerce")
    return pd.to_timedelta(v // 100 * 60 + v % 100, unit="m")


def clean(df):
    """A 역할: 시각을 datetime으로 만들고 취소/회항/결측은 그대로 둔다."""
    df = df.copy()
    df["flight_date"] = pd.to_datetime(df["flight_date"])
    df["tail_num"] = df["tail_num"].str.strip().str.upper()  # 'N'으로 시작하지 않는 번호도 그대로 유지

    dep_td = hhmm_to_timedelta(df["crs_dep_time"])
    arr_td = hhmm_to_timedelta(df["crs_arr_time"])
    df["sched_dep_dt"] = df["flight_date"] + dep_td
    # 도착 시각이 출발 시각보다 이르면 자정을 넘긴 것이므로 +1일
    next_day = pd.to_timedelta((arr_td < dep_td).astype(int), unit="D")
    df["sched_arr_dt"] = df["flight_date"] + arr_td + next_day

    # 실제 시각은 hhmm을 직접 파싱하지 않고 '예정 시각 + 지연(분)'으로 계산한다.
    # 예정일 이후로 넘어간 출발(예: 2330 예정 -> 0030 출발)과 2400 표기를 한 번에 해결한다.
    df["actual_dep_dt"] = df["sched_dep_dt"] + pd.to_timedelta(df["dep_delay"], unit="m")
    df["actual_arr_dt"] = df["sched_arr_dt"] + pd.to_timedelta(df["arr_delay"], unit="m")

    # 지연 사유 컬럼은 도착 지연 15분 이상인 편에만 값이 있다. 결측 = 원인 0이 아니라 '기록 대상 아님'
    df["delay_cause_applicable"] = df["arr_delay"] >= 15
    return df


def clock_consistency(df):
    """계산한 실제 시각의 시:분이 원본 DepTime/ArrTime과 일치하는 비율 (2400은 0으로 간주)."""
    result = {}
    for kind, dt_col, raw_col in [("dep", "actual_dep_dt", "dep_time"), ("arr", "actual_arr_dt", "arr_time")]:
        ok = df.dropna(subset=[dt_col, raw_col])
        clock = ok[dt_col].dt.hour * 100 + ok[dt_col].dt.minute
        result[kind] = float((clock == ok[raw_col] % 2400).mean())
    return result


def add_links(df):
    """B 역할: 같은 기체의 직전 운항편 정보를 붙인다. 취소/회항편은 체인에서 제외한다."""
    df = df.sort_values(["tail_num", "sched_dep_dt", "flight_num"]).reset_index(drop=True)
    op = df[(df["cancelled"] == 0) & (df["diverted"] == 0) & df["tail_num"].notna()].copy()
    # 기체가 실제로 움직인 순서는 '실제 출발 시각' 기준이다 (기체 교체로 예정 순서와 어긋나는 경우 보정)
    op = op.sort_values(["tail_num", "actual_dep_dt", "flight_num"])

    g = op.groupby("tail_num", sort=False)
    op["prev_arr_delay"] = g["arr_delay"].shift(1)
    op["prev_dest"] = g["dest"].shift(1)
    op["prev_sched_arr_dt"] = g["sched_arr_dt"].shift(1)
    # 직전 편 도착 공항 = 이번 편 출발 공항이므로 두 시각은 같은 시간대 -> 뺄셈이 안전하다.
    # 회전 여유시간은 '예정' 기준 (실제 도착 기준으로 만들면 ML에서 데이터 누수)
    op["sched_turnaround"] = (op["sched_dep_dt"] - op["prev_sched_arr_dt"]).dt.total_seconds() / 60
    op["valid_link"] = (op["prev_dest"] == op["origin"]) & op["sched_turnaround"].between(MIN_TURN_MIN, MAX_TURN_MIN)

    out = df.join(op[LINK_COLS])
    out["valid_link"] = out["valid_link"].fillna(False).astype(bool)
    return out


def save(df, path):
    """parquet 저장, pyarrow가 없으면 CSV로 대신 저장."""
    try:
        df.to_parquet(path, index=False)
        print(f"저장: {path}")
    except ImportError:
        csv_path = path.with_suffix(".csv")
        df.to_csv(csv_path, index=False)
        print(f"pyarrow가 없어 CSV로 저장: {csv_path} (읽을 때 parse_dates={DT_COLS} 지정)")


def load_clean(path):
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, parse_dates=["flight_date"] + [c for c in DT_COLS if c != "prev_sched_arr_dt"],
                       dtype={"tail_num": "string"})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", help="BTS 원본 CSV")
    p.add_argument("--from-clean", help="A가 만든 정리 파일(연결만 적용할 때)")
    p.add_argument("--full", action="store_true", help="전체 처리 (기본은 개발용 샘플)")
    p.add_argument("--end-date", default=None, help="샘플 마지막 날짜(미지정 시 첫날부터 3일)")
    p.add_argument("--outdir", default="data/processed")
    p.add_argument("--tag", help="월 라벨(예: 2026-01). 지정하면 flights_linked_2026-01.parquet처럼 월별 파일로 저장")
    args = p.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ("" if args.full else "_sample")

    if args.from_clean:
        df = load_clean(args.from_clean)
    else:
        raw = read_raw(args.input)
        if not args.full:
            # 기본: 데이터의 첫날부터 3일. 월이 다른 파일을 써도 비지 않는다.
            end = pd.Timestamp(args.end_date) if args.end_date else raw["flight_date"].min() + pd.Timedelta(days=2)
            raw = raw[raw["flight_date"] <= end]
        df = clean(raw)
        cons = clock_consistency(df)
        print(f"시각 일치율 출발 {cons['dep']:.4%} / 도착 {cons['arr']:.4%}")
        save(df[CLEAN_COLS], outdir / f"flights_clean{suffix}.parquet")

    linked = add_links(df[CLEAN_COLS])
    save(linked, outdir / f"flights_linked{suffix}.parquet")

    # 검증 체크리스트
    print(f"행 수 {len(linked):,} | 취소 {int(linked['cancelled'].sum()):,} | 회항 {int(linked['diverted'].sum()):,}")
    print(f"valid_link 비율(운항편 기준): {linked.loc[linked['cancelled'] == 0, 'valid_link'].mean():.2%}")
    print(linked.loc[linked["valid_link"], "sched_turnaround"].describe().round(1).to_string())


if __name__ == "__main__":
    main()
