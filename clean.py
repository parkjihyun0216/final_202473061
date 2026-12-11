"""Clean the official group B dataset.

Input: raw/따릉이_B.csv, unchanged.
Output: data/clean.csv with only the six requested inputs and the target.
Do not: use identifiers, contact details, or the observed rental count as features.
Failure: stop with a clear error if the source schema or dates are invalid.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
RAW_PATH = ROOT / "raw" / "따릉이_B.csv"
OUTPUT_PATH = ROOT / "data" / "clean.csv"

REQUIRED_COLUMNS = [
    "날짜",
    "요일",
    "대여소번호",
    "대여소유형",
    "거치대수",
    "기온",
    "강수량",
    "풍속",
    "담당자연락처",
    "대여건수",
    "대여수준",
]
WEEKDAYS = ["월", "화", "수", "목", "금", "토", "일"]
WEEKDAY_ALIASES = {
    **{f"{day}요일": day for day in WEEKDAYS},
    **dict(zip(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], WEEKDAYS)),
}
FEATURE_COLUMNS = [
    "요일",
    "대여소유형",
    "거치대수",
    "기온",
    "강수량",
    "풍속",
]
TARGET_COLUMN = "대여수준"
LABELS = {"적음", "많음"}


def clean_data(source: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(source.columns))
    if missing_columns:
        raise ValueError(f"원본에 필요한 열이 없습니다: {', '.join(missing_columns)}")

    raw_rows = len(source)
    raw_dates = pd.to_datetime(source["날짜"], errors="coerce")
    if raw_dates.isna().any():
        raise ValueError(f"날짜를 해석할 수 없는 원본 행이 {int(raw_dates.isna().sum())}개 있습니다.")

    raw_weekdays = source["요일"].astype("string").str.strip()
    normalized_raw_weekdays = raw_weekdays.replace(WEEKDAY_ALIASES)
    unknown_raw_weekdays = ~normalized_raw_weekdays.isin(WEEKDAYS)
    if unknown_raw_weekdays.any():
        values = sorted(raw_weekdays.loc[unknown_raw_weekdays].dropna().unique().tolist())
        raise ValueError(f"알 수 없는 요일 값이 있습니다: {values}")
    raw_weekday_format_changes = int((raw_weekdays != normalized_raw_weekdays).sum())
    raw_expected_weekdays = raw_dates.dt.dayofweek.map(dict(enumerate(WEEKDAYS)))
    raw_weekday_mismatches = int(
        (normalized_raw_weekdays != raw_expected_weekdays).sum()
    )

    raw_temperature_text = source["기온"].astype("string").str.strip()
    raw_temperature_suffix_rows = int(
        raw_temperature_text.str.endswith("도", na=False).sum()
    )
    raw_temperature = pd.to_numeric(
        raw_temperature_text.str.replace("도", "", regex=False),
        errors="coerce",
    )
    raw_temperature_sentinels = int((raw_temperature == -99).sum())
    raw_invalid_rack_rows = int((pd.to_numeric(source["거치대수"], errors="coerce") <= 0).sum())
    raw_missing_rainfall_rows = int(
        pd.to_numeric(source["강수량"], errors="coerce").isna().sum()
    )

    exact_duplicate_rows = int(source.duplicated().sum())
    frame = source.drop_duplicates().copy()

    duplicate_keys = frame.duplicated(["날짜", "대여소번호"], keep=False)
    ambiguous_rows = int(duplicate_keys.sum())
    ambiguous_groups = int(
        frame.loc[duplicate_keys].groupby(["날짜", "대여소번호"]).ngroups
    )
    frame = frame.loc[~duplicate_keys].copy()

    dates = pd.to_datetime(frame["날짜"], errors="coerce")
    if dates.isna().any():
        raise ValueError(f"날짜를 해석할 수 없는 행이 {int(dates.isna().sum())}개 있습니다.")

    source_weekdays = frame["요일"].astype("string").str.strip()
    normalized_weekdays = source_weekdays.replace(WEEKDAY_ALIASES)
    unknown_weekdays = ~normalized_weekdays.isin(WEEKDAYS)
    if unknown_weekdays.any():
        values = sorted(source_weekdays.loc[unknown_weekdays].dropna().unique().tolist())
        raise ValueError(f"알 수 없는 요일 값이 있습니다: {values}")
    expected_weekdays = dates.dt.dayofweek.map(dict(enumerate(WEEKDAYS)))

    temperature_text = frame["기온"].astype("string").str.strip()
    temperature_suffix_rows = int(temperature_text.str.endswith("도", na=False).sum())
    temperature = pd.to_numeric(
        temperature_text.str.replace("도", "", regex=False),
        errors="coerce",
    )
    temperature_sentinels = int((temperature == -99).sum())
    temperature = temperature.mask((temperature < -20) | (temperature > 45))

    rack_capacity = pd.to_numeric(frame["거치대수"], errors="coerce")
    invalid_rack_rows = int((rack_capacity <= 0).sum())
    rack_capacity = rack_capacity.mask(rack_capacity <= 0)

    rainfall = pd.to_numeric(frame["강수량"], errors="coerce")
    missing_rainfall_rows = int(rainfall.isna().sum())
    rainfall = rainfall.mask((rainfall < 0) | (rainfall > 500))

    wind_speed = pd.to_numeric(frame["풍속"], errors="coerce")
    wind_speed = wind_speed.mask((wind_speed < 0) | (wind_speed > 50))

    labels = frame[TARGET_COLUMN].astype("string").str.strip()
    unknown_labels = ~labels.isin(LABELS)
    if unknown_labels.any():
        values = sorted(labels.loc[unknown_labels].dropna().unique().tolist())
        raise ValueError(f"알 수 없는 정답 값이 있습니다: {values}")

    cleaned = pd.DataFrame(
        {
            "요일": expected_weekdays,
            "대여소유형": frame["대여소유형"].astype("string").str.strip(),
            "거치대수": rack_capacity,
            "기온": temperature,
            "강수량": rainfall,
            "풍속": wind_speed,
            TARGET_COLUMN: labels,
        },
        index=frame.index,
    )

    if cleaned["대여소유형"].isna().any():
        raise ValueError("대여소유형에 결측값이 있습니다.")

    cleaned = cleaned[FEATURE_COLUMNS + [TARGET_COLUMN]].reset_index(drop=True)
    audit = [
        f"원본 행 수: {raw_rows}",
        f"원본 요일 표기 정규화 대상: {raw_weekday_format_changes}행",
        f"원본 날짜·요일 불일치: {raw_weekday_mismatches}행 (날짜에서 요일을 다시 계산)",
        f"원본 기온 '도' 접미사: {raw_temperature_suffix_rows}행",
        f"원본 기온 -99 센티널: {raw_temperature_sentinels}행",
        f"원본 0 이하 거치대 수: {raw_invalid_rack_rows}행",
        f"원본 강수량 결측: {raw_missing_rainfall_rows}행",
        f"완전히 같은 중복 행 제거: {exact_duplicate_rows}행",
        f"날짜·대여소번호가 중복된 모호한 묶음 제거: {ambiguous_groups}묶음, {ambiguous_rows}행",
        f"남은 기온 '도' 접미사 제거: {temperature_suffix_rows}행",
        f"남은 기온 -99 센티널 결측 처리: {temperature_sentinels}행",
        f"남은 0 이하 거치대 수 결측 처리: {invalid_rack_rows}행",
        f"남은 강수량 결측: {missing_rainfall_rows}행 (훈련 데이터 중앙값으로 대체)",
        f"정제 행 수: {len(cleaned)}",
        f"정제 열: {', '.join(cleaned.columns)}",
        "담당자연락처·대여소번호·날짜·대여건수 열은 개인정보·식별자·사후 결과 누출 방지를 위해 제외",
    ]
    return cleaned, audit


def main() -> None:
    if not RAW_PATH.is_file():
        raise FileNotFoundError(
            f"그룹 B 원본을 찾을 수 없습니다: {RAW_PATH}. "
            "공식 따릉이_B.csv를 raw/에 넣고 다시 실행하세요."
        )

    source = pd.read_csv(RAW_PATH, encoding="utf-8-sig")
    cleaned, audit = clean_data(source)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print("=== 그룹 B 데이터 정제 ===")
    for line in audit:
        print(line)
    print(f"저장: {OUTPUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
