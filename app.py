"""Streamlit UI for the saved group B bike rental classifier."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "results" / "model.joblib"
WEEKDAYS = ["월", "화", "수", "목", "금", "토", "일"]
LIMITATIONS = [
    "이 자료는 규칙을 정해 만든 가상 데이터이며 실제 서울시 따릉이 기록이 아닙니다.",
    "공휴일·행사·미세먼지·실시간 자전거 재고는 입력에 포함되지 않아 실제 대여량과 다를 수 있습니다.",
    "훈련 데이터에서 관찰하지 못한 범위의 입력은 예측 신뢰도가 낮을 수 있습니다.",
]


def validate_values(values: dict[str, Any], bundle: dict[str, Any]) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    for column in bundle["categorical_columns"]:
        value = str(values.get(column, ""))
        if value not in bundle["learned_categories"].get(column, []):
            errors.append(f"{column} 값 {value!r}은(는) 학습 데이터에 없습니다.")

    for column in bundle["numeric_columns"]:
        try:
            value = float(values[column])
        except (KeyError, TypeError, ValueError):
            errors.append(f"{column}은(는) 숫자로 입력해야 합니다.")
            continue
        if not math.isfinite(value):
            errors.append(f"{column}은(는) 유한한 숫자여야 합니다.")
            continue
        lower, upper = bundle["physical_limits"][column]
        if not lower <= value <= upper:
            errors.append(f"{column}은(는) {lower:g}~{upper:g} 범위여야 합니다.")
            continue
        learned = bundle["learned_ranges"].get(column)
        if learned and not learned[0] <= value <= learned[1]:
            warnings.append(
                f"{column} {value:g}은(는) 학습 범위 "
                f"{learned[0]:g}~{learned[1]:g} 밖입니다."
            )
    return errors, warnings


def main() -> None:
    st.set_page_config(page_title="따릉이 대여 수준 예측", page_icon="🚲")
    st.title("따릉이 대여 수준 예측")
    st.caption("대여소의 하루 조건으로 대여가 많음/적음 중 하나를 예측합니다.")

    if not MODEL_PATH.is_file():
        st.error("모델 파일이 없습니다. 먼저 `python train.py`를 실행해 주세요.")
        st.stop()
    bundle = joblib.load(MODEL_PATH)

    st.subheader("하루 조건 입력")
    st.caption("입력 조건을 바꾸면 예측 결과가 자동으로 갱신됩니다.")
    weekday = st.selectbox("요일", WEEKDAYS)
    station_type = st.selectbox(
        "대여소 유형",
        bundle["learned_categories"]["대여소유형"],
    )
    racks = st.number_input(
        "거치대 수",
        min_value=1,
        max_value=500,
        value=20,
        step=1,
    )
    temperature = st.number_input(
        "기온 (°C)",
        min_value=-20.0,
        max_value=45.0,
        value=20.0,
        step=0.5,
    )
    rainfall = st.number_input(
        "강수량 (mm)",
        min_value=0.0,
        max_value=500.0,
        value=0.0,
        step=0.5,
    )
    wind = st.number_input(
        "풍속 (m/s)",
        min_value=0.0,
        max_value=50.0,
        value=2.0,
        step=0.5,
    )

    values = {
        "요일": weekday,
        "대여소유형": station_type,
        "거치대수": racks,
        "기온": temperature,
        "강수량": rainfall,
        "풍속": wind,
    }
    errors, warnings = validate_values(values, bundle)
    for error in errors:
        st.error(error)
    if not errors:
        for warning in warnings:
            st.warning(warning)
        row = pd.DataFrame([values], columns=bundle["feature_columns"])
        prediction = bundle["model"].predict(row)[0]
        probabilities = bundle["model"].predict_proba(row)[0]
        classes = list(bundle["model"].classes_)
        probability = float(probabilities[classes.index(prediction)])
        st.success(f"예측 결과: 대여 {prediction}")
        st.metric("예측 클래스 확률", f"{probability:.1%}")

    st.subheader("모델의 한계")
    for limitation in LIMITATIONS:
        st.markdown(f"- {limitation}")
    st.info("이 결과는 참고용 분류이며 실제 대여 수요나 자전거 재고를 보장하지 않습니다.")


if __name__ == "__main__":
    main()
