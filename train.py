"""Train, compare, and save leakage-safe bike rental classifiers."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "clean.csv"
RESULTS_DIR = ROOT / "results"
MODEL_PATH = RESULTS_DIR / "model.joblib"
WRONG_PATH = RESULTS_DIR / "wrong_examples.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.25
FEATURE_COLUMNS = [
    "요일",
    "대여소유형",
    "거치대수",
    "기온",
    "강수량",
    "풍속",
]
CATEGORICAL_COLUMNS = ["요일", "대여소유형"]
NUMERIC_COLUMNS = ["거치대수", "기온", "강수량", "풍속"]
TARGET_COLUMN = "대여수준"
LABEL_ORDER = ["적음", "많음"]
PHYSICAL_LIMITS = {
    "거치대수": (1.0, 500.0),
    "기온": (-20.0, 45.0),
    "강수량": (0.0, 500.0),
    "풍속": (0.0, 50.0),
}


def make_preprocessor() -> ColumnTransformer:
    numeric = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
    )
    categorical = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore"),
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_COLUMNS),
            ("categorical", categorical, CATEGORICAL_COLUMNS),
        ],
        remainder="drop",
    )


def main() -> None:
    if not DATA_PATH.is_file():
        raise FileNotFoundError("data/clean.csv가 없습니다. 먼저 python clean.py를 실행하세요.")

    data = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    expected = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    if set(data.columns) != expected:
        raise ValueError(f"clean.csv 열 구성이 올바르지 않습니다: {data.columns.tolist()}")
    if data[TARGET_COLUMN].nunique() != 2:
        raise ValueError("대여수준은 '적음'과 '많음' 두 종류여야 합니다.")

    x = data[FEATURE_COLUMNS]
    y = data[TARGET_COLUMN]
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    x_fit, x_validation, y_fit, y_validation = train_test_split(
        x_train,
        y_train,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )
    print("=== 데이터 분할 ===")
    print(f"정제 데이터: {len(data)}행")
    print(f"훈련: {len(x_train)}행, 테스트: {len(x_test)}행")
    print(f"훈련 라벨 분포: {y_train.value_counts().to_dict()}")
    print(f"테스트 라벨 분포: {y_test.value_counts().to_dict()}")
    print(f"난수 시드: {RANDOM_STATE}")
    print("결측값 대체와 범주 인코딩은 분할 뒤 pipeline에서 훈련 데이터만으로 학습합니다.")

    models = {
        "기준선(최빈 클래스)": DummyClassifier(strategy="most_frequent"),
        "로지스틱 회귀": make_pipeline(
            make_preprocessor(),
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        ),
        "신경망(32, 16)": make_pipeline(
            make_preprocessor(),
            MLPClassifier(
                hidden_layer_sizes=(32, 16),
                alpha=0.01,
                max_iter=1500,
                early_stopping=True,
                n_iter_no_change=30,
                random_state=RANDOM_STATE,
            ),
        ),
    }

    validation_scores: dict[str, float] = {}
    for name, model in models.items():
        validation_model = clone(model)
        validation_model.fit(x_fit, y_fit)
        validation_scores[name] = accuracy_score(
            y_validation,
            validation_model.predict(x_validation),
        )

    fitted: dict[str, object] = {}
    scores: dict[str, tuple[float, float]] = {}
    predictions: dict[str, np.ndarray] = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        train_accuracy = accuracy_score(y_train, model.predict(x_train))
        predicted = model.predict(x_test)
        test_accuracy = accuracy_score(y_test, predicted)
        fitted[name] = model
        scores[name] = (train_accuracy, test_accuracy)
        predictions[name] = predicted

    print("\n=== 훈련·테스트 정확도 ===")
    print(f"{'모델':<24} {'선택 검증':>10} {'훈련 정확도':>12} {'테스트 정확도':>14}")
    print("-" * 66)
    for name, (train_accuracy, test_accuracy) in scores.items():
        print(
            f"{name:<24} {validation_scores[name]:>10.3f} "
            f"{train_accuracy:>12.3f} {test_accuracy:>14.3f}"
        )

    candidate_names = ["로지스틱 회귀", "신경망(32, 16)"]
    selected_name = max(candidate_names, key=lambda name: validation_scores[name])
    selected_model = fitted[selected_name]
    selected_predictions = predictions[selected_name]
    print(f"\n앱에 사용할 모델: {selected_name}")
    print("선택 기준: 훈련 데이터 안에서 분리한 검증 정확도가 높은 모델")
    selected_train_accuracy, selected_test_accuracy = scores[selected_name]
    print(
        f"선택 모델 정확도: 훈련 {selected_train_accuracy:.3f}, "
        f"테스트 {selected_test_accuracy:.3f}"
    )
    print(
        "과적합 확인: 훈련 정확도와 테스트 정확도 차이가 클수록 "
        "훈련 데이터에 치우쳤을 가능성이 있습니다."
    )

    matrix = confusion_matrix(y_test, selected_predictions, labels=LABEL_ORDER)
    print("\n=== 앱 모델 혼동행렬 (행=실제, 열=예측; 순서=적음, 많음) ===")
    print(pd.DataFrame(matrix, index=LABEL_ORDER, columns=LABEL_ORDER).to_string())
    print("실제 '적음'을 '많음'으로 예측한 수:", int(matrix[0, 1]))
    print("실제 '많음'을 '적음'으로 예측한 수:", int(matrix[1, 0]))

    print("\n=== 대여소 유형별 테스트 결과 (편향 위험 점검) ===")
    for station_type in sorted(x_test["대여소유형"].unique()):
        group_mask = x_test["대여소유형"] == station_type
        group_actual = y_test.loc[group_mask]
        group_predicted = pd.Series(
            selected_predictions,
            index=y_test.index,
        ).loc[group_mask]
        group_accuracy = accuracy_score(group_actual, group_predicted)
        print(
            f"{station_type}: {int(group_mask.sum())}행, "
            f"정확도 {group_accuracy:.3f}, 실제 라벨 "
            f"{group_actual.value_counts().to_dict()}"
        )

    wrong = x_test.copy()
    wrong["실제 대여수준"] = y_test
    wrong["예측 대여수준"] = selected_predictions
    wrong = wrong.loc[wrong["실제 대여수준"] != wrong["예측 대여수준"]]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    wrong.to_csv(WRONG_PATH, index=False, encoding="utf-8-sig")
    print(f"\n틀린 사례: {len(wrong)}행 저장 ({WRONG_PATH.relative_to(ROOT)})")

    learned_ranges: dict[str, list[float]] = {}
    for column in NUMERIC_COLUMNS:
        observed = x_train[column].dropna()
        if not observed.empty:
            learned_ranges[column] = [
                float(observed.min()),
                float(observed.max()),
            ]
    bundle = {
        "model": selected_model,
        "feature_columns": FEATURE_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "numeric_columns": NUMERIC_COLUMNS,
        "label_order": LABEL_ORDER,
        "learned_ranges": learned_ranges,
        "learned_categories": {
            column: sorted(x_train[column].dropna().astype(str).unique().tolist())
            for column in CATEGORICAL_COLUMNS
        },
        "physical_limits": PHYSICAL_LIMITS,
        "selected_model": selected_name,
        "random_state": RANDOM_STATE,
    }
    joblib.dump(bundle, MODEL_PATH)
    print(f"앱 모델 저장: {MODEL_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    captured_output = StringIO()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with redirect_stdout(captured_output), redirect_stderr(captured_output):
            main()
    finally:
        output = captured_output.getvalue()
        (RESULTS_DIR / "train_log.txt").write_text(output, encoding="utf-8")
        print(output, end="")
