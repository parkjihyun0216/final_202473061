"""Run the eight non-destructive submission checks from chapter 14."""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules"}
PLACEHOLDER_PATTERN = re.compile(
    r"\b(?:TODO|TBD|FIXME|PLACEHOLDER)\b|"
    r"미작성|작성\s*필요|\[(?:입력|출력|학번|계정)\]",
    re.IGNORECASE,
)
INCOMPLETE_REFLECTION_PATTERN = re.compile(
    r"(?im)^\s*#{1,6}\s*성찰\s*초안\b|"
    r"성찰\s*초안은\s*본인이\s*직접|"
    r"제출\s*전에\s*본인\s*경험에\s*맞게\s*확인",
    re.IGNORECASE,
)
SECRET_PATTERN = re.compile(
    r"""(?im)^\s*api_key\s*=\s*["'][^"']+["']"""
)
PHONE_PATTERN = re.compile(r"(?<!\d)01[016789][-\s]?\d{3,4}[-\s]?\d{4}(?!\d)")
EMAIL_PATTERN = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
README_SECTION_HEADINGS = [
    "## 1. 문제",
    "## 2. 데이터 정제",
    "## 3. 실행 방법",
    "## 4. 결과",
    "## 5. 실패 사례",
    "## 6. 한계",
    "## 7. 연결한 개념",
    "## 8. 위험 점검",
]


def project_files(suffixes: set[str]) -> list[Path]:
    files: list[Path] = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in suffixes:
            continue
        relative_parts = path.relative_to(ROOT).parts
        if any(part in SKIP_DIRS for part in relative_parts):
            continue
        if "raw" in relative_parts:
            continue
        files.append(path)
    return files


def run_checks() -> list[str]:
    results: list[str] = []

    readme = ROOT / "README.md"
    readme_text = readme.read_text(encoding="utf-8") if readme.is_file() else ""
    readme_sections = re.findall(r"(?m)^## \d+\. .+$", readme_text)
    readme_ok = (
        "넣으면" in readme_text
        and readme_sections == README_SECTION_HEADINGS
        and not PLACEHOLDER_PATTERN.search(readme_text)
    )
    results.append(
        f"{'PASS' if readme_ok else 'FAIL'} 1 - README 목차·문제 문장·빈칸 표시"
    )

    clean_path = ROOT / "data" / "clean.csv"
    try:
        clean_data = pd.read_csv(clean_path, encoding="utf-8-sig") if clean_path.is_file() else None
        data_ok = clean_data is not None and len(clean_data) >= 100
    except (OSError, pd.errors.ParserError, UnicodeError):
        clean_data = None
        data_ok = False
    results.append(f"{'PASS' if data_ok else 'FAIL'} 2 - 정제 데이터 100행 이상")

    python_files = project_files({".py"})
    syntax_errors: list[str] = []
    for path in python_files:
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (OSError, SyntaxError, UnicodeError) as error:
            syntax_errors.append(f"{path.relative_to(ROOT)}: {error}")
    results.append(
        f"{'PASS' if not syntax_errors else 'FAIL'} 3 - Python 문법 "
        f"({len(python_files)}개 파일)"
    )

    evidence_path = ROOT / "results" / "train_log.txt"
    evidence_sources = [
        ROOT / "train.py",
        ROOT / "clean.py",
        clean_path,
    ]
    evidence_ok = (
        evidence_path.is_file()
        and all(path.is_file() for path in evidence_sources)
        and all(
            evidence_path.stat().st_mtime_ns > path.stat().st_mtime_ns
            for path in evidence_sources
        )
    )
    results.append(f"{'PASS' if evidence_ok else 'FAIL'} 4 - 실행 로그가 코드·데이터보다 최신")

    wrong_path = ROOT / "results" / "wrong_examples.csv"
    results.append(f"{'PASS' if wrong_path.is_file() else 'FAIL'} 5 - 틀린 사례 CSV")

    scan_suffixes = {".py", ".md", ".txt", ".toml", ".yaml", ".yml"}
    secret_hits: list[str] = []
    for path in project_files(scan_suffixes):
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            continue
        if SECRET_PATTERN.search(text):
            secret_hits.append(str(path.relative_to(ROOT)))
    results.append(f"{'PASS' if not secret_hits else 'FAIL'} 6 - 코드·문서에 하드코딩 API 키 없음")

    privacy_ok = clean_data is not None
    if clean_data is not None:
        private_name = re.compile(r"이름|학번|연락처|주소")
        privacy_ok = not any(private_name.search(str(column)) for column in clean_data.columns)
        for column in clean_data.columns:
            values = clean_data[column].dropna().astype(str)
            if values.str.contains(PHONE_PATTERN).any() or values.str.contains(EMAIL_PATTERN).any():
                privacy_ok = False
                break
    results.append(f"{'PASS' if privacy_ok else 'FAIL'} 7 - 정제 데이터 개인정보 패턴 없음")

    ai_log = ROOT / "AI_LOG.md"
    ai_text = ai_log.read_text(encoding="utf-8") if ai_log.is_file() else ""
    ai_ok = (
        bool(ai_text.strip())
        and not PLACEHOLDER_PATTERN.search(ai_text)
        and not INCOMPLETE_REFLECTION_PATTERN.search(ai_text)
    )
    results.append(
        f"{'PASS' if ai_ok else 'FAIL'} 8 - AI 기록에 빈칸·성찰 초안 표시 없음"
    )

    failures = sum(line.startswith("FAIL") for line in results)
    results.append(f"FAIL {failures}개")
    if syntax_errors:
        results.extend(f"  문법 오류: {error}" for error in syntax_errors)
    if secret_hits:
        results.extend(f"  API 키 패턴: {path}" for path in secret_hits)
    return results


def main() -> int:
    report = "\n".join(run_checks()) + "\n"
    print(report, end="")
    if len(sys.argv) > 2:
        print("사용법: python check.py [결과 파일 경로]", file=sys.stderr)
        return 2
    if len(sys.argv) == 2:
        output_path = Path(sys.argv[1])
        if not output_path.is_absolute():
            output_path = ROOT / output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report, encoding="utf-8")
    return 0 if "FAIL 0개" in report else 1


if __name__ == "__main__":
    raise SystemExit(main())
