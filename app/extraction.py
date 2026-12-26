import re
from typing import Any, Dict, Iterable, List, Mapping, Tuple


FIELD_KEYS = ("manufacturer", "steel_grade", "heat_number", "sheet_number")
_DIGIT_TRANSLATION = str.maketrans({
    "O": "0", "Q": "0", "D": "0",
    "I": "1", "L": "1", "|": "1",
    "Z": "2", "S": "5", "G": "6",
})
_MANUFACTURERS = (
    (re.compile(r"(?<![A-ZА-Я])[МM][МM][КK](?![A-ZА-Я])", re.I), "ММК"),
    (re.compile(r"(?<![A-ZА-Я])[ТT][МM][КK](?![A-ZА-Я])", re.I), "ТМК"),
    (re.compile(r"СЕВЕРСТАЛЬ|SEVERSTAL", re.I), "Северсталь"),
)
_STEEL_GRADE = re.compile(
    r"([0-9OQDZISL|]{2}[ГFG/][0-9OQDZISL|]{1,2}"
    r"[A-ZА-ЯЁ]{1,4}(?:[-–—~][A-ZА-ЯЁ]{1,2})?)",
    re.I,
)
_HEAT_NUMBER = re.compile(
    r"(?<![A-ZА-Я0-9])"
    r"([2Z][0OQD][0-9OQD]{2})[\s\-–—]*"
    r"([ВB8])([0-9OQDZISL|N]{6})(?![0-9])",
    re.I,
)
_SHEET_NUMBER = re.compile(
    r"(?<!\d)([0-9OQDZISL|]{5})[\s]*[-–—/][\s]*"
    r"([0-9OQDZISL|]{4})(?!\d)",
    re.I,
)
_SHEET_COMPACT = re.compile(r"(?<!\d)([0-9OQDZISL|]{9})(?!\d)", re.I)


def _as_candidates(ocr_lines: Any) -> List[Dict[str, Any]]:
    if isinstance(ocr_lines, str):
        return [
            {"number": index, "text": text, "confidence": 1.0}
            for index, text in enumerate(ocr_lines.splitlines(), start=1)
            if text.strip()
        ]

    candidates = []
    for index, line in enumerate(ocr_lines, start=1):
        if isinstance(line, Mapping):
            text = str(line.get("text", line.get("raw_text", ""))).strip()
            if text:
                candidates.append({
                    "number": line.get("number", index),
                    "text": text,
                    "confidence": float(line.get("confidence", 0.0)),
                })
        elif str(line).strip():
            candidates.append({
                "number": index,
                "text": str(line).strip(),
                "confidence": 0.0,
            })
    return candidates


def _field(
    value: str,
    source: Mapping[str, Any] = None,
    corrected: bool = False,
    threshold: float = 0.60,
) -> Dict[str, Any]:
    if not value:
        return {
            "value": "",
            "status": "not_found",
            "confidence": 0.0,
            "source_line": None,
            "source_text": "",
        }
    confidence = float(source["confidence"]) if source else 0.0
    return {
        "value": value,
        "status": "needs_review" if corrected or confidence < threshold else "found",
        "confidence": confidence,
        "source_line": source["number"] if source else None,
        "source_text": str(source["text"]) if source else "",
    }


def _best(candidates: Iterable[Tuple[str, Mapping[str, Any], bool]]) -> Tuple[str, Any, bool]:
    choices = list(candidates)
    if not choices:
        return "", None, False
    return max(
        choices,
        key=lambda item: (not item[2], float(item[1]["confidence"])),
    )


def _manufacturer(lines: Iterable[Mapping[str, Any]]) -> Tuple[str, Any, bool]:
    matches = []
    for line in lines:
        text = str(line["text"])
        for pattern, canonical in _MANUFACTURERS:
            if pattern.search(text):
                matches.append((canonical, line, False))
    return _best(matches)


def _steel_grade(lines: Iterable[Mapping[str, Any]]) -> Tuple[str, Any, bool]:
    matches = []
    for line in lines:
        text = str(line["text"]).upper()
        for match in _STEEL_GRADE.finditer(text):
            raw = match.group(1)
            grade = raw.translate(str.maketrans({
                "F": "Г", "G": "Г", "/": "Г",
                "C": "С", "Y": "У", "~": "-",
                "–": "-", "—": "-",
            }))
            grade = re.sub(r"(\d{2}Г\d{1,2}С)У$", r"\1-У", grade)
            matches.append((grade, line, grade != raw))
    return _best(matches)


def _heat_number(lines: Iterable[Mapping[str, Any]]) -> Tuple[str, Any, bool]:
    matches = []
    for line in lines:
        text = str(line["text"]).upper()
        for match in _HEAT_NUMBER.finditer(text):
            raw_year, raw_prefix, raw_digits = match.groups()
            year = raw_year.translate(_DIGIT_TRANSLATION)
            digits = raw_digits.translate(_DIGIT_TRANSLATION).replace("N", "0")
            if len(year) != 4 or not year.startswith("20") or len(digits) != 6 or not digits.isdigit():
                continue
            value = f"{year}-В{digits}"
            normalized_raw = f"{raw_year}-{raw_prefix}{raw_digits}"
            matches.append((value, line, value != normalized_raw))
    return _best(matches)


def _sheet_number(lines: Iterable[Mapping[str, Any]]) -> Tuple[str, Any, bool]:
    matches = []
    for line in lines:
        text = str(line["text"]).upper()
        match = _SHEET_NUMBER.search(text)
        if match:
            first, second = match.groups()
            digits = first.translate(_DIGIT_TRANSLATION) + second.translate(_DIGIT_TRANSLATION)
            if digits.isdigit():
                value = f"{digits[:5]}-{digits[5:]}"
                raw = f"{first}-{second}"
                matches.append((value, line, value != raw))
            continue

        match = _SHEET_COMPACT.search(text)
        if match:
            raw = match.group(1)
            digits = raw.translate(_DIGIT_TRANSLATION)
            if digits.isdigit():
                matches.append((f"{digits[:5]}-{digits[5:]}", line, True))
    return _best(matches)


def extract_fields(
    ocr_lines: Any,
    confidence_threshold: float = 0.60,
) -> Dict[str, Dict[str, Any]]:
    lines = _as_candidates(ocr_lines)
    values = {
        "manufacturer": _manufacturer(lines),
        "steel_grade": _steel_grade(lines),
        "heat_number": _heat_number(lines),
        "sheet_number": _sheet_number(lines),
    }
    return {
        key: _field(*values[key], threshold=confidence_threshold)
        for key in FIELD_KEYS
    }
