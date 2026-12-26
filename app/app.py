from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import streamlit as st
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from extraction import FIELD_KEYS, extract_fields
from ocr_pipeline import OCRPipeline

MAX_FILE_MB = 20
SUPPORTED = ("jpg", "jpeg", "png")
LOGS = PROJECT_ROOT / "data"
LOGS.mkdir(parents=True, exist_ok=True)
FIELD_LABELS = {
    "manufacturer": "Изготовитель",
    "steel_grade": "Марка стали",
    "heat_number": "Номер плавки",
    "sheet_number": "Номер листа",
}
STATUS_LABELS = {
    "found": "Распознано",
    "needs_review": "Требует проверки",
    "not_found": "Не найдено",
}

st.set_page_config(page_title="OCR маркировки металлопродукции", layout="wide")
st.title("Распознавание маркировки металлопродукции")
st.caption("Результат содержит только четыре целевых поля.")


@st.cache_resource
def get_pipeline() -> OCRPipeline:
    return OCRPipeline(gpu=False)


def pil_to_bytes(image: Image.Image, fmt: str = "PNG") -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


def write_log(entry: dict) -> None:
    log_file = LOGS / "analysis_log.jsonl"
    with log_file.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


uploaded = st.file_uploader(
    "Выберите одно изображение JPG, JPEG или PNG (до 20 МБ)",
    type=list(SUPPORTED),
)
upload_id = hashlib.sha256(uploaded.getvalue()).hexdigest() if uploaded is not None else None
if st.session_state.get("analysis_upload_id") != upload_id:
    for key in ("analysis_fields", "analysis_lines", "analysis_preview"):
        st.session_state.pop(key, None)
    for key in list(st.session_state):
        if key.startswith("corrected_"):
            del st.session_state[key]
    st.session_state.analysis_upload_id = upload_id

confidence_threshold = st.slider("Порог уверенности для проверки", 0.20, 0.95, 0.60, 0.05)

if uploaded is not None:
    if uploaded.size > MAX_FILE_MB * 1024 * 1024:
        st.error(f"Файл больше {MAX_FILE_MB} МБ.")
    else:
        try:
            image = Image.open(uploaded)
            image.load()
            if image.width < 32 or image.height < 32:
                st.error("Изображение слишком маленькое: минимум 32 × 32 пикселя.")
            else:
                st.image(image, caption="Выбранное изображение", use_container_width=True)
                if st.button("Анализировать изображение", type="primary", use_container_width=True):
                    try:
                        pipeline = get_pipeline()
                        started = time.perf_counter()
                        with st.spinner("Обнаружение и распознавание маркировки..."):
                            result = pipeline.analyze(image, confidence_threshold)
                        wall_time = time.perf_counter() - started
                        fields = extract_fields(
                            result["field_candidates"],
                            confidence_threshold=confidence_threshold,
                        )
                        source_line_numbers = {
                            field["source_line"]
                            for field in fields.values()
                            if field["source_line"] is not None
                        }
                        target_lines = [
                            line for line in result["lines"]
                            if line["number"] in source_line_numbers
                        ]
                        preview = Image.fromarray(
                            cv2.cvtColor(result["oriented_image"], cv2.COLOR_BGR2RGB)
                        )
                        draw = ImageDraw.Draw(preview)
                        for line in target_lines:
                            draw.polygon(
                                [tuple(point) for point in line["box"]],
                                outline=(0, 255, 0),
                                width=4,
                            )

                        st.session_state.analysis_fields = fields
                        st.session_state.analysis_lines = target_lines
                        st.session_state.analysis_preview = preview
                        write_log({
                            "timestamp": datetime.now().isoformat(timespec="seconds"),
                            "filename": uploaded.name,
                            "model_version": result["model_version"],
                            "duration_seconds": round(wall_time, 4),
                            "status": result["status"],
                            "skew_correction_degrees": round(
                                result["skew_correction_degrees"],
                                2,
                            ),
                            "field_statuses": {
                                key: fields[key]["status"] for key in FIELD_KEYS
                            },
                        })
                    except Exception as exc:
                        st.error(f"Не удалось выполнить анализ: {exc}")
                        write_log({
                            "timestamp": datetime.now().isoformat(timespec="seconds"),
                            "filename": uploaded.name,
                            "status": "error",
                            "error": str(exc),
                        })
        except Exception as exc:
            st.error(f"Поврежденный или нечитаемый файл: {exc}")

if "analysis_fields" in st.session_state:
    fields = st.session_state.analysis_fields
    st.divider()
    st.subheader("Результат распознавания")
    corrected_fields = {}

    for key in FIELD_KEYS:
        field = fields[key]
        columns = st.columns([2, 4, 2])
        with columns[0]:
            st.write(FIELD_LABELS[key])
        with columns[1]:
            corrected_fields[key] = st.text_input(
                f"Значение: {FIELD_LABELS[key]}",
                value=field["value"],
                label_visibility="collapsed",
                key=f"corrected_{key}_{st.session_state.analysis_upload_id}",
            )
        with columns[2]:
            st.write(STATUS_LABELS[field["status"]])
            if field["confidence"]:
                st.caption(f"OCR confidence: {field['confidence']:.3f}")

    source_fields = {}
    for key in FIELD_KEYS:
        source_line = fields[key]["source_line"]
        if source_line is not None:
            source_fields.setdefault(source_line, []).append(key)

    if source_fields:
        st.subheader("Распознанные строки")
        preview = st.session_state.analysis_preview
        st.image(
            preview,
            caption="Найденные строки, связанные с четырьмя целевыми полями",
            use_container_width=True,
        )
        lines_by_number = {
            line["number"]: line
            for line in st.session_state.analysis_lines
        }
        crop_columns = st.columns(2)
        for index, (source_line, keys) in enumerate(source_fields.items()):
            line = lines_by_number.get(source_line)
            if line is None or line["crop"].size == 0:
                continue
            with crop_columns[index % len(crop_columns)]:
                st.caption(" / ".join(FIELD_LABELS[key] for key in keys))
                crop_rgb = cv2.cvtColor(line["crop"], cv2.COLOR_BGR2RGB)
                st.image(crop_rgb, use_container_width=True)
                for key in keys:
                    field = fields[key]
                    st.caption(f"Текст OCR: {field['source_text']}")
                    st.caption(f"OCR confidence: {field['confidence']:.3f}")
    else:
        st.info("Целевые строки не обнаружены; проверьте качество и положение изображения.")

    csv_buffer = io.StringIO()
    writer = csv.DictWriter(
        csv_buffer,
        fieldnames=[FIELD_LABELS[key] for key in FIELD_KEYS],
    )
    writer.writeheader()
    writer.writerow({
        FIELD_LABELS[key]: corrected_fields[key]
        for key in FIELD_KEYS
    })
    export_columns = st.columns(2)
    with export_columns[0]:
        st.download_button(
            "Скачать CSV",
            data=csv_buffer.getvalue().encode("utf-8-sig"),
            file_name="marking_fields.csv",
            mime="text/csv",
        )
    with export_columns[1]:
        json_data = {
            FIELD_LABELS[key]: corrected_fields[key]
            for key in FIELD_KEYS
        }
        st.download_button(
            "Скачать JSON",
            data=json.dumps(json_data, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name="marking_fields.json",
            mime="application/json",
        )
