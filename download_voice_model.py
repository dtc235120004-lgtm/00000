"""Download and safely install the official small Vietnamese Vosk model."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import Request, urlopen
import zipfile


MODEL_NAME = "vosk-model-small-vn-0.4"
MODEL_URL = f"https://alphacephei.com/vosk/models/{MODEL_NAME}.zip"
MODELS_DIR = Path(__file__).resolve().parent / "models"
MODEL_DIR = MODELS_DIR / MODEL_NAME


def download_model() -> Path:
    if (MODEL_DIR / "am" / "final.mdl").is_file():
        return MODEL_DIR
    if MODEL_DIR.exists():
        raise RuntimeError(
            f"Thư mục mô hình đã tồn tại nhưng không đầy đủ: {MODEL_DIR}. "
            "Hãy kiểm tra hoặc đổi tên thư mục đó rồi chạy lại."
        )

    MODELS_DIR.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vosk-vn-", dir=MODELS_DIR) as temporary:
        temporary_path = Path(temporary)
        archive_path = temporary_path / "model.zip"
        request = Request(MODEL_URL, headers={"User-Agent": "SmartLight-ICTU/1.0"})
        with urlopen(request, timeout=30) as response, archive_path.open("wb") as archive:
            shutil.copyfileobj(response, archive)

        extract_path = temporary_path / "extracted"
        extract_path.mkdir()
        with zipfile.ZipFile(archive_path) as archive:
            for entry in archive.infolist():
                entry_path = Path(entry.filename)
                if entry_path.is_absolute() or ".." in entry_path.parts:
                    raise RuntimeError("Tệp mô hình tải về chứa đường dẫn không an toàn.")
            archive.extractall(extract_path)

        model_root = next(
            (
                path for path in extract_path.rglob("final.mdl")
                if path.parent.name == "am" and path.is_file()
            ),
            None,
        )
        if model_root is None:
            raise RuntimeError("Gói tải về không chứa mô hình Vosk hợp lệ.")

        model_dir = model_root.parent.parent
        if model_dir.name != MODEL_NAME:
            raise RuntimeError(f"Tên thư mục mô hình không đúng: {model_dir.name}")
        os.replace(str(model_dir), str(MODEL_DIR))

    return MODEL_DIR


if __name__ == "__main__":
    print("Downloading the offline Vietnamese speech model (~32 MB):")
    print(MODEL_URL)
    try:
        print("Model installed at:", download_model())
    except Exception as exc:
        print("Model download failed:", exc)
        raise SystemExit(1) from exc
