"""Tự nhận diện ảnh do người dùng thả vào từng thư mục custom.

Không dùng tên file cố định, chỉ yêu cầu 01 ảnh PNG/JPG/JPEG trong mỗi slot.
Độc lập với Flask/ESP32 để có thể kiểm tra mà không cần thiết bị.
"""
from pathlib import Path

CUSTOM_ASSETS_ROOT = Path(__file__).resolve().parent / "static" / "custom"
SLOTS = frozenset({"logo", "anh_sinh_vien", "id_sinh_vien"})
SUPPORTED_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg"})


def find_custom_image(slot: str, root: Path | None = None) -> Path | None:
    """Tìm một ảnh trong thư mục slot, không cho đọc tùy ý ngoài custom.

    Nếu có nhiều ảnh thì lấy ảnh đầu tiên theo tên (không phân biệt hoa/thường).
    Không chấp nhận symlink trỏ ra ngoài (bảo vệ đường dẫn tệp).
    """
    if slot not in SLOTS:
        return None
    base = Path(root) if root is not None else CUSTOM_ASSETS_ROOT
    folder = base / slot
    if not folder.is_dir() or folder.is_symlink():
        return None
    candidates = []
    for file in folder.iterdir():
        if (file.is_file() and not file.is_symlink()
                and file.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES):
            candidates.append(file)
    if not candidates:
        return None
    candidates.sort(key=lambda path: (path.name.casefold(), path.name))
    return candidates[0]
