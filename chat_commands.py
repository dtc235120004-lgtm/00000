"""Vietnamese offline command interpreter for six classroom light zones.

This module has no AI/network dependencies; it only accepts explicit, auditable
light commands. Invalid or ambiguous requests never change the light outputs.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata


ZONE_NAMES = (
    "Cuối lớp",
    "Dãy bàn trái",
    "Dãy bàn giữa",
    "Dãy bàn phải",
    "Máy chiếu",
    "Bục giảng",
)

ZONE_DISPLAY_NAMES = (
    "V1 · Cuối lớp",
    "V2 · Dãy bàn trái",
    "V3 · Dãy bàn giữa",
    "V4 · Dãy bàn phải",
    "V5 · Máy chiếu",
    "V6 · Bục giảng",
)

ZONE_ALIASES = {
    0: ("cuoi lop", "cuoi phong", "phia cuoi", "vung cuoi", "vung sau", "sau lop", "sau phong", "cuoi"),
    1: ("day ban trai", "ban hoc so 1", "ban hoc 1", "ban hoc mot", "ben trai", "phia trai", "vung trai", "goc trai", "trai 42", "trai"),
    2: ("day ban giua", "ban hoc so 2", "ban hoc 2", "ban hoc hai", "giua lop", "giua phong", "vung giua", "o giua", "giua 41", "giua"),
    3: ("day ban phai", "ban hoc so 3", "ban hoc 3", "ban hoc ba", "ben phai", "phia phai", "vung phai", "goc phai", "phai 39", "phai"),
    4: ("may chieu", "man chieu", "vung may chieu", "khu may chieu", "den chieu"),
    5: ("buc giang", "ban giao vien", "phia bang", "dau lop", "truoc lop", "vung truoc", "buc"),
}
ALL_ALIASES = ("tat ca", "toan bo", "ca lop", "ca phong", "het den", "tat het", "bat het", "6 den", "moi den")


@dataclass(frozen=True)
class Command:
    kind: str  # help | status | set | relative
    zones: tuple[int, ...] = ()
    percent: int | None = None
    delta: int = 0


class ChatCommandError(ValueError):
    """Display-safe input validation error, no hardware action taken."""


def normalize(message: str) -> str:
    text = str(message).strip().lower().replace("đ", "d")
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    text = re.sub(r"[^a-z0-9%,.\s]", " ", text)
    return " ".join(text.split())


def _has(text: str, phrase: str) -> bool:
    return re.search(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])", text) is not None


def _find_zones(text: str) -> tuple[int, ...]:
    if any(_has(text, item) for item in ALL_ALIASES):
        return tuple(range(6))
    zones = set()
    for zone_id, aliases in ZONE_ALIASES.items():
        if any(_has(text, name) for name in aliases):
            zones.add(zone_id)
    for m in re.finditer(r"\bled\s*([0-5])\b", text):
        zones.add(int(m.group(1)))
    for m in re.finditer(r"\bvung\s*([1-6])\b", text):
        zones.add(int(m.group(1)) - 1)
    for m in re.finditer(r"\bv\s*([1-6])\b", text):
        zones.add(int(m.group(1)) - 1)
    return tuple(sorted(zones))


# Web Speech recognition in vi-VN can return words, not digits:
# "bật đèn cuối lớp năm mươi phần trăm" -> "... 50%".
NUMBER_WORDS = {
    "khong": 0, "mot": 1, "moi": 1, "hai": 2, "ba": 3, "bon": 4,
    "tu": 4, "nam": 5, "lam": 5, "sau": 6, "bay": 7, "tam": 8,
    "chin": 9,
}
_NUMBER_TOKEN = r"(?:khong|mot|moi|hai|ba|bon|tu|nam|lam|sau|bay|tam|chin|muoi|chuc|tram|linh|le)"
_SPOKEN_NUM = rf"{_NUMBER_TOKEN}(?:\s+{_NUMBER_TOKEN}){{0,5}}"


def vietnamese_number(tokens: str) -> int | None:
    """Strictly interpret whole number phrases 0..999. None for incomplete ones."""
    words = tokens.split()
    if not words:
        return None
    total = 0
    if len(words) >= 2 and words[1] == "tram":
        if words[0] not in NUMBER_WORDS or NUMBER_WORDS[words[0]] == 0:
            return None
        total = NUMBER_WORDS[words[0]] * 100
        words = words[2:]
        if words and words[0] in ("linh", "le"):
            words = words[1:]
    if not words:
        return total
    if words[0] in NUMBER_WORDS and len(words) >= 2 and words[1] in ("muoi", "chuc"):
        total += NUMBER_WORDS[words[0]] * 10
        words = words[2:]
    elif words[0] in ("muoi", "chuc"):
        total += 10
        words = words[1:]
    if words:
        if len(words) != 1 or words[0] not in NUMBER_WORDS:
            return None
        total += NUMBER_WORDS[words[0]]
    return total


def normalize_spoken_numbers(text: str) -> str:
    """Convert Vietnamese spoken % to digits; keep all other text unchanged."""
    pattern = rf"(?<![a-z0-9])({_SPOKEN_NUM})\s+phan\s+tram\b"
    def replace_percent(match: re.Match[str]) -> str:
        value = vietnamese_number(match.group(1))
        return f"{value}%" if value is not None else match.group(0)
    text = re.sub(pattern, replace_percent, text)
    pattern_level = rf"\b(muc|do\s+sang|con)\s+({_SPOKEN_NUM})\b"
    def replace_level(match: re.Match[str]) -> str:
        value = vietnamese_number(match.group(2))
        return f"{match.group(1)} {value}%" if value is not None else match.group(0)
    return re.sub(pattern_level, replace_level, text)


def parse_command(message: str) -> Command:
    if not isinstance(message, str) or not message.strip():
        raise ChatCommandError("Hãy nhập lệnh, ví dụ: Bật đèn vùng cuối lớp 50%.")
    if len(message) > 300:
        raise ChatCommandError("Lệnh quá dài (tối đa 300 ký tự).")
    s = normalize_spoken_numbers(normalize(message))
    if any(_has(s, w) for w in ("huong dan", "tro giup", "help", "cac lenh", "xin chao", "chao ban")):
        return Command("help")
    if any(_has(s, w) for w in ("trang thai", "kiem tra", "dang sang bao nhieu", "bao nhieu phan tram")):
        return Command("status")

    zones = _find_zones(s)
    if not zones:
        raise ChatCommandError("Chưa xác định được vùng đèn. Hãy ghi 'cuối lớp', 'trái', 'giữa', 'phải', 'bục giảng', 'máy chiếu' hoặc 'tất cả'.")

    percentages = list(re.finditer(r"(?<!\d)(\d{1,3})(?:[.,]\d+)?\s*(?:%|phan tram)(?![a-z0-9])", s))
    if not percentages:
        # Allow "mức 50", "độ sáng 50" without an explicit percentage symbol.
        percentages = list(re.finditer(r"\b(?:muc|do sang|con)\s*(\d{1,3})\b", s))
    if len(percentages) > 1:
        raise ChatCommandError("Mỗi tin nhắn chỉ được đặt một mức độ sáng chung cho các vùng được chọn.")
    percent = int(percentages[0].group(1)) if percentages else None
    if percent is not None and not (0 <= percent <= 100):
        raise ChatCommandError("Độ sáng hợp lệ từ 0% đến 100%.")

    intent_text = re.sub(r"\btat ca\b", "all", s)
    turn_off = any(_has(intent_text, w) for w in ("tat", "dong"))
    turn_on = any(_has(s, w) for w in ("bat", "mo"))
    increase = _has(s, "tang")
    decrease = _has(s, "giam")
    if (turn_off and turn_on) or (increase and decrease):
        raise ChatCommandError("Lệnh có thao tác mâu thuẫn. Hãy gửi riêng lệnh bật hoặc tắt.")
    if turn_off and percent not in (None, 0):
        raise ChatCommandError("Lệnh 'tắt' chỉ tương ứng 0%. Muốn đặt 50%, hãy dùng 'bật ... 50%'.")
    if (increase or decrease) and (turn_on or turn_off):
        raise ChatCommandError("Hãy chọn một thao tác: bật, tắt, tăng hoặc giảm.")
    if increase or decrease:
        if percent is None:
            raise ChatCommandError("Hãy ghi mức tăng/giảm, ví dụ: 'tăng đèn cuối lớp 10%'.")
        if any(_has(s, w) for w in ("len", "xuong", "thanh")):
            return Command("set", zones, percent=percent)
        return Command("relative", zones, delta=percent if increase else -percent)
    if turn_off:
        return Command("set", zones, percent=0)
    if percent is not None:
        return Command("set", zones, percent=percent)
    if turn_on:
        return Command("set", zones, percent=100)
    raise ChatCommandError("Chưa rõ thao tác. Ví dụ: 'bật đèn vùng cuối lớp 50%' hoặc 'tắt đèn bên trái'.")


def percent_to_pwm(percent: int) -> int:
    return round(int(percent) * 255 / 100)


def pwm_to_percent(pwm: int) -> int:
    return round(int(pwm) * 100 / 255)


def help_text() -> str:
    return ("Bạn có thể điều khiển V1 cuối lớp, V2 dãy bàn trái, V3 dãy bàn giữa, "
            "V4 dãy bàn phải, V5 máy chiếu, V6 bục giảng; ví dụ: 'Bật V2 50%', 'Bật tất cả 100%', "
            "'Giảm V3 10%' hoặc 'Trạng thái đèn'. "
            "Chat dùng lệnh tiếng Việt ngoại tuyến, không cần API AI.")
