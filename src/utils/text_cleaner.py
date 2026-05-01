import re
from typing import Dict


def to_lower(text: str) -> str:
    """Chuyển text thành chữ thường."""
    return text.lower()


def remove_extra_spaces(text: str) -> str:
    """Xóa khoảng trắng thừa."""
    return re.sub(r"\s+", " ", text).strip()


def replace_url(text: str) -> str:
    """Thay link thành token <URL>."""
    return re.sub(r"http\S+|www\S+", " <URL> ", text)


def replace_email(text: str) -> str:
    """Thay email thành token <EMAIL>."""
    return re.sub(r"\S+@\S+", " <EMAIL> ", text)


def replace_phone(text: str) -> str:
    """Thay số điện thoại thành token <PHONE>."""
    return re.sub(r"\b\d{9,12}\b", " <PHONE> ", text)


def replace_money(text: str) -> str:
    """Thay tiền tệ thành token <MONEY>."""
    return re.sub(r"[$€£]\s?\d+", " <MONEY> ", text)


def replace_numbers(text: str) -> str:
    """Thay số thành token <NUM>."""
    return re.sub(r"\d+", " <NUM> ", text)


def remove_special_chars(text: str) -> str:
    """
    Xóa ký tự đặc biệt nhưng giữ:
    ! ? < >
    """
    return re.sub(r"[^a-zA-Z0-9!?<>\s]", " ", text)


def normalize_text(text: str) -> str:
    """
    Pipeline clean text đầy đủ.
    """
    text = to_lower(text)
    text = replace_url(text)
    text = replace_email(text)
    text = replace_phone(text)
    text = replace_money(text)
    text = replace_numbers(text)
    text = remove_special_chars(text)
    text = remove_extra_spaces(text)

    return text


def extract_features(text: str) -> Dict[str, int]:
    """
    Trích xuất feature thủ công cho spam classifier.
    """
    return {
        "text_length": len(text),
        "num_digits": sum(c.isdigit() for c in text),
        "num_uppercase": sum(c.isupper() for c in text),
        "num_exclamation": text.count("!"),
        "num_question": text.count("?"),
        "contains_url": int("http" in text or "www" in text),
        "contains_money": int("$" in text or "prize" in text.lower()),
    }
