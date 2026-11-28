"""The final answer of a response: what it writes between <answer> and </answer>."""
import re

LETTERS = "ABCDEFGHIJKLMNOP"
_LETTER = re.compile(r"<answer>\s*\(?((?-i:[A-P]))\)?(?:[.:)\s]|</answer>)", re.I)
_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.S | re.I)
_NUMBER = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?")


def numbers(text):
    """The numbers in text, in order ("1,000" -> 1000.0, "3/4" -> 0.75)."""
    out = []
    for m in _NUMBER.findall(text or ""):
        s = m.replace(",", "").replace(" ", "")
        try:
            if "/" in s:
                a, b = s.split("/")
                v = float(a) / float(b) if float(b) else None
            else:
                v = float(s)
        except ValueError:
            continue
        if v is not None:
            out.append(v)
    return out


def extract_answer(kind, text, n_choices):
    """The last valid option letter in <answer> tags (multiple choice), or the last number of the last <answer> tag
    (numeric); None if there is none."""
    if kind == "mcq":
        found = [m for m in _LETTER.findall(text + " ") if m in LETTERS[:n_choices]]
        return found[-1] if found else None
    tags = _ANSWER.findall(text)
    nums = numbers(tags[-1]) if tags else []
    return nums[-1] if nums else None
