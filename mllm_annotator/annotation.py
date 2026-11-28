"""A candidate annotation, as the MLLM annotator writes it:
  multiple choice: Q: <question> / C: <c1> | <c2> | ... / A: <one choice, copied exactly> / P: <description> /
                   R: <reason>
  numeric:         Q: <question> / A: <number> / P: <description> / R: <reason>
Q is the question and A the pseudo-answer; P (the visual evidence) and R (why it supports A) are the privileged
information. Any deviation from this format makes the annotation invalid.
"""
import re

_LINE = re.compile(r"^\s*([QCAPR])\s*:\s*(.*?)\s*$")          # "<tag>: <text>"
_NUMBER = re.compile(r"^[-+]?(?:\d+(?:\.\d+)?|\.\d+)$")         # a numeric pseudo-answer


def parse_annotation(text, kind, n_choices, min_p_chars=20):
    """-> (annotation, None), or (None, the reason it is invalid). The Teacher-Answer gate gives the self-teacher P
    alone (p_desc); the student update gives it P + R (privileged)."""
    lines = [line for line in text.strip().splitlines() if line.strip()]
    tags = ["Q", "C", "A", "P", "R"] if kind == "mcq" else ["Q", "A", "P", "R"]
    if len(lines) != len(tags):
        return None, f"lines:{len(lines)}"
    fields = {}
    for line, tag in zip(lines, tags):
        m = _LINE.match(line)
        if not m or m.group(1) != tag:
            return None, f"order_or_tag:{tag}"
        fields[tag] = m.group(2)
    question, answer = fields["Q"], fields["A"]
    if len(question) < 8:
        return None, "question_short"
    if "|" in answer or not answer:
        return None, "answer_pipe_or_empty"
    out = {"kind": kind, "question": question, "answer": answer}
    if kind == "mcq":
        choices = [c.strip() for c in fields["C"].split("|")]
        if len(choices) != n_choices or any(not c for c in choices):
            return None, f"choices:{len(choices)}"
        if len({c.lower() for c in choices}) != len(choices):
            return None, "choices_duplicate"
        if choices.count(answer) != 1:
            return None, "answer_not_a_choice"
        out["choices"] = choices
        out["answer_index"] = choices.index(answer)
    else:
        if not _NUMBER.match(answer):
            return None, "answer_not_number"
        out["answer_value"] = float(answer)
    if len(fields["P"]) < min_p_chars:
        return None, "p_short"
    if len(fields["R"]) < 5:
        return None, "r_short"
    out["p_desc"], out["p_reason"] = fields["P"], fields["R"]
    out["privileged"] = f"{fields['P'].rstrip()} {fields['R'].strip()}"
    return out, None
