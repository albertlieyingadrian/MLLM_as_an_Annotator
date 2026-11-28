"""The prompts (templates in the config): the MLLM annotator's instruction, the question the student answers, and the
self-teacher's prompt, which puts the privileged information before the question."""
from .answers import LETTERS


def video_message(text):
    """One user turn: the video, then the text."""
    return [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": text}]}]


def clock(seconds):
    s = int(round(seconds))
    return f"{s // 60}:{s % 60:02d}"


def annotator_prompt(kind, duration, cfg, source, qtype):
    """The annotator's instruction for one visit. Its guide names the question type the schedule assigned to the visit
    (or, without one, lists the types of the video's source)."""
    tpl, n = cfg["annotator"]["prompt"], cfg["annotator"]["n_choices"]
    types = [qtype] if qtype else tpl["source_types"][source]
    guide = tpl["guide"].format(intro=tpl["intro_assigned"] if qtype else tpl["intro"],
                                types="\n".join(f"- {t}: {tpl['types'][t]}" for t in types))
    if kind == "mcq":
        choices = tpl["choice_sep"].join(tpl["choice"].format(i=i + 1) for i in range(n))
        return tpl["mcq"].format(duration=clock(duration), guide=guide, n=n, choices=choices, p_rule=tpl["p_rule"])
    return tpl["numeric"].format(duration=clock(duration), guide=guide, p_rule=tpl["p_rule"])


def question_prompt(annotation, order, cfg):
    """The question, its options as 'A. ...' lines in the presentation order (multiple choice), the answer format and
    the reasoning instruction. The student reads it; the self-teacher reads it after the privileged information."""
    t = cfg["student"]["prompt"]
    if annotation["kind"] == "mcq":
        options = "\n".join(f"{LETTERS[j]}. {annotation['choices'][i]}" for j, i in enumerate(order))
        return f"{annotation['question']}\nOptions:\n{options}\n{t['mcq']}\n{t['instruction']}"
    return f"{annotation['question']}\n{t['numeric']}\n{t['instruction']}"


def self_teacher_messages(annotation, cfg, gate):
    """The student's clip, then the privileged information (P alone for the Teacher-Answer gate, P + R for the student
    update) and the question prompt."""
    p = annotation["p_desc"] if gate else annotation["privileged"]
    note = cfg["self_teacher"]["note"].format(p=p.rstrip(" .;"))
    return video_message(note + "\n" + annotation["question_prompt"])
