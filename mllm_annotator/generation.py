"""Model inputs, batched generation and token log-probabilities for the student and the local self-teacher (Qwen3-VL in
Hugging Face, with the vision tower behind a VisualCache)."""
import torch

from .prompts import video_message
from .video import decode


class PromptEncoder:
    """Video frames and prompts to model inputs, with the student's processor."""

    def __init__(self, cfg, processor):
        self.frames_cfg, self.processor = cfg["frames"], processor

    def decode(self, video, indices):
        return decode(video["path"], indices, self.frames_cfg["max_pixels_per_frame"], self.frames_cfg["size_factor"])

    def batch(self, texts, frames_list, metas, messages=None):
        """One left-padded batch; row i is the chat turn messages[i], or the video and texts[i]."""
        messages = messages or [video_message(t) for t in texts]
        chats = [self.processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages]
        enc = self.processor(text=chats, videos=frames_list, video_metadata=metas, do_sample_frames=False,
                             size=self.frames_cfg["processor_size"], padding=True, return_tensors="pt")
        return {k: enc[k] for k in ("input_ids", "attention_mask", "pixel_values_videos", "video_grid_thw")}


def until_eos(ids, eos_ids, pad_id):
    """Generated ids up to and including the first EOS."""
    out = []
    for t in ids.tolist():
        if t == pad_id and t not in eos_ids:
            break
        out.append(t)
        if t in eos_ids:
            break
    return out


def repeat_rows(enc, n):
    """Each row repeated n times in a row, with its video."""
    if n == 1:
        return enc
    rows = enc["video_grid_thw"].prod(-1).tolist()
    starts = [sum(rows[:i]) for i in range(len(rows))]
    return {"input_ids": enc["input_ids"].repeat_interleave(n, 0),
            "attention_mask": enc["attention_mask"].repeat_interleave(n, 0),
            "pixel_values_videos": torch.cat([enc["pixel_values_videos"][s:s + r] for s, r in zip(starts, rows)
                                              for _ in range(n)]),
            "video_grid_thw": enc["video_grid_thw"].repeat_interleave(n, 0)}


def generate(model, enc, device, sampling, n, eos_ids, pad_id):
    """n answers to each row of enc, row after row: sampled, or greedy if sampling["greedy"]. Token ids up to EOS."""
    enc = repeat_rows(enc, n)
    if sampling.get("greedy"):
        mode = {"do_sample": False}
    else:
        mode = {"do_sample": True, "temperature": sampling["temperature"], "top_p": sampling["top_p"],
                "top_k": sampling["top_k"]}
    with torch.no_grad():
        out = model.generate(**{k: v.to(device) for k, v in enc.items()}, **mode,
                             max_new_tokens=sampling["max_new_tokens"], repetition_penalty=1.0, use_cache=True,
                             pad_token_id=pad_id)
    prompt_len = enc["input_ids"].shape[1]
    return [until_eos(row[prompt_len:], eos_ids, pad_id) for row in out]


def generate_in_chunks(model, visual_cache, clip_keys, enc, device, sampling, n, eos_ids, pad_id, max_rows):
    """generate() on at most max_rows repeated rows at a time; the same rows in the same order as one call. clip_keys:
    the visual-cache key of every repeated row."""
    total = enc["input_ids"].shape[0] * n
    if total <= max_rows:
        visual_cache.clip_keys = clip_keys
        return generate(model, enc, device, sampling, n, eos_ids, pad_id)
    enc = repeat_rows(enc, n)
    rows = enc["video_grid_thw"].prod(-1).tolist()
    starts = [sum(rows[:i]) for i in range(len(rows) + 1)]
    out = []
    for i in range(0, total, max_rows):
        j = min(total, i + max_rows)
        part = {"input_ids": enc["input_ids"][i:j], "attention_mask": enc["attention_mask"][i:j],
                "pixel_values_videos": enc["pixel_values_videos"][starts[i]:starts[j]],
                "video_grid_thw": enc["video_grid_thw"][i:j]}
        visual_cache.clip_keys = clip_keys[i:j]
        out += generate(model, part, device, sampling, 1, eos_ids, pad_id)
    return out


def select_row(enc, i):
    """Row i of a left-padded batch, padding removed, with its video."""
    ids = enc["input_ids"][i][enc["attention_mask"][i].bool()][None]
    rows = enc["video_grid_thw"].prod(-1).tolist()
    s = sum(rows[:i])
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids),
            "pixel_values_videos": enc["pixel_values_videos"][s:s + rows[i]],
            "video_grid_thw": enc["video_grid_thw"][i:i + 1]}


def completion_logits(model, enc, completion, device):
    """Logits predicting each completion token (the prompt and the completion in one forward)."""
    ids = torch.cat([enc["input_ids"][0].to(device), torch.tensor(completion, device=device)])[None]
    out = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                pixel_values_videos=enc["pixel_values_videos"].to(device),
                video_grid_thw=enc["video_grid_thw"].to(device), logits_to_keep=len(completion) + 1)
    return out.logits[0, :-1]


def token_logps(logits, completion, device):
    """log p(o_t) of each completion token [L] (fp32)."""
    lp = torch.log_softmax(logits.float(), -1)
    return lp.gather(-1, torch.tensor(completion, device=device)[:, None])[:, 0]
