#!/usr/bin/env python
"""Qwen3-VL video evaluation, protocol p1 "32-frame  CoT, rule-scored, failures-as-wrong", in one file.

Benchmarks (the paper's 10): Video-MME Video-MME-v2 MVBench MLVU_MCQ LongVideoBench TempCompass_MCQ VSI-Bench Video-Holmes
WorldSense QBench_Video_MCQ

Reference environment (results are comparable only with the same versions; the script warns on a mismatch):
  VLMEvalKit commit 3c192143007e4eb3f5c1a36558a4f8c1451980cb (datasets, prompts and scorers come from it)
  vllm 0.11.0, transformers 4.57.1, torch 2.8.0+cu128, decord 0.6.0, numpy 2.2.6, pandas 3.1.1
  VLMEvalKit reads its data from $LMUData (TSVs) and $HF_HOME (HF dataset snapshots); set both before running.

Usage:
  python eval/eval_p1.py --model /path/to/hf_checkpoint --name my_ckpt --gpus 0,1,2,3 [--data Video-MME ...]
  python eval/eval_p1.py ... --smoke          # first row of every prompt / scorer path (fast sanity check)
  python eval/eval_p1.py ... --eval-only      # score what is already generated
  python eval/eval_p1.py ... --dry-run 5      # no GPU: build prompts + decode frames of 5 rows per benchmark
Rerunning the same command resumes (rows already generated under the same settings hash are skipped).
Output: <out>/p1/<name>/<benchmark>/{raw.s*.jsonl, expected.json, canonical.jsonl, scores.jsonl, summary.json},
        <out>/p1/<name>/results.json, <out>/p1/<name>/settings.json
"""
import argparse
import ast
import hashlib
import json
import math
import multiprocessing as mp
import os
import os.path as osp
import queue
import re
import signal
import sys
import time
import traceback

import numpy as np

# =====================================================================================================================
# a. frames / fps: 32 frames, uniform over the whole clip; no fps-based sampling (effective fps = 32 / duration).
#    indices = round(linspace(first, last, 32)) over the clip's inclusive frame range; a clip shorter than 32 frames
#    gets repeated indices (never fewer than 32 frames). MVBench rows with bound=True: sampled inside [start, end].
N_FRAMES = 32
FPS = None
# b. pixels: at most 262,144 px per frame (512 x 512); aspect kept, both sides floored to multiples of 32, never
#    upscaled. No whole-video budget (total_pixels not set). The processor's own resize is then a no-op.
MAX_PIXELS_PER_FRAME = 262144
TOTAL_PIXELS = None
SIZE_FACTOR = 32                                                      # patch 16 x spatial merge 2
IMAGE_MIN_PIXELS, IMAGE_MAX_PIXELS = 65536, 16777216                  # question images, if a benchmark has any
PROCESSOR_SIZE = {"shortest_edge": 4096, "longest_edge": 25165824}     # bounds on frames x H x W: never binds
# c. decoding: 16384 tokens for reasoning + answer; the model's generation_config sampling defaults are not used
SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20, max_tokens=16384, repetition_penalty=1.0, presence_penalty=1.5,
                frequency_penalty=0.0, seed=0, n=1, stop=None, stop_token_ids=None, skip_special_tokens=True)
ENGINE = dict(dtype="bfloat16", max_model_len=32768, tensor_parallel_size=1, enable_prefix_caching=False,
              max_num_seqs=1, seed=0, limit_mm_per_prompt={"video": 1, "image": 1},
              mm_processor_kwargs={"size": PROCESSOR_SIZE})
GPU_UTIL = 0.85                                                       # one engine per GPU, one request at a time
# d. CoT instruction (appended after the native prompt, followed by the task's answer contract); no system prompt
COT = ("Provide your thinking process between the <think> and </think> tags, and then give your final answer "
       "between the <answer> and </answer> tags.")
CONTRACT = {
    "mcq": "Inside <answer></answer>, write only the letter of one option ({labels}), with no other text.",
    "mcq_caption": "Inside <answer></answer>, write only the identifier of one option ({labels}), with no other text.",
    "numeric": "Inside <answer></answer>, write only a single number (no units, no other text).",
}
# native answer-only devices removed from each benchmark's own prompt before the CoT text is appended
#   drop_item: the whole message item equals the string; cut: the string is cut out of the item's text
VMME_RESPOND = "Respond with only the letter (A, B, C, or D) of the correct option.\n"
REMOVALS = {
    "Video-MME": [("cut", VMME_RESPOND), ("cut_suffix", "\nAnswer: ")],
    "WorldSense": [("cut", VMME_RESPOND), ("cut_suffix", "\nAnswer: ")],
    "Video-MME-v2": [("cut", "Select the best answer to the following multiple-choice question based on the video. "
                             "Respond with only the letter (A, B, C, D, E, F, G, or H) of the correct option.")],
    "MVBench": [("drop_item", "\nOnly give the best option."), ("drop_item", "Best option:(")],
    "MLVU_MCQ": [("drop_item", "\nOnly give the best option.")],
    "LongVideoBench": [("cut", "\nAnswer with the option's letter from the given choices directly.")],
    "TempCompass_MCQ": [("drop_item", "\nPlease directly give the best option:")],
    "VSI-Bench": [("cut_any", ["\nAnswer with the option's letter from the given choices directly.",
                               "\nAnswer briefly and directly in one float number."])],
    "Video-Holmes": [("cut", " Provide your reasoning between the <think> and </think> tags, and then give your "
                             "final answer between the <answer> and </answer> tags."),
                     ("cut", "     Your answer:")],
    "QBench_Video_MCQ": [("drop_item", "\nPlease answer the question in the following format: the uppercase letter of "
                                       "the correct answer option itself.\nPlease do not add any other answers beyond this.\n")],
}
# =====================================================================================================================

PROTOCOL = "p1"
ADAPTER_VERSION = "cot-adapter-v1"
PARSER_VERSION = "strict-final-answer-v1"
SCORER_VERSION = "native-adapter-v1"
DECODE_TIMEOUT_S = 900
REFERENCE_VERSIONS = {"vllm": "0.11.0", "transformers": "4.57.1", "vlmevalkit_commit": "3c192143007e4eb3f5c1a36558a4f8c1451980cb"}

# benchmark -> (VLMEvalKit class, constructor kwargs); nframe / fps here only affect VLMEvalKit's own frame dumps,
# which are not used (frames come from decode_video below)
SCOPES = {
    "Video-MME": ("VideoMME", dict(dataset="Video-MME", use_subtitle=False, nframe=N_FRAMES, fps=-1)),
    "Video-MME-v2": ("VideoMMEv2", dict(dataset="Video-MME-v2", nframe=N_FRAMES, fps=-1, with_subtitle=False,
                                        subtitle_interleave=False, reasoning=False)),
    "MVBench": ("MVBench", dict(dataset="MVBench", nframe=N_FRAMES, fps=-1)),
    "MLVU_MCQ": ("MLVU_MCQ", dict(dataset="MLVU_MCQ", nframe=N_FRAMES, fps=-1)),
    "LongVideoBench": ("LongVideoBench", dict(dataset="LongVideoBench", use_subtitle=False, nframe=N_FRAMES, fps=-1)),
    "TempCompass_MCQ": ("TempCompass_MCQ", dict(dataset="TempCompass_MCQ", nframe=N_FRAMES, fps=-1)),
    "VSI-Bench": ("VsiBench", dict(dataset="VSI-Bench", nframe=N_FRAMES, fps=-1)),
    "Video-Holmes": ("Video_Holmes", dict(dataset="Video_Holmes", nframe=N_FRAMES, fps=-1)),
    "WorldSense": ("WorldSense", dict(dataset="WorldSense", use_subtitle=False, use_audio=False, nframe=N_FRAMES, fps=-1)),
    "QBench_Video_MCQ": ("QBench_Video_MCQ", dict(dataset="QBench_Video_MCQ", nframe=N_FRAMES, fps=-1)),
}
ORDER = list(SCOPES)
# the reference run's TSVs (rows, md5): a different TSV means results are not comparable (warning only)
REFERENCE_TSV = {
    "Video-MME": (2700, "85bdd91f9b29a99354c23b97ab7c113c"), "Video-MME-v2": (3200, "ecd7dbb2900f0cb549d4e85b64af1476"),
    "MVBench": (4000, "fd21d36522cdedd46d84dc46715ad832"), "MLVU_MCQ": (2174, "bb5c37e7cf8d43fc9a25c23d2b4633f5"),
    "LongVideoBench": (1337, "82905eae3a5ae7383c5a8ee9655e1ab9"), "TempCompass_MCQ": (3083, "7efbb9e6d9dabacd22daf274852691dd"),
    "VSI-Bench": (5130, "34544fd83241391d83eff087a1be7d83"),
    "Video-Holmes": (1837, "4cffcced05a8de48789bed940e66fd61"), "WorldSense": (3172, "bfc25490be4080aa5494b883370b6b1f"),
    "QBench_Video_MCQ": (622, "9d6760d75fa80aa9fd5e5cf1ea274ace"),
}
BREAKDOWN = {
    "Video-MME": ["duration", "domain", "sub_category", "task_type"],
    "Video-MME-v2": ["group_type", "group_structure", "level", "second_head", "third_head"],
    "MVBench": ["task_type"],
    "MLVU_MCQ": ["task_type"],
    "LongVideoBench": ["duration_group", "question_category", "level"],
    "TempCompass_MCQ": ["dim", "task_type"],
    "VSI-Bench": ["question_type"],
    "Video-Holmes": ["question_type"],
    "WorldSense": ["duration", "domain", "sub_category", "task_domain", "task_type"],
    "QBench_Video_MCQ": ["dimensions"],
}
VSI_NA = {"object_abs_distance", "object_size_estimation", "object_counting", "room_size_estimation"}
_LETTER_PREFIX = re.compile(r"^\s*\(?([A-Z])[\.\):]")


# ===================================================================================================== judge blocking
class JudgeCalled(RuntimeError):
    pass


JUDGE_CALLS = []


def _judge_blocked(*a, **k):
    JUDGE_CALLS.append((a, k))
    raise JudgeCalled(f"judge model construction attempted (model={k.get('model')}); judges are disabled")


def block_judges():
    """Any VLMEvalKit build_judge call raises; API keys blanked (rule-based scoring only)."""
    for var in ("OPENAI_API_KEY", "OPENAI_API_BASE", "AZURE_OPENAI_API_KEY", "LMUData_JUDGE"):
        os.environ.pop(var, None)
    import vlmeval.dataset  # noqa: F401
    for name, mod in list(sys.modules.items()):
        if name.startswith("vlmeval") and mod is not None and hasattr(mod, "build_judge"):
            setattr(mod, "build_judge", _judge_blocked)


# ========================================================================================================= benchmarks
def build_dataset(name):
    """The VLMEvalKit dataset (its own prepare_dataset: TSV download + integrity check), with read-only stubs for
    the native side effects that write into the dataset folder (frames come from decode_video, not from these)."""
    import vlmeval.dataset as D
    cls, kw = SCOPES[name]
    ds = getattr(D, cls)(**kw)
    if name == "MVBench":
        # native video_llm path cuts the clip to a new file with moviepy; we keep the source and sample inside the bound
        ds.load_into_video_and_process = lambda line: osp.join(ds.data_root, line["prefix"], line["video"])
    if name in ("Video-Holmes", "WorldSense"):
        # build_prompt dumps 32 jpgs per video even when video_llm=True; the frames are unused on that path
        import decord

        def _probe(video, video_llm=False, _ds=ds, _name=name):
            sub = "video" if _name == "Video-Holmes" else "videos"
            vr = decord.VideoReader(osp.join(_ds.data_root, sub, video + ".mp4"), num_threads=1)
            return [], [], {"fps": vr.get_avg_fps(), "n_frames": len(vr)}
        ds.save_video_frames = _probe
    return ds


def tsv_md5(ds):
    from vlmeval.smp import md5
    return md5(ds.data_file)


def _plain(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, float) and v != v:
        return None
    return v


def dataset_rows(name, ds):
    """Native rows in TSV order as plain dicts, plus qid, video_id, kind (answer type) and labels (option ids)."""
    out = []
    for i in range(len(ds.data)):
        r = {k: _plain(v) for k, v in ds.data.iloc[i].to_dict().items()}
        r["_pos"] = i
        r["qid"] = f"{name}:{r['index']}"
        r["video_id"] = _video_id(name, r)
        r["kind"], r["labels"] = _kind_labels(name, r)
        out.append(r)
    return out


def _video_id(name, r):
    if name == "MVBench":
        return f"{r['prefix']}{r['video']}"
    if name == "MLVU_MCQ":
        return f"{r['prefix']}/{r['video']}"
    if name == "QBench_Video_MCQ":
        return str(r.get("video_path", r["video"]))
    return str(r["video"])


def _letters_from_candidates(cands):
    labels = []
    for c in cands:
        m = _LETTER_PREFIX.match(str(c))
        if not m:
            raise ValueError(f"candidate without a letter label: {c!r}")
        labels.append(m.group(1))
    return labels


def _seq_letters(n):
    return [chr(ord("A") + i) for i in range(n)]


def tempcompass_ids(cands):
    """caption_matching options look like 'Sentence A: ...', 'Caption B: ...', 'Option 1: ...'. Returns the full
    identifiers ('Sentence A') and their short forms ('A')."""
    full, short = [], []
    for c in cands:
        head = c.split(": ")[0]
        full.append(head)
        short.append(head.replace("Sentence ", "").replace("Option ", "").replace("Caption ", ""))
    return full, short


def _kind_labels(name, r):
    if name in ("Video-MME", "LongVideoBench", "WorldSense", "Video-Holmes"):
        cands = ast.literal_eval(r["candidates"]) if isinstance(r["candidates"], str) else r["candidates"]
        if name == "LongVideoBench":
            return "mcq", _seq_letters(len(cands))
        return "mcq", _letters_from_candidates(cands)
    if name in ("MVBench", "MLVU_MCQ"):
        return "mcq", _seq_letters(len(ast.literal_eval(r["candidates"])))
    if name == "Video-MME-v2":
        opts = [l for l in str(r["options"]).split("\n") if l.strip()]
        return "mcq", _letters_from_candidates(opts)
    if name == "TempCompass_MCQ":
        cands = ast.literal_eval(r["candidates"])
        if r["task_type"] == "caption_matching":
            return "mcq_caption", tempcompass_ids(cands)[1]
        return "mcq", _letters_from_candidates(cands)
    if name == "VSI-Bench":
        if r["question_type"] in VSI_NA:
            return "numeric", None
        return "mcq", _letters_from_candidates(ast.literal_eval(r["candidates"]))
    if name == "QBench_Video_MCQ":
        opts = [l for l in str(r["question"]).split("\n")[1:] if _LETTER_PREFIX.match(l)]
        return "mcq", _letters_from_candidates(opts)
    raise KeyError(name)


def native_message(name, ds, r):
    """ds.build_prompt(line, video_llm=True) on a fresh copy of the native row (some build_prompts mutate it)."""
    import pandas as pd
    for attempt in range(3):          # decord occasionally fails transiently when a native build_prompt opens a video
        line = pd.Series({k: v for k, v in r.items() if k in ds.data.columns})
        try:
            return [dict(m) for m in ds.build_prompt(line, video_llm=True)]
        except Exception as e:
            if "DECORDError" not in type(e).__name__ or attempt == 2:
                raise
            time.sleep(2)


def video_sources(name, ds, r, message):
    """What decode_video reads for the message's video item: a file or a frame folder, an optional clip bound in
    seconds (timestamps clip-relative, as in the native MVBench clip export)."""
    vids = [m for m in message if m["type"] == "video"]
    assert len(vids) == 1, (name, r["qid"], len(vids))
    src = {"path": vids[0]["value"], "kind": "video", "bound": None, "time_base": "video"}
    if name == "MVBench":
        src["path"] = osp.join(ds.data_root, r["prefix"], r["video"])
        if r["data_type"] == "frame":
            src.update(kind="frames", frame_fps=3.0, first_index=1)      # tvqa frames_fps3, files 00001.jpg...
        if str(r["bound"]) in ("True", "true", "1"):
            src["bound"] = [float(r["start"]), float(r["end"])]
            src["time_base"] = "clip"
    return [src]


def smoke_rows(scope, rows):
    """Fixed smoke subset: the first row (TSV order) of every prompt / scorer path."""
    key = {
        "Video-MME": lambda r: r["duration"],
        "Video-MME-v2": lambda r: r["group_type"],
        "MVBench": lambda r: r["task_type"],
        "MLVU_MCQ": lambda r: r["task_type"],
        "LongVideoBench": lambda r: r["duration_group"],
        "TempCompass_MCQ": lambda r: (r["task_type"], r["dim"]),
        "VSI-Bench": lambda r: r["question_type"],
        "Video-Holmes": lambda r: r["question_type"],
        "WorldSense": lambda r: r["task_domain"],
        "QBench_Video_MCQ": lambda r: str(r["dimensions"]).split(",")[0],
    }[scope]
    seen, out = set(), []
    for r in rows:
        k = key(r)
        if k not in seen:
            seen.add(k)
            out.append(r)
    if scope == "Video-MME-v2":          # whole native groups (4 consecutive rows) for the group scorer
        pos = sorted({r["_pos"] // 4 for r in out})
        out = [r for r in rows if r["_pos"] // 4 in pos]
    return out


# ============================================================================================================ media
def frame_indices(lo, hi, n=N_FRAMES):
    assert hi >= lo >= 0, (lo, hi)
    return np.linspace(lo, hi, n).round().astype(int).tolist()


def target_size(h, w, max_pixels=MAX_PIXELS_PER_FRAME, factor=SIZE_FACTOR):
    scale = min(1.0, (max_pixels / (h * w)) ** 0.5)
    nh = max(factor, int(h * scale // factor) * factor)
    nw = max(factor, int(w * scale // factor) * factor)
    return nh, nw


def _resize(frames):
    """uint8 [T, H, W, C] -> resized uint8 [T, H', W', C] (bicubic, antialiased)."""
    import torch
    t = torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous()
    nh, nw = target_size(t.shape[2], t.shape[3])
    if (nh, nw) != tuple(t.shape[2:]):
        t = torch.nn.functional.interpolate(t.float(), size=(nh, nw), mode="bicubic", antialias=True,
                                            align_corners=False).round().clamp(0, 255).to(torch.uint8)
    return t.permute(0, 2, 3, 1).contiguous().numpy()


def decode_video(src, n=N_FRAMES):
    """Returns (frames uint8 [T, H, W, C], video metadata for vLLM, record for the log)."""
    if src["kind"] == "frames":
        from PIL import Image
        files = sorted(f for f in os.listdir(src["path"]) if f.endswith(".jpg"))
        n_total, fps, first = len(files), float(src["frame_fps"]), int(src.get("first_index", 1))
        last = first + n_total - 1
        lo, hi = first, last
        if src["bound"]:
            lo = max(first, round(src["bound"][0] * fps))
            hi = min(round(src["bound"][1] * fps), last)
        idx = frame_indices(lo, hi, n)
        frames = np.stack([np.asarray(Image.open(os.path.join(src["path"], f"{i:05d}.jpg")).convert("RGB")) for i in idx])
    else:
        import decord
        vr = decord.VideoReader(src["path"], ctx=decord.cpu(0), num_threads=1)
        n_total, fps = len(vr), float(vr.get_avg_fps()) or 30.0
        lo, hi = 0, n_total - 1
        if src["bound"]:
            lo = max(0, round(src["bound"][0] * fps))
            hi = min(round(src["bound"][1] * fps), n_total - 1)
        idx = frame_indices(lo, hi, n)
        frames = vr.get_batch(idx).asnumpy()
    orig_hw = frames.shape[1:3]
    frames = _resize(frames)
    rel = [i - lo for i in idx]
    clip_len = hi - lo + 1
    meta = {"total_num_frames": clip_len, "fps": fps, "duration": clip_len / fps, "frames_indices": rel,
            "do_sample_frames": False, "width": int(frames.shape[2]), "height": int(frames.shape[1]),
            "video_backend": "decord"}
    rec = {"source_frames_total": n_total, "source_fps": fps, "clip_frame_range": [lo, hi], "bound_s": src["bound"],
           "time_base": src["time_base"], "frame_indices": idx, "timestamps_s": [round(r / fps, 3) for r in rel],
           "n_distinct": len(set(idx)), "orig_hw": list(map(int, orig_hw)),
           "resized_hw": [int(frames.shape[1]), int(frames.shape[2])],
           "realized_interval_s": round((hi - lo) / fps / (n - 1), 4) if n > 1 else None}
    return frames, meta, rec


def smart_resize(height, width, factor, min_pixels, max_pixels):
    """qwen_vl_utils.vision_process.smart_resize (same rounding)."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError(f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}")
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def load_image(path):
    """Question image: RGB, aspect kept, sides rounded to multiples of 32 inside the Qwen3-VL image
    processor's default pixel range (so the processor's resize is a no-op)."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    w, h = im.size
    nh, nw = smart_resize(h, w, factor=SIZE_FACTOR, min_pixels=IMAGE_MIN_PIXELS, max_pixels=IMAGE_MAX_PIXELS)
    if (nw, nh) != (w, h):
        im = im.resize((nw, nh), Image.BICUBIC)
    return im, {"orig_wh": [w, h], "resized_wh": [nw, nh]}


# =========================================================================================================== prompt
def contract(kind, labels=None, full_ids=None):
    if kind == "mcq":
        return CONTRACT["mcq"].format(labels=", ".join(labels))
    if kind == "mcq_caption":
        return CONTRACT["mcq_caption"].format(labels=", ".join(full_ids))
    return CONTRACT[kind].format()


def adapt(scope, message, kind, labels=None, full_ids=None):
    """Native message -> CoT message: remove the scope's native answer-only devices (each must occur exactly once),
    append '\\n' + COT + '\\n' + answer contract as one text item. Returns (new_message, ops)."""
    msg = [dict(m) for m in message]
    ops = []
    for op, pat in REMOVALS[scope]:
        if op == "cut_any":
            hits = [(p, i) for p in pat for i, m in enumerate(msg) if m["type"] == "text" and p in m["value"]]
            assert len(hits) == 1, (scope, "cut_any", len(hits))
            p, i = hits[0]
            assert msg[i]["value"].count(p) == 1
            msg[i]["value"] = msg[i]["value"].replace(p, "")
            ops.append({"op": "cut", "item": i, "removed": p})
            continue
        idx = [i for i, m in enumerate(msg) if m["type"] == "text" and
               ((m["value"] == pat) if op == "drop_item" else (pat in m["value"]))]
        assert len(idx) == 1, (scope, op, pat, len(idx))
        i = idx[0]
        if op == "drop_item":
            ops.append({"op": "drop_item", "item": i, "removed": msg[i]["value"], "role": msg[i].get("role")})
            msg.pop(i)
        elif op == "cut":
            assert msg[i]["value"].count(pat) == 1
            msg[i]["value"] = msg[i]["value"].replace(pat, "")
            ops.append({"op": "cut", "item": i, "removed": pat})
        elif op == "cut_suffix":
            assert msg[i]["value"].endswith(pat), (scope, msg[i]["value"][-40:])
            msg[i]["value"] = msg[i]["value"][: -len(pat)]
            ops.append({"op": "cut_suffix", "item": i, "removed": pat})
    tail = "\n" + COT + "\n" + contract(kind, labels, full_ids)
    msg.append({"type": "text", "value": tail})
    ops.append({"op": "append", "text": tail})
    assert not any(m.get("role") == "assistant" for m in msg), "assistant prefill left in the message"
    return msg, ops


def check_adapted(native, adapted, must):
    """Media order unchanged; question and option texts still present verbatim."""
    media = lambda ms: [(m["type"], m["value"]) for m in ms if m["type"] != "text"]
    assert media(native) == media(adapted), "media items changed"
    text = "".join(m["value"] for m in adapted if m["type"] == "text")
    for s in must:
        s = s.strip()
        assert s in text, f"lost from prompt: {s[:80]!r}"


def render_content(message):
    """VLMEvalKit message -> one user turn for the chat template (flattened in order, as the stock Qwen3VLChat does)."""
    content = []
    for m in message:
        if m["type"] == "text":
            content.append({"type": "text", "text": m["value"]})
        elif m["type"] in ("video", "image"):
            content.append({"type": m["type"]})
        else:
            raise ValueError(f"unsupported item {m['type']}")
    return [{"role": "user", "content": content}]


def adapter_hash(scope):
    blob = json.dumps({"v": ADAPTER_VERSION, "cot": COT, "contract": CONTRACT, "removals": REMOVALS[scope]}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def must_contain(scope, r):
    q = str(r.get("question", ""))
    out = [q.strip()[:200]] if q.strip() else []
    if scope in ("MVBench", "MLVU_MCQ", "LongVideoBench"):
        out += [str(c) for c in ast.literal_eval(r["candidates"])]
    elif scope in ("Video-MME", "WorldSense", "TempCompass_MCQ", "VSI-Bench") and r.get("candidates"):
        out += [str(c) for c in ast.literal_eval(r["candidates"])]
    elif scope == "Video-MME-v2":
        out += [l for l in str(r["options"]).split("\n") if l.strip()]
    return out


def option_texts(scope, r):
    """{label: option text}, used by the parser to accept 'B. <exact option text>'."""
    labs = r["labels"]
    if not labs:
        return None
    if scope in ("MVBench", "MLVU_MCQ", "LongVideoBench"):
        return dict(zip(labs, map(str, ast.literal_eval(r["candidates"]))))
    if scope == "TempCompass_MCQ" and r["kind"] == "mcq_caption":
        cands = ast.literal_eval(r["candidates"])
        return {s: c.split(": ", 1)[1] for s, c in zip(labs, cands)}
    if scope == "Video-MME-v2":
        lines = [l for l in str(r["options"]).split("\n") if l.strip()]
    elif scope == "QBench_Video_MCQ":
        lines = [l for l in str(r["question"]).split("\n")[1:] if _LETTER_PREFIX.match(l)]
    else:
        lines = [str(c) for c in ast.literal_eval(r["candidates"])]
    return {l.strip()[0] if not l.strip().startswith("(") else l.strip()[1]: _LETTER_PREFIX.sub("", l, count=1).strip()
            for l in lines}


def build_items(scope, ds, rows):
    items = []
    for r in rows:
        native = native_message(scope, ds, r)
        full_ids = tempcompass_ids(ast.literal_eval(r["candidates"]))[0] if r["kind"] == "mcq_caption" else None
        adapted, ops = adapt(scope, native, r["kind"], r["labels"], full_ids)
        check_adapted(native, adapted, must_contain(scope, r))
        items.append({"scope": scope, "qid": r["qid"], "index": r["index"], "video_id": r["video_id"], "kind": r["kind"],
                      "labels": r["labels"], "full_ids": full_ids, "message": adapted, "adapter_ops": ops,
                      "sources": video_sources(scope, ds, r, adapted),
                      "images": [m["value"] for m in adapted if m["type"] == "image"]})
    return items


# ============================================================================================================ parse
_THINK_OPEN, _THINK_CLOSE = "<think>", "</think>"
_ANS = re.compile(r"<answer>(.*?)</answer>", re.S)
_NUM = re.compile(r"^[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?$|^[-+]?\.\d+$")
_MCQ = re.compile(r"^\(?([A-Z])\)?[\.\):]?$")
_MCQ_TEXT = re.compile(r"^\(?([A-Z])\)?[\.\):]?\s+(.+)$", re.S)


def strip_reasoning(text):
    """Text outside <think>...</think> spans (an unclosed <think> swallows the rest)."""
    out, i = [], 0
    while True:
        j = text.find(_THINK_OPEN, i)
        if j < 0:
            out.append(text[i:])
            break
        out.append(text[i:j])
        k = text.find(_THINK_CLOSE, j + len(_THINK_OPEN))
        if k < 0:
            break
        i = k + len(_THINK_CLOSE)
    rest = "".join(out)
    if _THINK_CLOSE in rest:          # a stray </think> without an opener: reasoning is everything before the last one
        rest = rest.rsplit(_THINK_CLOSE, 1)[1]
    return rest


def _norm(s):
    return " ".join(s.split()).lower()


def final_block(completion, prefill=""):
    """(status, payload) of the final <answer> block outside the reasoning region.
    status: ok | missing | unclosed | empty | conflicting; only ok is scored, everything else counts as wrong."""
    outside = strip_reasoning(prefill + completion)
    blocks = [b.strip() for b in _ANS.findall(outside)]
    if not blocks:
        return ("unclosed", None) if "<answer>" in outside else ("missing", None)
    if any(b == "" for b in blocks):
        return "empty", None
    if len(set(_norm(b) for b in blocks)) > 1:
        return "conflicting", None
    return "ok", blocks[-1]


def parse_answer(completion, kind, prefill="", labels=None, options=None, full_ids=None):
    st, payload = final_block(completion, prefill)
    res = {"status": st, "reason": st, "payload": payload, "value": None}
    if st != "ok":
        return res
    p = payload.strip()
    try:
        if kind == "mcq":
            v = _parse_mcq(p, labels, options)
        elif kind == "mcq_caption":
            v = _parse_caption(p, labels, full_ids, options)
        elif kind == "numeric":
            v = _parse_number(p)
        else:
            raise KeyError(kind)
    except ValueError as e:
        res.update(status="invalid", reason=f"invalid: {e}")
        return res
    res["value"] = v
    return res


def _parse_mcq(p, labels, options):
    m = _MCQ.match(p)
    if m:
        lab = m.group(1)
    else:
        m = _MCQ_TEXT.match(p)
        if not m:
            raise ValueError("not an option letter")
        lab, text = m.group(1), m.group(2)
        if not options or lab not in options or _norm(text).rstrip(".") != _norm(options[lab]).rstrip("."):
            raise ValueError("letter followed by text that is not that option")
    if lab not in labels:
        raise ValueError(f"label {lab} not among {labels}")
    return lab


def _parse_caption(p, short_ids, full_ids, options):
    cand = p.split(": ", 1)
    head = cand[0].strip().rstrip(".")
    for s, f in zip(short_ids, full_ids):
        if head in (s, f):
            if len(cand) == 2 and options and _norm(cand[1]).rstrip(".") != _norm(options[s]).rstrip("."):
                raise ValueError("identifier followed by text that is not that option")
            return s
    raise ValueError(f"not one of {full_ids}")


def _parse_number(p):
    if not _NUM.match(p):
        raise ValueError("not a single number")
    v = float(p.replace(",", ""))
    if not math.isfinite(v):
        raise ValueError("not finite")
    return v


# ============================================================================================================ score
def canonical(scope, r, value):
    """Validated answer -> the string the benchmark's native VLMEvalKit evaluator expects."""
    k = r["kind"]
    if scope in ("Video-MME", "Video-MME-v2", "LongVideoBench", "WorldSense", "QBench_Video_MCQ"):
        return value
    if scope in ("MVBench", "MLVU_MCQ"):
        return f"({value})"
    if scope == "TempCompass_MCQ":
        if k == "mcq_caption":
            full, short = tempcompass_ids(ast.literal_eval(r["candidates"]))
            return full[short.index(value)]
        return value
    if scope == "VSI-Bench":
        return value if k == "mcq" else repr(float(value))
    if scope == "Video-Holmes":
        return f"<answer>{value}</answer>"
    raise KeyError(scope)


def row_score(scope, r, canon):
    """The native per-row rule of the benchmark's evaluate(), applied to the canonical input."""
    import pandas as pd
    k = r["kind"]
    if scope == "Video-MME":
        from vlmeval.dataset.utils.videomme import extract_characters_regex
        p = extract_characters_regex(canon)
        assert p != "", canon
        return {"score": int(p == r["answer"])}
    if scope == "Video-MME-v2":
        from vlmeval.dataset.utils.videomme import extract_characters_regex_v2
        p = extract_characters_regex_v2(canon)
        assert p != "", canon
        return {"score": int(p == r["answer"])}
    if scope == "LongVideoBench":
        from vlmeval.dataset.utils.longvideobench import extract_characters_regex
        p = extract_characters_regex(canon)
        assert p != "", canon
        return {"score": int(p == chr(ord("A") + int(r["correct_choice"])))}
    if scope == "WorldSense":
        from vlmeval.dataset.utils.worldsense import extract_characters_regex
        p = extract_characters_regex(canon)
        assert p != "", canon
        return {"score": int(p == r["answer"])}
    if scope == "MVBench":
        from vlmeval.dataset.utils.mvbench import check_ans
        ans, cands = r["answer"], ast.literal_eval(r["candidates"])
        gt = f"({chr(ord('A') + cands.index(ans))}) {ans}"
        return {"score": int(check_ans(canon, gt))}
    if scope == "MLVU_MCQ":
        # native MLVU_MCQ.evaluate + check_ans_with_model with model=None (rule + can_infer, never a judge)
        from vlmeval.dataset.utils.mlvu import check_ans_with_model
        ans, cands = r["answer"], ast.literal_eval(r["candidates"])
        answer_idx = -1
        for i, c in enumerate(cands):
            if c == ans:
                answer_idx = i
        gt = f"({chr(ord('A') + answer_idx)}) {ans}"
        item = {kk: v for kk, v in r.items() if kk in ("question", "answer", "candidates", "task_type", "index")}
        item["prediction"] = canon
        for i, c in enumerate(cands):
            item[chr(ord("A") + i)] = c
            if c == item["answer"]:
                item["answer"] = chr(ord("A") + i)
        return {"score": int(check_ans_with_model(canon, gt, None, item, "MLVU_MCQ"))}
    if scope == "TempCompass_MCQ":
        from vlmeval.dataset.utils.tempcompass import eval_rule_caption_matching, eval_rule_multi_choice
        line = {"prediction": canon, "answer": r["answer"], "candidates": r["candidates"]}
        res = (eval_rule_caption_matching if k == "mcq_caption" else eval_rule_multi_choice)(line)
        assert res != "fail", canon
        return {"score": int(res)}
    if scope == "VSI-Bench":
        from vlmeval.dataset.utils.spatial_bench.cal_scores import compute_mcq_score, compute_na_score
        df = pd.DataFrame([{"prediction": canon, "answer": r["answer"]}])
        if k == "mcq":
            out = compute_mcq_score(df).iloc[0]
            return {"hit": float(out["hit"]), "pred_extracted": out["pred_extracted"]}
        out = compute_na_score(df).iloc[0]
        return {"MRA:.5:.95:.05": float(out["MRA:.5:.95:.05"]), "pred_extracted": out["pred_extracted"]}
    if scope == "Video-Holmes":
        from vlmeval.dataset.utils.videoholmes import extract_option
        p = extract_option(canon)
        return {"score": int(p == r["answer"]), "judge_pred": p}
    if scope == "QBench_Video_MCQ":
        from vlmeval.dataset.utils.qbench_video import check_ans_mcq
        ans = r["answer"]
        return {"score": int(check_ans_mcq(canon, ans, ans.split(".")[0].strip(), ans.split(".")[1].strip()))}
    raise KeyError(scope)


def failed_score(scope, r):
    """A row with no valid answer: zero in the benchmark's metric, kept in every denominator."""
    if scope == "VSI-Bench":
        return {"hit": 0.0} if r["kind"] == "mcq" else {"MRA:.5:.95:.05": 0.0}
    return {"score": 0}


def aggregate(scope, df, work_dir):
    """VLMEvalKit's own aggregation on the per-row scores (one row per expected question, native TSV order)."""
    os.makedirs(work_dir, exist_ok=True)
    path = os.path.join(work_dir, "scored_native.xlsx")
    if scope in ("Video-MME", "LongVideoBench", "WorldSense"):
        import importlib
        mod = {"Video-MME": "videomme", "LongVideoBench": "longvideobench", "WorldSense": "worldsense"}[scope]
        get_dimension_rating = importlib.import_module(f"vlmeval.dataset.utils.{mod}").get_dimension_rating
        df.to_excel(path, index=False)
        rat = get_dimension_rating(path)
        return {"primary": {"accuracy": 100 * float(rat["overall"]["overall"])}, "native": rat}
    if scope == "Video-MME-v2":
        from vlmeval.dataset.videommev2 import get_final_rating
        _check_v2_groups(df)
        df.to_excel(path, index=False)
        rat = get_final_rating(path)
        fr = rat["final_rating"]
        return {"primary": {"question_accuracy": 100 * df["score"].mean(), "non_linear_score (native 'total')": fr["total"],
                            "relevance_score": fr["relevance_score"], "logic_score": fr["logic_score"]}, "native": rat}
    if scope == "MVBench":
        from vlmeval.dataset.utils.mvbench import get_dimension_rating
        df.to_excel(path, index=False)
        rat = get_dimension_rating(path)
        return {"primary": {"accuracy": 100 * rat["overall"][0] / rat["overall"][1]}, "native": rat}
    if scope in ("MLVU_MCQ", "TempCompass_MCQ", "QBench_Video_MCQ"):
        import importlib
        mod = {"MLVU_MCQ": "mlvu", "TempCompass_MCQ": "tempcompass", "QBench_Video_MCQ": "qbench_video"}[scope]
        get_dimension_rating = importlib.import_module(f"vlmeval.dataset.utils.{mod}").get_dimension_rating
        assert (df["score"] >= 0).all()
        df.to_excel(path, index=False)
        rat = get_dimension_rating(path)
        succ, tot = sum(v[0] for v in rat.values()), sum(v[1] for v in rat.values())
        prim = {"accuracy (micro, native overall)": 100 * succ / tot}
        if scope == "MLVU_MCQ":      # M-Avg = sum(success) / sum(total) over the 7 MCQ tasks
            prim = {"M-Avg (native: micro over 7 tasks)": 100 * succ / tot,
                    "task-macro mean (supplementary)": 100 * sum(v[0] / v[1] for v in rat.values()) / len(rat)}
        return {"primary": prim, "native": {kk: [v[0], v[1], round(100 * v[0] / v[1], 2)] for kk, v in rat.items()}}
    if scope == "VSI-Bench":
        from vlmeval.dataset.vsibench import VsiBench
        mcq = df[df["kind"] == "mcq"].copy()
        na = df[df["kind"] == "numeric"].copy()
        summ = VsiBench._aggregate(None, mcq, na)
        summ = {kk: v for kk, v in summ.items() if kk not in ("tabulated_keys", "tabulated_results")}
        return {"primary": {"overall (native macro over 8 types)": summ["overall"],
                            "MCQ accuracy (micro, supplementary)": 100 * mcq["hit"].mean(),
                            "numerical MRA (micro, supplementary)": 100 * na["MRA:.5:.95:.05"].mean()}, "native": summ}
    if scope == "Video-Holmes":
        from vlmeval.dataset.utils.videoholmes import get_dimension_rating
        df.to_excel(path, index=False)
        rat = get_dimension_rating(path)
        return {"primary": {"accuracy": 100 * rat["total"]["acc"]}, "native": rat}
    raise KeyError(scope)


def _check_v2_groups(df):
    """Native get_final_rating groups rows by position (i // 4): require complete 4-row groups in TSV order."""
    assert len(df) % 4 == 0, len(df)
    assert list(df["index"]) == sorted(df["index"]), "rows not in native index order"
    for g in range(len(df) // 4):
        blk = df.iloc[4 * g: 4 * g + 4]
        assert blk["video"].nunique() == 1 and blk["group_type"].nunique() == 1 \
            and blk["group_structure"].astype(str).nunique() == 1, f"group {g} broken"


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if hasattr(o, "item"):
        return o.item()
    return o


# ================================================================================================ settings / versions
def settings_dict():
    return {"protocol": PROTOCOL, "name": "32-frame CoT, rule-scored, failures-as-wrong",
            "a_frames": {"n_frames": N_FRAMES, "fps": FPS, "sampler": "round(linspace(first, last, 32)) over the clip",
                         "short_clip": "repeated indices"},
            "b_pixels": {"max_pixels_per_frame": MAX_PIXELS_PER_FRAME, "total_pixels": TOTAL_PIXELS,
                         "size_factor": SIZE_FACTOR, "resize": "aspect kept, floor to x32, never upscaled, bicubic antialias",
                         "image_min_pixels": IMAGE_MIN_PIXELS, "image_max_pixels": IMAGE_MAX_PIXELS,
                         "processor_size": PROCESSOR_SIZE},
            "c_decoding": SAMPLING, "engine": ENGINE, "gpu_memory_utilization": GPU_UTIL, "requests_per_generate": 1,
            "d_prompt": {"cot": COT, "contracts": CONTRACT, "adapter": ADAPTER_VERSION, "system_prompt": None},
            "parser": PARSER_VERSION, "scorer": SCORER_VERSION, "judge": "none (build_judge blocked)"}


def run_hash(model_path, scope, md5):
    blob = {"settings": settings_dict(), "scope": scope, "scope_cfg": SCOPES[scope], "adapter": adapter_hash(scope),
            "tsv_md5": md5, "model": osp.realpath(model_path)}
    return hashlib.sha256(json.dumps(blob, sort_keys=True, default=str).encode()).hexdigest()[:12]


def versions():
    import importlib
    import subprocess
    out = {}
    for m in ("vllm", "transformers", "torch", "decord", "numpy", "pandas"):
        try:
            out[m] = getattr(importlib.import_module(m), "__version__", "?")
        except Exception:
            out[m] = None
    try:
        import vlmeval
        root = osp.dirname(osp.dirname(osp.abspath(vlmeval.__file__)))
        out["vlmevalkit_commit"] = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True,
                                                  text=True).stdout.strip() or None
    except Exception:
        out["vlmevalkit_commit"] = None
    return out


# ======================================================================================================== generation
def _decode_job(sources):
    out, recs = [], []
    for s in sources:
        frames, meta, rec = decode_video(s)
        out.append((frames, meta))
        recs.append(rec)
    return out, recs


def worker(slot, gpu, model_path, model_name, out_dir, q_in, q_status):
    try:
        _worker(slot, gpu, model_path, model_name, out_dir, q_in, q_status)
    except BaseException:
        # an escaping exception would join the vLLM engine child forever: report, then kill the whole process group
        tb = traceback.format_exc()
        sys.stderr.write(f"[worker {slot}] fatal:\n{tb}\n")
        sys.stderr.flush()
        try:
            q_status.put(("fatal", slot, tb[-1500:]))
            time.sleep(1)
        finally:
            os.killpg(os.getpgrp(), signal.SIGKILL)


def _worker(slot, gpu, model_path, model_name, out_dir, q_in, q_status):
    """One vLLM engine on one GPU that generates several requests at once: up to P1_BATCH_BUNDLES queue
    bundles (rows sharing one video) per llm.generate call, their videos decoded ahead by P1_DECODE_PROCS processes, the
    engine's max_num_seqs raised to P1_MAX_SEQS. Inputs, prompts, sampling (per-request seed 0) and records are the
    script's; only the batch shape differs (outputs can differ from one-at-a-time generation at the level of floating-point
    noise). Each record notes the batch in 'engine_batch'."""
    os.setpgrp()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ["VLLM_PORT"] = str(42000 + 100 * int(gpu) + 10 * (slot % 10))
    import collections
    from concurrent.futures import ProcessPoolExecutor
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    B = int(os.environ.get("P1_BATCH_BUNDLES", "8"))
    NDEC = int(os.environ.get("P1_DECODE_PROCS", "4"))
    max_seqs = int(os.environ.get("P1_MAX_SEQS", "16"))
    proc = AutoProcessor.from_pretrained(model_path)
    llm = LLM(model=model_path, gpu_memory_utilization=float(os.environ.get("P1_GPU_UTIL", GPU_UTIL)),
              **dict(ENGINE, max_num_seqs=max_seqs))
    sp = SamplingParams(**SAMPLING)
    q_status.put(("ready", slot, repr(sp) + f" | batch: {B} bundles, max_num_seqs {max_seqs}, {NDEC} decoders"))
    pad_v = proc.tokenizer.convert_tokens_to_ids("<|video_pad|>")
    pad_i = proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    ctx = mp.get_context("spawn")
    pool = ProcessPoolExecutor(NDEC, mp_context=ctx)
    files = {}
    pending = collections.deque()
    state = {"stop": False}

    def top_up(block_if_empty):
        while not state["stop"] and len(pending) < 3 * B:
            if block_if_empty and not pending:
                b = q_in.get()
            else:
                try:
                    b = q_in.get_nowait()
                except queue.Empty:
                    return
            if b is None:
                state["stop"] = True
                return
            pending.append([b, pool.submit(_decode_job, b[0]["sources"]), time.time()])

    top_up(True)
    while pending:
        batch = [pending.popleft() for _ in range(min(B, len(pending)))]
        top_up(False)
        reqs, metas = [], []
        for b, fut, t_sub in batch:
            try:
                vids, vrecs = fut.result(timeout=DECODE_TIMEOUT_S)
                err = None
            except Exception as e:
                vids, err = None, f"{type(e).__name__}: {e}"
                if "BrokenProcessPool" in type(e).__name__ or "Timeout" in type(e).__name__:
                    for p in list(getattr(pool, "_processes", {}).values()):
                        p.kill()
                    pool.shutdown(wait=False, cancel_futures=True)
                    pool = ProcessPoolExecutor(NDEC, mp_context=ctx)
                    for e2 in pending:
                        e2[1] = pool.submit(_decode_job, e2[0][0]["sources"])
            t_dec = time.time() - t_sub
            for k, it in enumerate(b):
                if err:
                    q_status.put(("error", slot, it["qid"], "decode: " + err))
                    continue
                try:
                    ims, irecs = [], []
                    for pth in it["images"]:
                        im, rec_i = load_image(pth)
                        ims.append(im)
                        irecs.append(rec_i)
                    prompt = proc.apply_chat_template(render_content(it["message"]), tokenize=False,
                                                      add_generation_prompt=True)
                    anchor = "<|im_start|>assistant\n"
                    prefill = prompt[prompt.rfind(anchor) + len(anchor):]
                    mm = {"video": vids[0]}
                    if ims:
                        mm["image"] = ims[0] if len(ims) == 1 else ims
                    reqs.append({"prompt": prompt, "multi_modal_data": mm})
                    metas.append((it, prefill, vrecs, irecs, round(t_dec, 3) if k == 0 else 0.0, prompt))
                except Exception:
                    q_status.put(("error", slot, it["qid"], traceback.format_exc()[-1500:]))
        if reqs:
            t1 = time.time()
            try:
                outs = llm.generate(reqs, sp, use_tqdm=False)
            except Exception:
                tb = traceback.format_exc()[-1500:]
                for m in metas:
                    q_status.put(("error", slot, m[0]["qid"], tb))
                outs = None
            lat = time.time() - t1
            for m, res in zip(metas, outs or []):
                it, prefill, vrecs, irecs, t_dec, prompt = m
                try:
                    o = res.outputs[0]
                    ids = list(res.prompt_token_ids)
                    rec = {"model": model_name, "run_hash": it["run_hash"], "protocol": PROTOCOL, "scope": it["scope"],
                           "qid": it["qid"], "index": it["index"], "video_id": it["video_id"], "kind": it["kind"],
                           "labels": it["labels"], "full_ids": it["full_ids"], "raw_completion": o.text,
                           "known_prefill": prefill, "finish_reason": o.finish_reason, "stop_reason": o.stop_reason,
                           "n_gen_tokens": len(o.token_ids), "n_prompt_tokens": len(ids),
                           "n_video_tokens": ids.count(pad_v), "n_image_tokens": ids.count(pad_i),
                           "latency_s": round(lat / len(reqs), 3), "decode_s": t_dec,
                           "frames": vrecs, "image": irecs, "prompt_text": prompt,
                           "adapter_ops": it["adapter_ops"], "slot": slot, "gpu": gpu, "t": time.time(),
                           "engine_batch": {"requests": len(reqs), "wall_s": round(lat, 3), "max_num_seqs": max_seqs}}
                    sc = it["scope"]
                    if sc not in files:
                        os.makedirs(os.path.join(out_dir, sc), exist_ok=True)
                        files[sc] = open(os.path.join(out_dir, sc, f"raw.s{slot}.jsonl"), "a")
                    files[sc].write(json.dumps(rec) + "\n")
                    files[sc].flush()
                except Exception:
                    q_status.put(("error", slot, it["qid"], traceback.format_exc()[-1500:]))
                    continue
                q_status.put(("done", slot, it["qid"]))
        if not pending:
            top_up(True)
    pool.shutdown(wait=False, cancel_futures=True)
    q_status.put(("exit", slot))


def done_qids(scope_dir, rhash):
    out = set()
    if os.path.isdir(scope_dir):
        for f in os.listdir(scope_dir):
            if f.startswith("raw.") and f.endswith(".jsonl"):
                for l in open(os.path.join(scope_dir, f)):
                    try:
                        r = json.loads(l)
                    except json.JSONDecodeError:
                        continue                      # torn last line of a killed worker
                    if r.get("run_hash") == rhash:
                        out.add(r["qid"])
    return out


def generate(items, model_path, model_name, out_dir, gpus):
    ctx = mp.get_context("spawn")
    q_in, q_status = ctx.Queue(), ctx.Queue()
    bundles = {}
    for i in items:                            # rows sharing a video source go to one worker: decoded once
        bundles.setdefault((i["scope"], json.dumps(i["sources"], sort_keys=True)), []).append(i)
    for b in bundles.values():
        q_in.put(b)
    for _ in gpus:
        q_in.put(None)
    print(f"[infer] {len(items)} rows in {len(bundles)} video bundles on GPUs {gpus}", flush=True)
    procs = {}
    for slot, g in enumerate(gpus):
        p = ctx.Process(target=worker, args=(slot, g, model_path, model_name, out_dir, q_in, q_status))
        p.start()
        procs[slot] = p
    n_done, n_err, t0, exited = 0, 0, time.time(), set()
    while len(exited) < len(procs):
        try:
            msg = q_status.get(timeout=30)
        except queue.Empty:
            msg = None
        if msg:
            kind, slot = msg[0], msg[1]
            if kind == "ready":
                print(f"[infer] slot {slot} ready: {msg[2]}", flush=True)
            elif kind == "done":
                n_done += 1
                if n_done % 50 == 0 or n_done == len(items):
                    el = time.time() - t0
                    print(f"[infer] {n_done}/{len(items)} done, {el / 60:.1f} min, "
                          f"eta {el / n_done * (len(items) - n_done) / 60:.1f} min", flush=True)
            elif kind == "error":
                n_err += 1
                print(f"[infer] slot {slot} error on {msg[2]} (left for the next run): {msg[3][-400:]}", flush=True)
            elif kind == "fatal":
                print(f"[infer] slot {slot} fatal: {msg[2][-600:]}", flush=True)
                exited.add(slot)
            elif kind == "exit":
                exited.add(slot)
        for slot, p in procs.items():
            if slot not in exited and not p.is_alive():
                print(f"[infer] slot {slot} died (exit code {p.exitcode}); its unfinished rows stay pending", flush=True)
                exited.add(slot)
    for p in procs.values():
        try:
            os.killpg(p.pid, signal.SIGKILL)       # the worker's vLLM engine processes
        except ProcessLookupError:
            pass
    print(f"[infer] finished: {n_done} generated, {n_err} errors, {(time.time() - t0) / 60:.1f} min", flush=True)


# ========================================================================================================= evaluate
def load_raw(scope_dir, rhash):
    latest = {}
    for f in sorted(os.listdir(scope_dir)) if os.path.isdir(scope_dir) else []:
        if not (f.startswith("raw.") and f.endswith(".jsonl")):
            continue
        for l in open(os.path.join(scope_dir, f)):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue
            if r.get("run_hash") != rhash:
                continue
            if r["qid"] not in latest or r["t"] > latest[r["qid"]]["t"]:
                latest[r["qid"]] = r
    return latest


def score_records(scope, rows, expected, raw, work_dir):
    """Parse -> canonical input -> native per-row score (failures = 0) -> native aggregation (only when complete)."""
    import pandas as pd
    rows = {r["qid"]: r for r in rows}
    canon_rows, score_rows = [], []
    for q in expected:
        if q not in raw:
            continue
        r, g = rows[q], raw[q]
        p = parse_answer(g["raw_completion"], r["kind"], prefill=g["known_prefill"], labels=r["labels"],
                         options=option_texts(scope, r), full_ids=g.get("full_ids"))
        c = canonical(scope, r, p["value"]) if p["status"] == "ok" else None
        sc = row_score(scope, r, c) if c is not None else failed_score(scope, r)
        canon_rows.append({"qid": q, "status": p["status"], "reason": p["reason"], "payload": p["payload"],
                           "value": p["value"], "canonical": c, "truncated": g["finish_reason"] == "length",
                           "finish_reason": g["finish_reason"], "n_gen_tokens": g["n_gen_tokens"]})
        keep = {k: r.get(k) for k in set(BREAKDOWN[scope]) | {"index", "answer", "kind", "video", "candidates",
                                                               "correct_choice", "options", "question_type", "id",
                                                               "task_type", "dim", "duration", "domain", "sub_category",
                                                               "task_domain", "audio_class", "group_type",
                                                               "group_structure", "level", "second_head", "third_head",
                                                               "category", "duration_group", "question_category",
                                                               "dimensions"} if k in r}
        score_rows.append({"qid": q, **keep, **sc, "status": p["status"]})
    n = max(1, len(canon_rows))
    n_ok = sum(c["status"] == "ok" for c in canon_rows)
    summ = {"scope": scope, "n_expected": len(expected), "n_scored": len(score_rows),
            "n_pending": len(expected) - len(score_rows), "complete": len(score_rows) == len(expected),
            "parse_status": {s: sum(c["status"] == s for c in canon_rows) for s in sorted({c["status"] for c in canon_rows})},
            "invalid_answer_rate": 100 * (1 - n_ok / n),
            "truncation_rate": 100 * sum(c["truncated"] for c in canon_rows) / n,
            "mean_gen_tokens": sum(c["n_gen_tokens"] for c in canon_rows) / n, "primary": None}
    if summ["complete"]:
        df = pd.DataFrame(score_rows).sort_values("index").reset_index(drop=True)
        agg = aggregate(scope, df, work_dir)
        summ["primary"], summ["native"] = agg["primary"], jsonable(agg["native"])
    return summ, canon_rows, score_rows


def evaluate(scope, ds, rows, scope_dir, rhash):
    exp = json.load(open(os.path.join(scope_dir, "expected.json")))
    raw = load_raw(scope_dir, rhash)
    summ, canon_rows, score_rows = score_records(scope, rows, exp["qids"], raw, os.path.join(scope_dir, "native_work"))
    summ.update(run_hash=rhash, tsv_md5=exp["tsv_md5"], parser=PARSER_VERSION, scorer=SCORER_VERSION)
    for name, data in (("canonical.jsonl", canon_rows), ("scores.jsonl", score_rows)):
        with open(os.path.join(scope_dir, name), "w") as f:
            for c in data:
                f.write(json.dumps(jsonable(c), default=str) + "\n")
    json.dump(jsonable(summ), open(os.path.join(scope_dir, "summary.json"), "w"), indent=1, default=str)
    return summ


# ============================================================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="full HF checkpoint directory (or hub id) of a Qwen3-VL model")
    ap.add_argument("--name", default=None, help="output folder name (default: basename of --model)")
    ap.add_argument("--data", nargs="*", default=None, help=f"benchmarks (default: the paper's 10): {' '.join(ORDER)}")
    ap.add_argument("--gpus", default="0", help="comma-separated GPU ids, one engine per GPU")
    ap.add_argument("--out", default="runs_vlmcot_p1")
    ap.add_argument("--smoke", action="store_true", help="first row of every prompt / scorer path only")
    ap.add_argument("--limit", type=int, default=None, help="debug: first N rows per benchmark")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--dry-run", type=int, default=0, metavar="N",
                    help="no GPU: build prompts and decode frames of N rows per benchmark into dryrun.jsonl")
    args = ap.parse_args()
    os.environ.setdefault("DECORD_EOF_RETRY_MAX", "65536")
    scopes = args.data or ORDER
    for s in scopes:
        if s not in SCOPES:
            ap.error(f"unknown benchmark {s}; choose from {ORDER}")
    name = args.name or osp.basename(osp.normpath(args.model))
    run_dir = osp.join(args.out, PROTOCOL + ("_smoke" if args.smoke else "") + ("_debug" if args.limit else ""), name)
    os.makedirs(run_dir, exist_ok=True)
    ver = versions()
    for k, v in REFERENCE_VERSIONS.items():
        if ver.get(k) != v:
            print(f"[warn] {k} = {ver.get(k)} (the reference used {v}): results may not be comparable", flush=True)
    json.dump({"settings": settings_dict(), "versions": ver, "model": osp.realpath(args.model) if osp.exists(args.model)
               else args.model}, open(osp.join(run_dir, "settings.json"), "w"), indent=1)
    print(f"[p1] a. {N_FRAMES} frames uniform (fps={FPS})  b. max_pixels/frame={MAX_PIXELS_PER_FRAME} "
          f"total_pixels={TOTAL_PIXELS}  c. {SAMPLING}  d. CoT: {COT!r}", flush=True)
    block_judges()

    prepared = {}
    for sc in scopes:
        ds = build_dataset(sc)
        md5 = tsv_md5(ds)
        rows = dataset_rows(sc, ds)
        ref_n, ref_md5 = REFERENCE_TSV[sc]
        if (len(rows), md5) != (ref_n, ref_md5):
            print(f"[warn] {sc}: {len(rows)} rows, TSV md5 {md5}; the reference had {ref_n} rows, md5 {ref_md5}", flush=True)
        if args.smoke:
            rows = smoke_rows(sc, rows)
        if args.limit:
            rows = rows[: args.limit]
        prepared[sc] = (ds, rows, md5, run_hash(args.model, sc, md5))

    if args.dry_run:
        from transformers import AutoProcessor
        proc = AutoProcessor.from_pretrained(args.model)
        with open(osp.join(run_dir, "dryrun.jsonl"), "w") as f:
            for sc, (ds, rows, md5, rh) in prepared.items():
                for it in build_items(sc, ds, rows[: args.dry_run]):
                    prompt = proc.apply_chat_template(render_content(it["message"]), tokenize=False,
                                                      add_generation_prompt=True)
                    _, recs = _decode_job(it["sources"])
                    irecs = [load_image(p)[1] for p in it["images"]]
                    f.write(json.dumps({"qid": it["qid"], "prompt_text": prompt, "frames": recs, "image": irecs}) + "\n")
                print(f"[dry-run] {sc}: {min(len(rows), args.dry_run)} rows", flush=True)
        print(f"[dry-run] wrote {osp.join(run_dir, 'dryrun.jsonl')}")
        return

    if not args.eval_only:
        items = []
        for sc, (ds, rows, md5, rh) in prepared.items():
            sd = osp.join(run_dir, sc)
            os.makedirs(sd, exist_ok=True)
            json.dump({"scope": sc, "run_hash": rh, "tsv_md5": md5, "qids": [r["qid"] for r in rows]},
                      open(osp.join(sd, "expected.json"), "w"))
            done = done_qids(sd, rh)
            todo = [r for r in rows if r["qid"] not in done]
            its = build_items(sc, ds, todo)
            for i in its:
                i["run_hash"] = rh
            print(f"[infer] {sc}: {len(rows)} rows, {len(done)} done, {len(its)} to run (run_hash {rh})", flush=True)
            items += its
        if items:
            generate(items, args.model, name, run_dir, [int(g) for g in args.gpus.split(",")])

    results = {}
    for sc, (ds, rows, md5, rh) in prepared.items():
        sd = osp.join(run_dir, sc)
        if not osp.exists(osp.join(sd, "expected.json")):
            print(f"[eval] {sc}: nothing generated yet", flush=True)
            continue
        s = evaluate(sc, ds, rows, sd, rh)
        results[sc] = s
        print(f"[eval] {sc}: complete={s['complete']} scored {s['n_scored']}/{s['n_expected']} "
              f"invalid {s['invalid_answer_rate']:.1f}% trunc {s['truncation_rate']:.1f}% "
              f"primary {json.dumps(s['primary']) if s['primary'] else '- (incomplete: rerun to resume)'}", flush=True)
    print(f"[eval] judge construction attempts: {len(JUDGE_CALLS)}")
    json.dump(jsonable({sc: {"complete": s["complete"], "primary": s["primary"], "invalid_answer_rate": s["invalid_answer_rate"],
                             "truncation_rate": s["truncation_rate"], "mean_gen_tokens": s["mean_gen_tokens"]}
                        for sc, s in results.items()}), open(osp.join(run_dir, "results.json"), "w"), indent=1)
    print("\n" + f"{'benchmark':18s} {'primary':>8s}  metric")
    for sc, s in results.items():
        if s["primary"]:
            k, v = next(iter(s["primary"].items()))
            print(f"{sc:18s} {v:8.2f}  {k}")
        else:
            print(f"{sc:18s} {'-':>8s}  incomplete ({s['n_scored']}/{s['n_expected']})")


if __name__ == "__main__":
    main()
