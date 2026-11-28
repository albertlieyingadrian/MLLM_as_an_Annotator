"""The self-teacher: the frozen initial model, given the privileged information. It answers the questions for the
Teacher-Answer gate and scores the student's rollouts token by token. It runs on the student's GPU (LocalSelfTeacher,
self_teacher.remote: false) or on the annotator workers as their base model with the LoRA off (RemoteSelfTeacher,
self_teacher.remote: true). Both take the student's encoding of a self-teacher prompt.
"""
import torch

from .generation import completion_logits, generate_in_chunks, select_row, token_logps


class LocalSelfTeacher:
    def __init__(self, model, visual_cache, device, eos_ids, pad_id, max_rows):
        self.model, self.visual_cache, self.device = model, visual_cache, device
        self.eos_ids, self.pad_id, self.max_rows = eos_ids, pad_id, max_rows

    def answer(self, enc, clip_key, pixel_key, n, seed, sampling):
        """n sampled answers to each row of enc, row after row, as token ids. Sampled with torch's global random
        generator, which the caller seeds with `seed`."""
        rows = enc["input_ids"].shape[0]
        return generate_in_chunks(self.model, self.visual_cache, [clip_key] * (rows * n), enc, self.device, sampling, n,
                                  self.eos_ids, self.pad_id, self.max_rows)

    def logps(self, enc, clip_key, pixel_key, completion):
        """log pi_T of every completion token [L] (fp32)."""
        self.visual_cache.clip_keys = [clip_key]
        with torch.no_grad():
            return token_logps(completion_logits(self.model, enc, completion, self.device), completion, self.device)


class RemoteSelfTeacher:
    """The annotator worker receives the token ids and video grid of each request, and the pixel values once per video
    and step (under pixel_key)."""

    def __init__(self, annotator, device):
        self.annotator, self.device = annotator, device

    def _call(self, op, enc, pixel_key, **kw):
        request = dict(pix_key=pixel_key, ids=enc["input_ids"][0].tolist(), grid=enc["video_grid_thw"].tolist(), **kw)
        out = self.annotator.call(op, pix=None, **request)
        if out.get("need_pix"):
            p = enc["pixel_values_videos"].to(torch.bfloat16).contiguous()
            out = self.annotator.call(op, pix=p.view(torch.int16).numpy().tobytes(), pix_shape=list(p.shape), **request)
        return out

    def answer(self, enc, clip_key, pixel_key, n, seed, sampling):
        """n sampled answers to each row of enc, row after row, as token ids; row i is sampled with seed + i."""
        return [ids for i in range(enc["input_ids"].shape[0])
                for ids in self._call("self_teacher_generate", select_row(enc, i), pixel_key, n=n, seed=seed + i,
                                      sampling=sampling)["outs"]]

    def logps(self, enc, clip_key, pixel_key, completion):
        """log pi_T of every completion token [L] (fp32)."""
        out = self._call("self_teacher_logps", enc, pixel_key, completion=list(completion))
        return torch.frombuffer(bytearray(out["logp"]), dtype=torch.float32).to(self.device)
