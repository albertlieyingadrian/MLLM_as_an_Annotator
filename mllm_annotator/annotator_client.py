"""The trainer's connection to the annotator workers (annotator_worker.py). Student rank r talks to the worker that
serves it, on port annotator_model.port_base + r; requests are Python objects and tensors travel as raw bytes."""
import time
from multiprocessing.connection import Client

AUTH = b"mllm-annotator"


class AnnotatorClient:
    def __init__(self, port, timeout=3600):
        """The worker loads its model before it listens: keep retrying for up to `timeout` seconds."""
        t0 = time.time()
        while True:
            try:
                self.conn = Client(("127.0.0.1", port), authkey=AUTH)
                return
            except OSError:
                if time.time() - t0 > timeout:
                    raise
                time.sleep(10)

    def call(self, op, **kw):
        self.conn.send(dict(kw, op=op))
        out = self.conn.recv()
        if isinstance(out, dict) and out.get("error"):
            raise RuntimeError(f"annotator worker failed on '{op}':\n{out['error']}")
        return out

    def current_step(self):
        """The step the worker resumed from."""
        return self.call("current_step")["step"]

    def generate(self, key, frames, meta, prompt, n, seed, sampling):
        """n candidate annotations for one video (frames: uint8 [T, C, H, W]), as [{"ids", "text"}]. The worker keeps
        the prompt's encoding under `key` for grpo() in the same step."""
        f = frames.contiguous()
        return self.call("generate", key=key, frames=f.numpy().tobytes(), shape=list(f.shape), meta=meta, prompt=prompt,
                         n=n, seed=seed, sampling=sampling)["outs"]

    def grpo(self, key, ids, advantages, n_groups, kl_coef, clip_eps):
        """The GRPO backward of one group of candidates; gradients accumulate until step(). Returns the candidates'
        KLs."""
        return self.call("grpo", key=key, ids=ids, advantages=advantages, n_groups=n_groups, kl_coef=kl_coef,
                         clip_eps=clip_eps)["kl"]

    def step(self, max_grad_norm):
        """All-reduce over the workers, gradient clipping, one AdamW step. Returns {"grad_norm", "lr"}."""
        return self.call("step", max_grad_norm=max_grad_norm)

    def save(self, step):
        return self.call("save", step=step)

    def close(self):
        try:
            self.conn.send({"op": "bye"})
        except OSError:
            pass
        self.conn.close()
