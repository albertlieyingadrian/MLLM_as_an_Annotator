"""The student (the whole LLM of Qwen3-VL, trained with DeepSpeed ZeRO-2), the local self-teacher (a frozen copy of the
initial model), and the cache of the frozen vision tower they share."""
import torch

GAS = 10 ** 6                                   # accumulation boundaries are set by the trainer


def build_student(cfg, device):
    """Vision tower and projector frozen; the language model (embeddings and lm_head included) trained."""
    from transformers import Qwen3VLForConditionalGeneration
    m = cfg["model"]
    student = Qwen3VLForConditionalGeneration.from_pretrained(
        m["path"], revision=m["revision"], torch_dtype=getattr(torch, m["dtype"]),
        attn_implementation=m["attn_implementation"]).to(device)
    student.requires_grad_(False)
    student.model.language_model.requires_grad_(True)
    if student.lm_head.weight is not student.model.language_model.embed_tokens.weight:
        student.lm_head.requires_grad_(True)            # untied lm_head (Qwen3-VL-8B)
    if cfg["train"]["gradient_checkpointing"]:
        student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    student.config.use_cache = False
    return student


def build_self_teacher(cfg, device, student):
    """The self-teacher on the student's GPU: a frozen copy of the initial model sharing the student's vision tower and
    projector."""
    from transformers import Qwen3VLForConditionalGeneration
    m = cfg["model"]
    self_teacher = Qwen3VLForConditionalGeneration.from_pretrained(
        m["path"], revision=m["revision"], torch_dtype=getattr(torch, m["dtype"]),
        attn_implementation=m["attn_implementation"])
    self_teacher.model.visual = student.model.visual
    self_teacher.to(device).requires_grad_(False)
    return self_teacher.eval()


def deepspeed_engine(student, cfg, world):
    """ZeRO-2 (fp32 master weights, optimizer states and gradients partitioned over the ranks), bf16, gradient clipping
    and a linear LR decay to train.lr_student x train.lr_student_floor at train.steps. Every micro-step is one
    engine.backward with scale_wrt_gas=False; the trainer marks the last one of a step as the accumulation boundary."""
    import deepspeed
    t = cfg["train"]
    params = [p for p in student.parameters() if p.requires_grad]
    eight = t.get("optimizer", "adamw") == "adamw8bit"
    if eight:
        # 8-bit AdamW states, except for the embeddings and the lm_head (their own group, kept at 32 bits)
        import bitsandbytes as bnb
        emb = {id(p) for mod in (student.model.language_model.embed_tokens, student.lm_head) for p in mod.parameters()}
        groups = [{"params": [p for p in params if id(p) in emb]}, {"params": [p for p in params if id(p) not in emb]}]
        opt = bnb.optim.AdamW8bit(groups, lr=t["lr_student"], betas=(0.9, 0.999), eps=1e-8,
                                  weight_decay=t["weight_decay"])
    else:
        opt = torch.optim.AdamW(params, lr=t["lr_student"], betas=(0.9, 0.999), eps=1e-8,
                                weight_decay=t["weight_decay"])
    n, floor = max(1, t["steps"]), t["lr_student_floor"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1 - (1 - floor) * min(s, n) / n)
    ds = {"train_micro_batch_size_per_gpu": 1, "gradient_accumulation_steps": GAS, "train_batch_size": GAS * world,
          "gradient_clipping": t["max_grad_norm"]["student"], "bf16": {"enabled": cfg["model"]["dtype"] == "bfloat16"},
          "zero_optimization": {"stage": 2, "overlap_comm": t.get("zero_overlap_comm", True),
                                "contiguous_gradients": True, "reduce_bucket_size": 2e8, "allgather_bucket_size": 2e8},
          "zero_allow_untested_optimizer": True, "steps_per_print": 10 ** 9, "wall_clock_breakdown": False}
    engine, _, _, sched = deepspeed.initialize(model=student, optimizer=opt, lr_scheduler=sched, config=ds)
    if eight:
        manager = bnb.optim.GlobalOptimManager.get_instance()
        manager.override_config(engine.optimizer.optimizer.param_groups[0]["params"], "optim_bits", 32)
    return engine


class VisualCache:
    """Wraps the forward of the shared vision tower so that each video clip is encoded once per visit. Set .clip_keys
    before a forward: one key per video in the batch, or a single key for all of them."""

    def __init__(self, visual):
        self.visual, self.inner = visual, visual.forward
        self.store, self.clip_keys = {}, None
        visual.forward = self.forward

    def clear(self):
        self.store.clear()

    def forward(self, pixel_values, grid_thw, **kw):
        n = grid_thw.shape[0]
        keys = self.clip_keys * n if len(self.clip_keys) == 1 else self.clip_keys
        assert len(keys) == n, (len(keys), n)
        rows = grid_thw.prod(-1).tolist()
        merge = self.visual.spatial_merge_size ** 2
        embeds, deep, start = [], [], 0
        for k, g, r in zip(keys, grid_thw, rows):
            if k not in self.store:
                with torch.no_grad():
                    e, d = self.inner(pixel_values[start:start + r], grid_thw=g[None], **kw)
                self.store[k] = (e.detach(), [x.detach() for x in d])
            e, d = self.store[k]
            assert e.shape[0] == r // merge
            embeds.append(e)
            deep.append(d)
            start += r
        return torch.cat(embeds), [torch.cat([x[i] for x in deep]) for i in range(len(deep[0]))]
