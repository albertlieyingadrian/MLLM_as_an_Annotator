# MLLM-as-an-Annotator:<br>Online Video Annotation for On-Policy Self Distillation


<div align="center">
  Jiwook&nbsp;Kim<sup>1&dagger;</sup> &ensp; <b>&middot;</b> &ensp;
  Jinwoo&nbsp;Lee<sup>1&dagger;</sup> &ensp; <b>&middot;</b> &ensp;
  Byunghyun&nbsp;Jeon<sup>2</sup> &ensp; <b>&middot;</b> &ensp;
  Hyunjung&nbsp;Shim<sup>1</sup> <br>
  <sup>1</sup>KAIST AI &emsp; <sup>2</sup>KyungHee University <br>
  <sup>&dagger;</sup>Equal Contribution &emsp; <br>
</div>
<br/>

<p align="center">
  <a href="https://arxiv.org/abs/2611.40814"><img src="https://img.shields.io/badge/arXiv%20paper-2611.40814-b31b1b.svg"></a>
  <a href="https://tom919654.github.io/MLLM_as_an_Annotator/"><img src="https://img.shields.io/badge/Project-Page-6E56CF.svg"></a>
</p>

This repository is the official PyTorch code of the paper [MLLM-as-an-Annotator: Online Video Annotation for On-Policy Self Distillation](https://arxiv.org/abs/2611.40814).

<p align="center">
  <a href="https://tom919654.github.io/MLLM_as_an_Annotator/"><img src="assets/demo.gif" width="100%"></a>
</p>
<p align="center">▶ Full demo video on the <a href="https://tom919654.github.io/MLLM_as_an_Annotator/">project page</a></p>

## News & Updates
  - [ ] 🤗 The Qwen3-VL-8B checkpoint will be released.
  - [x] **[2026/12/01]** 📝 Our paper is available on [arXiv](https://arxiv.org/abs/2611.40814).
  - [x] **[2026/11/30]** 🤗 The Qwen3-VL-4B checkpoint is released on [Hugging Face](https://huggingface.co/tom919/MLLM-as-an-Annotator-Qwen3-VL-4B).
  - [x] **[2026/11/26]** 🧑‍💻 Our code is released!

## MLLM-as-an-Annotator

<p align="center">
  <img src="assets/overview.png" width="100%">
</p>

On-policy self-distillation (OPSD) needs privileged information for the self-teacher, which on video comes from human
annotations. MLLM-as-an-Annotator removes them: at every training step, an MLLM annotator (the base model with LoRA)
writes a question, a pseudo-answer and privileged information for each raw video. The student and the annotator form a
closed loop:
  - **Teacher-Answer gate.** An annotation is retained only if the frozen self-teacher, given the privileged
    information, reproduces the pseudo-answer in all of its 4 answers.
  - **Direction from the pseudo-answer.** Each of the 8 student rollouts is encouraged if it matches the pseudo-answer
    and penalized otherwise. The self-teacher only sets the magnitude of each token, which is updated only when the two
    agree.
  - **Online annotator.** The annotator is trained with GRPO on the learnability reward `4r(1 - r)`, where `r` is the
    share of the student's rollouts that match the pseudo-answer, so it keeps asking questions the current student
    answers correctly only some of the time.

## Checkpoints

| Student | Base model | Checkpoint |
|:--|:--|:--|
| Qwen3-VL-4B | [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | [🤗 tom919/MLLM-as-an-Annotator-Qwen3-VL-4B](https://huggingface.co/tom919/MLLM-as-an-Annotator-Qwen3-VL-4B) |
| Qwen3-VL-8B | [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | coming soon |

The checkpoint loads like Qwen3-VL-4B-Instruct with 🤗 Transformers (`transformers>=4.57`):

```python
from transformers import AutoModelForImageTextToText, AutoProcessor

model_id = "tom919/MLLM-as-an-Annotator-Qwen3-VL-4B"
model = AutoModelForImageTextToText.from_pretrained(model_id, dtype="auto", device_map="auto")
processor = AutoProcessor.from_pretrained(model_id)
messages = [{"role": "user", "content": [
    {"type": "video", "video": "video.mp4"},
    {"type": "text", "text": "Describe this video."}]}]
inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                       return_dict=True, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=512)
print(processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0])
```

To evaluate it on the 10 benchmarks ([3. Evaluation](#3-evaluation)), download it and pass the directory to `scripts/eval.sh`:
```bash
.venv-eval/bin/hf download tom919/MLLM-as-an-Annotator-Qwen3-VL-4B --local-dir checkpoints/qwen3vl_4b
LMUData=/path/to/LMUData GPUS=0,1,2,3 bash scripts/eval.sh checkpoints/qwen3vl_4b qwen3vl_4b_release
```

## 1. Environment setting and Dataset Preparation

### Code Download

```bash
git clone https://github.com/kaist-cvml/MLLM_as_an_Annotator.git
cd MLLM_as_an_Annotator
```

### Environment

```bash
bash setup_env.sh                  # .venv (student), .venv-worker (MLLM annotator), .venv-eval (evaluation, VLMEvalKit)
bash scripts/download_models.sh    # Qwen3-VL-4B / 8B-Instruct
```

The environments are created with [uv](https://docs.astral.sh/uv/) and pinned to the versions we used. Keep DeepSpeed at
0.16.9: 0.17 and 0.18 apply only the last micro-step's gradient under ZeRO-2 gradient accumulation.

### Dataset Download

Training reads raw videos only, from the training splits of STAR (Charades videos), NExT-QA, Perception Test and
Video-Holmes; no question, answer or other annotation is used. `data/videos.jsonl` lists the 9,312 videos (deduplicated,
without videos that appear in the evaluation benchmarks).

```bash
bash scripts/download_data.sh      # all four sources, or name them: charades nextqa perception_test video_holmes
```

The script downloads the official archives (73 GB, resumable) to `data/downloads/`, extracts the listed videos (53 GB) and
checks the size and fingerprint of every file. If you already have the videos, link them (e.g.
`ln -s /path/to/NExTVideo data/nextqa`) and run the script to check them. If Google Drive refuses the NExT-QA archive,
download `NExTVideo.zip` from [NExT-QA](https://github.com/doc-doc/NExT-QA) and save it as `data/downloads/nextqa.zip`.

After the download, `data/` looks like this:
```
data/
├── videos.jsonl             the 9,312 training videos: source, path, size, fingerprint
├── schedule.jsonl           the videos of each step and student GPU (4 student GPUs)
├── schedule_3ranks.jsonl    the same videos in the same order (3 student GPUs)
├── charades/videos/         3,027 Charades videos (480p) of the STAR train split
├── nextqa/                  3,869 NExT-QA train videos, in the folders of NExTVideo
├── perception_test/         2,184 Perception Test train videos
├── video_holmes/videos/
│   └── videos_cropped/      232 Video-Holmes train films
└── downloads/               the official archives (73 GB)
```

## 2. Training

We trained on NVIDIA RTX A6000 GPUs (48 GB) for 50 steps with 16 videos per step.

1. Qwen3-VL-4B: the student on GPUs 0-3 and the MLLM annotator on GPU 4 (about 13 h)
```bash
  bash scripts/train_4b.sh
```
   With 4 GPUs: the student on GPUs 0-2 and the MLLM annotator on GPU 3, on the same videos in the same order (about 15 h)
```bash
  bash scripts/train_4b_4gpu.sh
```

2. Qwen3-VL-8B: the student on GPUs 0-3 with 8-bit AdamW and two MLLM annotator workers on GPUs 4-7 (2 GPUs each),
   which also serve the frozen self-teacher (about 17 h)
```bash
  bash scripts/train_8b.sh
```

Other GPU ids can be set with `STUDENT_GPUS` and `ANNOTATOR_GPUS`, e.g.
`STUDENT_GPUS=0,1,2,3 ANNOTATOR_GPUS=4 bash scripts/train_4b.sh`. The run directory (e.g. `runs/qwen3vl_4b`) holds the
student in Hugging Face format (`ckpt/step_{10,20,30,40,50}_hf`), the MLLM annotator's LoRA (`ckpt/annotator/`) and the
logs. Rerunning the same command resumes from the last checkpoint.

## 3. Evaluation

`scripts/eval.sh` evaluates a student checkpoint on the 10 benchmarks of the paper, with one vLLM engine per GPU:
```bash
  LMUData=/path/to/LMUData GPUS=0,1,2,3 bash scripts/eval.sh runs/qwen3vl_4b/ckpt/step_50_hf qwen3vl_4b_s50
```

Benchmarks: Video-MME, Video-MME-v2, MVBench, MLVU, LongVideoBench, TempCompass, VSI-Bench, Video-Holmes, WorldSense and
Q-Bench-Video (the multiple-choice subsets of MLVU, TempCompass and Q-Bench-Video; WorldSense without audio). Every model
gets 32 uniformly sampled frames, the same prompt and rule-based answer matching without a judge model (temperature 0.7,
top-p 0.8, top-k 20, presence penalty 1.5).

On the first run, VLMEvalKit downloads the benchmarks into `$HF_HOME` (about 0.7 TB). MLVU and LongVideoBench are gated:
log in with `.venv-eval/bin/hf auth login` and accept their terms on Hugging Face first. Results are written to
`results/p1/<name>/`; the `summary_ci.json` of each benchmark holds the score with the case of the answer letter ignored.

## Code Structure

```
MLLM_as_an_Annotator/
├── mllm_annotator/
│   ├── train.py              training loop: annotation -> gate -> student and annotator updates
│   ├── annotator_worker.py   the MLLM annotator: sampling (Eq. 1) and GRPO update (Eq. 8)
│   ├── annotator_client.py   the trainer's connection to the annotator workers
│   ├── self_teacher.py       the frozen self-teacher: gate answers (Eq. 2), log-probs (Eq. 4)
│   ├── losses.py             L_dist under the joint condition (Eq. 5-6) and L_rep
│   ├── annotation.py         text -> question, options, pseudo-answer, privileged information
│   ├── prompts.py            prompts of the MLLM annotator, the student and the self-teacher
│   ├── models.py             student (ZeRO-2), local self-teacher, shared vision-tower cache
│   ├── generation.py         batched generation and token log-probabilities
│   ├── answers.py            response -> answer in <answer> tags
│   ├── video.py              video file -> sampled frames
│   └── config.py             YAML config and --set overrides
├── scripts/                  one entry point per stage: models, data, training, evaluation
├── configs/                  one per setting: prompts and hyperparameters
├── eval/                     evaluation on the 10 benchmarks with VLMEvalKit
├── data/                     the training video list and the per-step schedules
└── requirements/             pinned versions of the three environments
```

## Acknowledgement

The evaluation uses the datasets, prompts and scorers of VLMEvalKit, and the training videos come from STAR (Charades),
NExT-QA, Perception Test and Video-Holmes. We sincerely appreciate the following works:
  - [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL)
  - [VLMEvalKit](https://github.com/open-compass/VLMEvalKit)
  - [DeepSpeed](https://github.com/deepspeedai/DeepSpeed)
  - [PEFT](https://github.com/huggingface/peft)

## Citation

```bibtex
@misc{kim2026mllmannotator,
      title={MLLM-as-an-Annotator: Online Video Annotation for On-Policy Self Distillation},
      author={Jiwook Kim and Jinwoo Lee and Byunghyun Jeon and Hyunjung Shim},
      year={2026},
      eprint={2611.40814},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.40814},
}
```
