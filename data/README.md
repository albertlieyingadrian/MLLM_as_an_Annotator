# Training videos

`videos.jsonl` lists the 9,312 training videos (train splits only, deduplicated, without videos that appear in the
evaluation benchmarks), with paths relative to the repository root. Only the video files are used; no question, answer or
other annotation is read. `bash scripts/download_data.sh` downloads them and checks every file.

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
