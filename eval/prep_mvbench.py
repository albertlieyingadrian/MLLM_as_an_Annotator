"""MVBench for eval_p1.py. The dataset's main branch does not ship the 200 NTU RGB+D clips of the Fine-grained Pose task
(VLMEvalKit then drops those rows), so video/nturgbd/<name>.avi is linked to the converted clips of the dataset's `video`
branch (nturgbd_convert/<name>.mp4, 184 MB). Then VLMEvalKit builds its MVBench TSV, which must have the 4,000 rows of the
reference. Rerunning only checks.
  .venv-eval/bin/python -I eval/prep_mvbench.py"""
import importlib.util
import json
import os
import os.path as osp

import huggingface_hub
from huggingface_hub import snapshot_download

REPO = "OpenGVLab/MVBench"
main = snapshot_download(REPO, repo_type="dataset", revision="main")
video = snapshot_download(REPO, repo_type="dataset", revision="video", allow_patterns=["nturgbd_convert/*"])
need = sorted({d["video"] for d in json.load(open(f"{main}/json/fine_grained_pose.json"))})
os.makedirs(f"{main}/video/nturgbd", exist_ok=True)
made = 0
for name in need:
    src, dst = f"{video}/nturgbd_convert/{name[:-4]}.mp4", f"{main}/video/nturgbd/{name}"
    assert name.endswith(".avi") and osp.exists(src), src
    if not osp.lexists(dst):
        os.symlink(src, dst)
        made += 1
print(f"NTU RGB+D clips: {made} linked now, {len(need)} needed")

huggingface_hub.login = lambda *a, **k: None    # VLMEvalKit's MVBench logs in with $HUGGINGFACE_TOKEN; the cached login is used
spec = importlib.util.spec_from_file_location("eval_p1", osp.join(osp.dirname(osp.abspath(__file__)), "eval_p1.py"))
p1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p1)
ds = p1.build_dataset("MVBench")
rows, md5 = p1.dataset_rows("MVBench", ds), p1.tsv_md5(ds)
assert (len(rows), md5) == p1.REFERENCE_TSV["MVBench"], f"MVBench: {len(rows)} rows, TSV md5 {md5}"
print(f"MVBench ready: {len(rows)} rows, TSV md5 {md5}")
