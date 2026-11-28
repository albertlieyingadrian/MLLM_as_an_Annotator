"""The training videos of data/videos.jsonl: extraction from a source's official archive, and checks of the files against
the listed size and fingerprint (sha256 of the size and of the first and last MiB). Standard library only.
  python scripts/extract_videos.py present SOURCE             exit 0 if every listed video of SOURCE has its listed size
  python scripts/extract_videos.py extract SOURCE ARCHIVE     extracts the listed videos that are not in place yet
  python scripts/extract_videos.py verify [SOURCE ...]        per source: ok / missing / mismatched (exit 1 unless all ok)
"""
import hashlib
import json
import os
import shutil
import sys
import zipfile

SOURCES = {  # source: (its directory in videos.jsonl paths, the same directory inside the archive)
    "charades": ("data/charades/videos/", "Charades_v1_480/"),
    "nextqa": ("data/nextqa/", "NExTVideo/"),
    "perception_test": ("data/perception_test/", "videos/"),
    "video_holmes": ("data/video_holmes/videos/", ""),
}


def listed(source):
    rows = [json.loads(line) for line in open("data/videos.jsonl")]
    return [r for r in rows if r["source"] == source]


def fingerprint(path, size):
    h = hashlib.sha256(str(size).encode())
    with open(path, "rb") as f:
        h.update(f.read(1 << 20))
        f.seek(max(0, size - (1 << 20)))
        h.update(f.read(1 << 20))
    return h.hexdigest()[:16]


def in_place(r):
    return os.path.isfile(r["path"]) and os.path.getsize(r["path"]) == r["bytes"]


def extract(source, archive):
    root, inner = SOURCES[source]
    rows = listed(source)
    todo = [r for r in rows if not in_place(r)]
    with zipfile.ZipFile(archive) as z:
        names = set(z.namelist())
        missing = [r["path"] for r in todo if inner + r["path"][len(root):] not in names]
        if missing:
            sys.exit(f"{source}: {len(missing)} listed videos are not in {archive}, e.g. {missing[:3]}")
        for i, r in enumerate(todo, 1):
            os.makedirs(os.path.dirname(r["path"]), exist_ok=True)
            part = r["path"] + ".part"
            with z.open(inner + r["path"][len(root):]) as src, open(part, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            os.replace(part, r["path"])
            if i % 500 == 0:
                print(f"{source}: {i} / {len(todo)} extracted", flush=True)
    print(f"{source}: extracted {len(todo)} videos ({len(rows) - len(todo)} of {len(rows)} were in place)")


def verify(sources):
    bad = 0
    for s in sources:
        n = {"ok": 0, "missing": 0, "mismatched": 0}
        first = []
        for r in listed(s):
            if not os.path.isfile(r["path"]):
                k = "missing"
            else:
                size = os.path.getsize(r["path"])
                k = "ok" if size == r["bytes"] and fingerprint(r["path"], size) == r["fingerprint"] else "mismatched"
            n[k] += 1
            if k != "ok" and len(first) < 3:
                first.append(r["path"])
        bad += n["missing"] + n["mismatched"]
        print(f"{s}: {n['ok']} ok, {n['missing']} missing, {n['mismatched']} mismatched" + (f", e.g. {first}" if first else ""))
    return bad


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    for s in args[:1] if cmd != "verify" else args:
        if s not in SOURCES:
            sys.exit(f"unknown source {s} ({' | '.join(SOURCES)})")
    if cmd == "present":
        sys.exit(0 if all(in_place(r) for r in listed(args[0])) else 1)
    elif cmd == "extract":
        extract(args[0], args[1])
    elif cmd == "verify":
        sys.exit(1 if verify(args or list(SOURCES)) else 0)
    else:
        sys.exit(f"unknown command {cmd} (present | extract | verify)")
