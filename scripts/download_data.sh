#!/usr/bin/env bash
# Downloads the official video archive of each training source (resumable) into DOWNLOADS, extracts only the videos listed
# in data/videos.jsonl to their paths, and checks every file against its listed size and fingerprint. A source whose
# videos are all in place is not downloaded, and a complete archive is not downloaded again.
#   bash scripts/download_data.sh [charades] [nextqa] [perception_test] [video_holmes]      (default: all four)
#   DOWNLOADS=/path/to/archives bash scripts/download_data.sh                                (default: data/downloads)
# Archives: 73 GB in total; the extracted videos take 53 GB. DOWNLOADS can be deleted once the check passes.
set -euo pipefail
cd "$(dirname "$0")/.."
DOWNLOADS="${DOWNLOADS:-data/downloads}"
PY=.venv/bin/python
[ -x "$PY" ] || PY=python3
targets=("$@")
[ ${#targets[@]} -eq 0 ] && targets=(charades nextqa perception_test video_holmes)
for s in "${targets[@]}"; do
  case "$s" in
    charades)         size=16339546533   # Charades v1 480p (STAR uses its videos)
                      url=https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/Charades_v1_480.zip ;;
    nextqa)           size=24253160380   # NExTVideo.zip, the Google Drive file linked from github.com/doc-doc/NExT-QA
                      url="https://drive.usercontent.google.com/download?id=1jTcRCrVHS66ckOUfWRb-rXdzJ52XAWQH&export=download&confirm=t" ;;
    perception_test)  size=28404087974   # github.com/google-deepmind/perception_test, train videos
                      url=https://storage.googleapis.com/dm-perception-test/zip_data/train_videos.zip ;;
    video_holmes)     size=4278617823    # TencentARC/Video-Holmes at the revision the training list was built from
                      url=https://huggingface.co/datasets/TencentARC/Video-Holmes/resolve/02fcfc696a7e101bb0e3b8d620280bda717db3d0/videos.zip ;;
    *) echo "unknown source $s (charades | nextqa | perception_test | video_holmes)" >&2; exit 1 ;;
  esac
  if "$PY" scripts/extract_videos.py present "$s"; then
    echo "$s: all listed videos in place"
    continue
  fi
  zip="$DOWNLOADS/$s.zip"
  mkdir -p "$DOWNLOADS"
  if [ "$(stat -L -c %s "$zip" 2>/dev/null || echo 0)" -ne "$size" ]; then
    echo "$s: downloading $zip ($(( size / 1000000000 )) GB)"
    curl -fL --retry 10 --retry-delay 5 -C - -o "$zip" "$url"
  fi
  [ "$(stat -L -c %s "$zip")" -eq "$size" ] || { echo "$s: $zip is not $size bytes; delete it and rerun" >&2; exit 1; }
  "$PY" scripts/extract_videos.py extract "$s" "$zip"
done
"$PY" scripts/extract_videos.py verify "${targets[@]}"
