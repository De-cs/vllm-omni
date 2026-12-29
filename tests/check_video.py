"""Use the pinned Omni accuracy helpers to test lossless A/B agreement on encoded streams."""
from pathlib import Path
import sys

from helpers import (
    assert_video_metadata, assert_video_similarity_metrics, parse_psnr_score, parse_ssim_score,
    probe_video, run_ffmpeg_similarity,
)

baseline, candidate = map(Path, sys.argv[1:3])
for clip in (baseline, candidate):
    assert_video_metadata(probe_video(clip), width=768, height=1376, fps=24, frame_count=241)
ssim = run_ffmpeg_similarity("ssim", candidate, baseline)
psnr = run_ffmpeg_similarity("psnr", candidate, baseline)
print(ssim.splitlines()[-1], psnr.splitlines()[-1], sep="\n")
assert_video_similarity_metrics(
    label="TP4 Pro Avatar (both offline, candidate vs base)",
    online_path=candidate,
    offline_path=baseline,
    ssim_threshold=1.0,
    psnr_threshold=float("inf"),
    ssim_score=parse_ssim_score(ssim),
    psnr_score=float("inf") if "average:inf" in psnr.split() else parse_psnr_score(psnr),
)
print("PASS")
