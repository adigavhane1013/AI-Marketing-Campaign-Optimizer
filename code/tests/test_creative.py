"""Tests for the Creative Analysis Engine (code/tools/creative.py)."""

from pathlib import Path
import sys

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from tools.creative import (  # noqa: E402
    analyze_video_asset,
    build_creative_recommendations,
    extract_video_frames,
    get_video_metadata,
)
from tools.evidence import DATASET_DIR  # noqa: E402
from utils.cache import PersistentCache  # noqa: E402


class _MockVisionLLM:
    vision_model = "qwen/qwen3.8-27b"

    def __init__(self) -> None:
        self.calls = 0

    def chat_vision(self, prompt: str, images_bytes: list) -> str:
        self.calls += 1
        return '{"visible_text": ["Order in the Starbucks app"], "opening_shot": "barista", "products": ["coffee"], "offers": [], "branding": ["Starbucks"], "uncertainties": []}'


def test_starbucks_video_metadata_and_frames(tmp_path):
    rel_path = "media/starbucks/scheduled-pickup-1094349916323568.mp4"
    full_path = DATASET_DIR / rel_path
    meta = get_video_metadata(full_path)
    assert meta["frame_count"] > 0
    assert meta["duration_ms"] > 0

    frames = extract_video_frames(full_path, [0, 3000])
    assert len(frames) == 2

    mock_llm = _MockVisionLLM()
    cache = PersistentCache(cache_dir=tmp_path)
    res1 = analyze_video_asset(rel_path, [0, 3000], mock_llm, cache=cache)
    res2 = analyze_video_asset(rel_path, [0, 3000], mock_llm, cache=cache)
    assert res1["cached"] is False
    assert res2["cached"] is True
    assert mock_llm.calls == 1


def test_build_creative_recommendations():
    rec = build_creative_recommendations(
        ad={"ad_id": "ad_13"},
        scope_id="scope_29",
        element="opening_shot",
        recommendation="Test a tighter opening shot at 0-3000ms.",
        observed_evidence="490/1180 dropoff in 0-3000ms.",
        evidence_ids=["video-segment_01", "ad_13"],
        timestamp_ms=3000,
    )
    assert rec["ad_id"] == "ad_13"
    assert rec["timestamp_ms"] == 3000
    assert "video-segment_01" in rec["evidence_ids"]
