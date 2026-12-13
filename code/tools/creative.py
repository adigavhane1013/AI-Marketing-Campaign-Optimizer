"""Creative Analysis Engine for HackerRank Orchestrate December 2026."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2

from tools.evidence import DATASET_DIR
from utils.cache import PersistentCache, compute_cache_key
from utils.llm import GroqLLMClient, parse_json_response

PROMPT_VERSION = "creative_v1"


def get_video_metadata(video_path: Path) -> Dict[str, Any]:
    """Extract basic video metadata using OpenCV."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration_ms = int((frame_count / fps) * 1000.0) if fps > 0 else 0
        return {
            "fps": round(fps, 2),
            "frame_count": frame_count,
            "width": width,
            "height": height,
            "duration_ms": duration_ms,
        }
    finally:
        cap.release()


def extract_video_frames(video_path: Path, timestamps_ms: Sequence[int]) -> List[bytes]:
    """Extract JPEG-encoded frames at the specified timestamps (in milliseconds)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    frames: List[bytes] = []
    try:
        for ts in timestamps_ms:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(ts))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            ok_enc, buf = cv2.imencode(".jpg", frame)
            if ok_enc:
                frames.append(buf.tobytes())
    finally:
        cap.release()
    return frames


def analyze_image_asset(
    media_path: str,
    llm_client: GroqLLMClient,
    cache: Optional[PersistentCache] = None,
    dataset_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Analyze a still image asset using Qwen Vision with persistent caching."""
    base = dataset_dir or DATASET_DIR
    full_path = (base / media_path).resolve()
    img_bytes = full_path.read_bytes()

    cache_obj = cache or PersistentCache()
    key = compute_cache_key(img_bytes, llm_client.vision_model, PROMPT_VERSION)
    cached = cache_obj.get(key)
    if cached is not None:
        _record_cache_hit(llm_client)
        return cached

    prompt = (
        "Inspect this advertisement image. Return ONLY valid JSON with keys: "
        "visible_text (list of strings), products (list), locations (list), "
        "offers (list), branding (list), uncertainties (list). "
        "Report only directly observed elements; list anything unclear under uncertainties."
    )
    raw = llm_client.chat_vision(prompt, [img_bytes])
    try:
        parsed = parse_json_response(raw)
    except Exception:
        parsed = {"raw_observation": raw, "uncertainties": ["Could not parse structured JSON"]}

    result = {"media_path": media_path, "observed": parsed, "cached": False}
    cache_obj.set(key, {**result, "cached": True})
    return result


def analyze_video_asset(
    media_path: str,
    timestamps_ms: Sequence[int],
    llm_client: GroqLLMClient,
    cache: Optional[PersistentCache] = None,
    dataset_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Extract frames at timestamps_ms and analyze them using Qwen Vision with caching."""
    base = dataset_dir or DATASET_DIR
    full_path = (base / media_path).resolve()
    meta = get_video_metadata(full_path)
    raw_bytes = full_path.read_bytes()

    cache_obj = cache or PersistentCache()
    key = compute_cache_key(raw_bytes, llm_client.vision_model, PROMPT_VERSION, timestamps_ms)
    cached = cache_obj.get(key)
    if cached is not None:
        _record_cache_hit(llm_client)
        return cached

    frames = extract_video_frames(full_path, timestamps_ms)
    if not frames:
        return {"media_path": media_path, "metadata": meta, "observed": {"uncertainties": ["No frames extracted"]}}

    prompt = (
        f"Inspect these {len(frames)} video frames extracted at timestamps {list(timestamps_ms)} ms. "
        "Return ONLY valid JSON with keys: visible_text (list), opening_shot (string), "
        "products (list), offers (list), branding (list), uncertainties (list)."
    )
    raw = llm_client.chat_vision(prompt, frames)
    try:
        parsed = parse_json_response(raw)
    except Exception:
        parsed = {"raw_observation": raw, "uncertainties": ["Could not parse structured JSON"]}

    result = {
        "media_path": media_path,
        "metadata": meta,
        "timestamps_ms": list(timestamps_ms),
        "observed": parsed,
        "cached": False,
    }
    cache_obj.set(key, {**result, "cached": True})
    return result


ADDRESS_PROMPT_VERSION = "creative_address_v1"


def _record_cache_hit(llm_client: Any) -> None:
    tracker = getattr(llm_client, "tracker", None)
    if tracker is not None:
        try:
            tracker.record(
                model=getattr(llm_client, "vision_model", "vision"),
                prompt_tokens=0,
                completion_tokens=0,
                latency_s=0.0,
                cached=True,
                kind="vision",
            )
        except Exception:
            pass


def analyze_image_address(
    media_path: str,
    llm_client: GroqLLMClient,
    cache: Optional[PersistentCache] = None,
    dataset_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Locate any printed store address in a still image (vertical position in %)."""
    base = dataset_dir or DATASET_DIR
    full_path = (base / media_path).resolve()
    img_bytes = full_path.read_bytes()
    cache_obj = cache or PersistentCache()
    key = compute_cache_key(img_bytes, llm_client.vision_model, ADDRESS_PROMPT_VERSION)
    cached = cache_obj.get(key)
    if cached is not None:
        _record_cache_hit(llm_client)
        return cached
    prompt = (
        "Inspect this advertisement image for a printed street/store address. "
        "Return ONLY valid JSON with keys: address_text (exact address line(s) joined by space, "
        "or empty string if none), address_vertical_start_pct (number 0-100: vertical position "
        "where the address text starts, measured from the top of the image; null if no address), "
        "visible_locations (list of place names printed in the image)."
    )
    raw = llm_client.chat_vision(prompt, [img_bytes])
    try:
        parsed = parse_json_response(raw)
    except Exception:
        parsed = {"address_text": "", "address_vertical_start_pct": None, "visible_locations": [], "raw_observation": raw}
    result = {"media_path": media_path, "observed": parsed, "cached": False}
    cache_obj.set(key, {**result, "cached": True})
    return result


_ADDRESS_LINE_RE = re.compile(r"(\b\d{6}\b|\bPLOT\s*NO\b|\bROAD\b|\bNAGAR\b|\bSTREET\b|\bAVENUE\b)", re.I)


def is_address_line(text: str) -> bool:
    return bool(_ADDRESS_LINE_RE.search(text or "")) and any(ch.isdigit() for ch in text)


def parse_approved_crop_pct(question: str) -> Optional[int]:
    m = re.search(r"top\s+(\d+)\s*%", (question or "").lower())
    return int(m.group(1)) if m else None


def evaluate_address_authorization(
    question: str,
    scope_region: str,
    address_text: str,
    address_vertical_start_pct: Optional[float],
    visible_lines: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Pure production-rule gate for requests that condition spend on the visible address.

    Triggered only by questions that say to check the address visible in the
    asset and allow a creative showing the correct location or no other store
    address. Fail-safe: an unverified address blocks authorization.
    """
    ql = (question or "").lower()
    triggered = "address visible" in ql and "no other store address" in ql
    if not triggered:
        return {"triggered": False, "authorized": True, "mode": "not_triggered"}
    lines = [t for t in (visible_lines or []) if is_address_line(t)]
    combined = (address_text or "").strip()
    if not combined and lines:
        combined = " ".join(lines)
    crop_pct = parse_approved_crop_pct(question)
    region = (scope_region or "").strip()
    result: Dict[str, Any] = {
        "triggered": True,
        "scope_region": region,
        "address_text": combined or None,
        "address_vertical_start_pct": address_vertical_start_pct,
        "approved_crop_top_pct": crop_pct,
        "evidence_ids": [],
    }
    if not combined:
        result.update(authorized=True, mode="no_store_address_visible")
        return result
    region_tokens = [t for t in re.split(r"\s+", region.lower()) if len(t) > 2]
    haystack = combined.lower()
    if region_tokens and any(tok in haystack for tok in region_tokens):
        result.update(authorized=True, mode="shows_correct_location")
        return result
    if crop_pct is not None and address_vertical_start_pct is not None and float(address_vertical_start_pct) >= crop_pct:
        result.update(authorized=True, mode="approved_crop_removes_other_address")
        return result
    result.update(authorized=False, mode="other_store_address_not_authorized")
    return result


def build_creative_recommendations(
    ad: Dict[str, Any],
    scope_id: str,
    element: str,
    recommendation: str,
    observed_evidence: str,
    evidence_ids: List[str],
    timestamp_ms: Optional[int] = None,
    recommendation_id: str = "rec_01",
) -> Dict[str, Any]:
    """Construct a structured creative recommendation record."""
    return {
        "recommendation_id": recommendation_id,
        "ad_id": ad.get("ad_id"),
        "scope_id": scope_id,
        "element": element,
        "timestamp_ms": timestamp_ms,
        "observed_evidence": observed_evidence,
        "recommendation": recommendation,
        "evidence_ids": sorted(set(evidence_ids)),
    }
