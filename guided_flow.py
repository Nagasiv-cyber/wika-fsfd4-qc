"""
guided_flow.py - CPU-only rules for the 30-second 4-stage guided WIKA FSFD 4 QC flow,
including explicit end-of-check "What Is Missing" diagnostics and spoken announcement text.

Shared by the CLI scripts (detect_parts.py / detect_video.py) and web_app.py. The browser UI
in web_app.py mirrors the identical state machine and missing-item messages in JavaScript.

  Stage 1/4: flow_detector        -> locking (or skipping) starts the 40.0s countdown
  Stage 2/4: allen_key_in_cover   -> BLOCKED by empty_cover_only / loose_allen_key
  Stage 3/4: manual
  Stage 4/4: front_plate          -> prompt if flow_detector visible without front_plate
"""
from typing import Dict, List, Optional, Sequence, Tuple

MAX_WINDOW_SEC = 40.0
WARN_REMAINING_SEC = 8.0
MIN_LOCK_FRAMES = 3          # consecutive confident frames (Stages 2..4)
DWELL_SEC = 0.45             # ...held for at least this long (Stages 2..4)
STAGE1_MIN_LOCK_FRAMES = 4   # stricter consecutive steady frames to start 40.0s clock on Stage 1
STAGE1_DWELL_SEC = 0.55      # stricter dwell (seconds) to lock Stage 1 and start 40.0s timer
STAGE1_MIN_CONF = 0.58       # solid flow_detector confidence required to start Stage 1
STAGE1_MIN_AREA_RATIO = 0.025  # minimum mask area ratio (2.5% of frame) required to start Stage 1
DEFECT_MARGIN = 0.15         # a defect class must beat the pass class by this much to block
DEFECT_SHOW_FRAMES = 3       # consecutive warning frames required before showing banner
DEFECT_CLEAR_FRAMES = 2      # consecutive clean frames required to clear active warning banner
AUTO_ADVANCE_CLEAR_FRAMES = 4  # empty frames required before re-arming Stage 1 on auto-advance

STAGE_LABELS = ["flow_detector", "allen_key_in_cover", "manual", "front_plate"]
STAGE_TITLES = ["Flow Detector", "Allen Key in Cover", "WIKA Manual", "Front Plate"]

# Relevant segmentation classes per stage when Guided Focus Filter is ON
GUIDED_FOCUS_CLASSES: Dict[int, Tuple[str, ...]] = {
    1: ("flow_detector",),
    2: ("allen_key_in_cover", "empty_cover_only", "loose_allen_key"),
    3: ("manual",),
    4: ("front_plate", "flow_detector"),
}

MSG_EMPTY_COVER = "Empty cover detected \u2014 Allen key is NOT inside cover!"
MSG_LOOSE_KEY = "Loose Allen key detected \u2014 place inside protective cover!"
MSG_PLATE_HINT = "Show silver front rating plate clearly to camera"


def segment_area_ratio(seg: Optional[Dict]) -> float:
    """Return mask area as a fraction of frame area (0.0..1.0), supporting v2 and v3 keys."""
    if not seg:
        return 0.0
    if seg.get("area_ratio") is not None:
        return float(seg["area_ratio"])
    if seg.get("mask_area_pct") is not None:
        return float(seg["mask_area_pct"]) / 100.0
    poly = seg.get("norm_polygon")
    if isinstance(poly, (list, tuple)) and len(poly) >= 3:
        acc = 0.0
        n = len(poly)
        for i in range(n):
            x1, y1 = float(poly[i][0]), float(poly[i][1])
            x2, y2 = float(poly[(i + 1) % n][0]), float(poly[(i + 1) % n][1])
            acc += x1 * y2 - x2 * y1
        return abs(acc) * 0.5 / 1_000_000.0
    return 1.0


def is_valid_stage1_candidate(
    seg: Optional[Dict],
    min_conf: float = STAGE1_MIN_CONF,
    min_area_ratio: float = STAGE1_MIN_AREA_RATIO,
) -> bool:
    """Check whether a `flow_detector` detection is solid enough to arm/start Stage 1's 30.0s timer."""
    if seg is None:
        return False
    conf = float(seg.get("confidence", 0.0))
    return conf >= min_conf and segment_area_ratio(seg) >= min_area_ratio


def filter_detections_for_stage(
    stage: int,
    detections: Sequence[Dict],
    focus_enabled: bool = True,
) -> List[Dict]:
    """Filter rendered detections to active stage target + relevant stage defects in Guided Focus mode."""
    if not focus_enabled:
        return list(detections)
    allowed = GUIDED_FOCUS_CLASSES.get(stage)
    if not allowed:
        return []
    allowed_set = set(allowed)
    return [
        d for d in detections
        if (d.get("label") or d.get("class_name")) in allowed_set
    ]


def best_by_label(detections: Sequence[Dict]) -> Dict[str, Dict]:
    by: Dict[str, Dict] = {}
    for d in detections:
        lbl = d.get("label") or d.get("class_name")
        if lbl is None:
            continue
        if lbl not in by or d.get("confidence", 0.0) > by[lbl].get("confidence", 0.0):
            by[lbl] = d
    return by


def stage_candidate(stage: int, by: Dict[str, Dict]) -> Tuple[Optional[Dict], Optional[Tuple[str, str]]]:
    """Return (accepted_segment_or_None, (kind, message) warning or None) for stage 1..4."""
    cand = by.get(STAGE_LABELS[stage - 1])
    warn: Optional[Tuple[str, str]] = None
    if stage == 2:
        empty, loose = by.get("empty_cover_only"), by.get("loose_allen_key")
        defect = None
        msg = ""
        if empty and (not loose or empty["confidence"] >= loose["confidence"]):
            defect, msg = empty, MSG_EMPTY_COVER
        elif loose:
            defect, msg = loose, MSG_LOOSE_KEY
        if defect is not None and (cand is None or defect["confidence"] > cand["confidence"] + DEFECT_MARGIN):
            return None, ("defect", msg)
    elif stage == 4:
        if cand is None and "flow_detector" in by:
            warn = ("hint", MSG_PLATE_HINT)
    return cand, warn


def missing_stage_reason(stage: int, defect_code: Optional[str]) -> Tuple[str, str, str]:
    """
    Return (specific_reason, full_diagnostic, spoken_phrase) for a missing stage (1..4).

    Exact diagnostic strings per specification:
      - Stage 1: "Flow Detector (not shown)"
      - Stage 2:
          * empty_cover_only -> "Allen Key in Cover (empty cover shown — Allen key missing inside!)"
          * loose_allen_key  -> "Allen Key in Cover (loose Allen key shown — not inside cover!)"
          * else             -> "Allen Key in Cover (not shown)"
      - Stage 3: "WIKA Manual (not shown)"
      - Stage 4:
          * unplated_housing -> "Front Plate (flow detector housing shown without silver front plate!)"
          * else             -> "Front Plate (not shown)"
    """
    title = STAGE_TITLES[stage - 1]
    if stage == 2:
        if defect_code == "empty_cover_only":
            reason = "empty cover shown \u2014 Allen key missing inside!"
            return reason, f"{title} ({reason})", f"{title} \u2014 empty cover only"
        if defect_code == "loose_allen_key":
            reason = "loose Allen key shown \u2014 not inside cover!"
            return reason, f"{title} ({reason})", f"{title} \u2014 loose Allen key not in cover"
    elif stage == 4:
        if defect_code == "unplated_housing":
            reason = "flow detector housing shown without silver front plate!"
            return reason, f"{title} ({reason})", f"{title} \u2014 housing without front plate"
    reason = "not shown"
    return reason, f"{title} ({reason})", title


def format_spoken_missing_announcement(missing_phrases: Sequence[str]) -> str:
    """Build natural spoken announcement text for Web Speech API / CLI summary."""
    items = [p.strip() for p in missing_phrases if p and p.strip()]
    if not items:
        return "Set approved. Nothing missing."
    if len(items) == 1:
        joined = items[0]
    elif len(items) == 2:
        joined = f"{items[0]}, and {items[1]}"
    else:
        joined = ", ".join(items[:-1]) + f", and {items[-1]}"
    return f"Check complete. Missing: {joined}."


def build_final_verdict(
    stage_statuses: Sequence[str],
    splits: Sequence[Optional[float]],
    confs: Sequence[Optional[float]],
    defect_codes: Sequence[Optional[str]],
    elapsed_sec: float,
    timed_out: bool = False,
) -> Dict:
    """Compile the complete end-of-set verdict, 4-stage breakdown, missing diagnostics, and voice text."""
    stages: List[Dict] = []
    missing_items: List[Dict] = []
    missing_short: List[str] = []
    missing_diagnostics: List[str] = []
    spoken_phrases: List[str] = []

    for i in range(4):
        s_num = i + 1
        title = STAGE_TITLES[i]
        label = STAGE_LABELS[i]
        verified = (i < len(stage_statuses) and stage_statuses[i] == "VERIFIED")
        dcode = defect_codes[i] if i < len(defect_codes) else None
        split_v = splits[i] if i < len(splits) else None
        conf_v = confs[i] if i < len(confs) else None

        if verified:
            stages.append(
                {
                    "stage": s_num,
                    "label": label,
                    "title": title,
                    "status": "VERIFIED",
                    "split_sec": round(float(split_v), 2) if split_v is not None else 0.0,
                    "confidence": round(float(conf_v), 3) if conf_v is not None else None,
                    "defect_code": None,
                    "reason": "verified",
                    "diagnostic": f"{title} (verified)",
                }
            )
        else:
            reason, diag, spoken = missing_stage_reason(s_num, dcode)
            entry = {
                "stage": s_num,
                "label": label,
                "title": title,
                "status": "MISSING",
                "split_sec": None,
                "confidence": None,
                "defect_code": dcode,
                "reason": reason,
                "diagnostic": diag,
                "spoken_phrase": spoken,
            }
            stages.append(entry)
            missing_items.append(entry)
            missing_short.append(title)
            missing_diagnostics.append(diag)
            spoken_phrases.append(spoken)

    missing_count = len(missing_items)
    approved = (missing_count == 0) and (not timed_out)
    if approved:
        status = "APPROVED"
        spoken_text = "Set approved. Nothing missing."
        final_summary = (
            f"SET APPROVED ({elapsed_sec:.1f}s / {MAX_WINDOW_SEC:.1f}s) \u2014 "
            "ALL 4 ITEMS VERIFIED (NOTHING MISSING)"
        )
    else:
        status = "TIMEOUT_REJECTED" if timed_out else "REJECTED"
        spoken_text = format_spoken_missing_announcement(spoken_phrases)
        prefix = "TIMEOUT REJECTED" if timed_out else "SET REJECTED"
        final_summary = (
            f"{prefix} ({elapsed_sec:.1f}s / {MAX_WINDOW_SEC:.1f}s) \u2014 "
            f"MISSING ({missing_count} OF 4): {'; '.join(missing_diagnostics)}"
        )

    return {
        "approved": approved,
        "status": status,
        "timed_out": timed_out,
        "elapsed_sec": round(float(elapsed_sec), 2),
        "verified_count": 4 - missing_count,
        "missing_count": missing_count,
        "missing_short": missing_short,
        "missing_diagnostics": missing_diagnostics,
        "missing_items": missing_items,
        "stages": stages,
        "spoken_text": spoken_text,
        "final_summary": final_summary,
    }


class GuidedFlowTracker:
    """Time-driven 4-stage state machine (timestamps in seconds, e.g. video time)."""

    def __init__(
        self,
        max_window: float = MAX_WINDOW_SEC,
        dwell: float = DWELL_SEC,
        min_frames: int = MIN_LOCK_FRAMES,
        stage1_dwell: float = STAGE1_DWELL_SEC,
        stage1_min_frames: int = STAGE1_MIN_LOCK_FRAMES,
        stage1_min_conf: float = STAGE1_MIN_CONF,
        stage1_min_area_ratio: float = STAGE1_MIN_AREA_RATIO,
        defect_show_frames: int = DEFECT_SHOW_FRAMES,
        defect_clear_frames: int = DEFECT_CLEAR_FRAMES,
    ):
        self.max_window, self.dwell, self.min_frames = max_window, dwell, min_frames
        self.stage1_dwell = stage1_dwell
        self.stage1_min_frames = stage1_min_frames
        self.stage1_min_conf = stage1_min_conf
        self.stage1_min_area_ratio = stage1_min_area_ratio
        self.defect_show_frames = max(1, int(defect_show_frames))
        self.defect_clear_frames = max(1, int(defect_clear_frames))
        self.reset()

    def reset(self, require_clear_frames: int = 0) -> None:
        self.stage = 1                      # 1..4 active, 5 = APPROVED, 0 = REJECTED / TIMEOUT
        self.timer_start: Optional[float] = None
        self.hold_start: Optional[float] = None
        self.hold_frames = 0
        self.splits: List[Optional[float]] = [None] * 4
        self.confs: List[Optional[float]] = [None] * 4
        self.segments: List[Optional[Dict]] = [None] * 4
        self.stage_statuses: List[str] = ["PENDING"] * 4
        self.defect_codes: List[Optional[str]] = [None] * 4
        self.defect_confs: List[float] = [0.0] * 4
        self.defect_segments: List[Optional[Dict]] = [None] * 4
        self.final_elapsed: Optional[float] = None
        self.last_verdict: Optional[Dict] = None
        self.has_activity = False
        self.warn_streak = 0
        self.clean_streak = 0
        self.active_warning: Optional[Tuple[str, str]] = None
        self.required_clear_frames = max(0, int(require_clear_frames))
        self.clear_frames_seen = 0
        self.stage1_armed = self.required_clear_frames <= 0

    def _clear_warning_state(self) -> None:
        self.warn_streak = 0
        self.clean_streak = 0
        self.active_warning = None

    def _record_opportunistic_defects(self, by: Dict[str, Dict], force: bool = False) -> None:
        """Track Stage-2 pouch/key defects and Stage-4 unplated housing sightings during an active set."""
        if not force and self.stage == 1 and self.timer_start is None:
            return
        if by and (self.timer_start is not None or self.stage > 1):
            self.has_activity = True
        # Stage 2 defect tracking (empty cover or loose key while Stage 2 is not verified)
        if self.stage_statuses[1] != "VERIFIED":
            cand2 = by.get("allen_key_in_cover")
            emp = by.get("empty_cover_only")
            loose = by.get("loose_allen_key")
            chosen_code, chosen_seg = None, None
            if emp and (not loose or emp["confidence"] >= loose["confidence"]):
                chosen_code, chosen_seg = "empty_cover_only", emp
            elif loose:
                chosen_code, chosen_seg = "loose_allen_key", loose
            if chosen_seg is not None and (
                cand2 is None or chosen_seg["confidence"] > cand2["confidence"] + DEFECT_MARGIN
            ):
                # Prefer defect observed while actively on Stage 2 or higher confidence
                boost = 0.2 if self.stage == 2 else 0.0
                score = float(chosen_seg.get("confidence", 0.0)) + boost
                if self.defect_codes[1] is None or score >= self.defect_confs[1]:
                    self.defect_codes[1] = chosen_code
                    self.defect_confs[1] = score
                    self.defect_segments[1] = chosen_seg

        # Stage 4 unplated housing tracking (flow_detector visible on Stage 4 without front_plate)
        if self.stage == 4 and self.stage_statuses[3] != "VERIFIED":
            if "front_plate" not in by and "flow_detector" in by:
                fd = by["flow_detector"]
                conf = float(fd.get("confidence", 0.0))
                if self.defect_codes[3] is None or conf >= self.defect_confs[3]:
                    self.defect_codes[3] = "unplated_housing"
                    self.defect_confs[3] = conf
                    self.defect_segments[3] = fd

    def skip_stage(self, t: float) -> Dict:
        """Mark the current stage (1..4) as MISSING and advance (starting the 30.0s timer if Stage 1)."""
        ev = {
            "skipped": None,
            "approved": False,
            "rejected": False,
            "verdict": None,
        }
        if self.stage not in (1, 2, 3, 4):
            return ev
        self.stage1_armed = True
        self.has_activity = True
        idx = self.stage - 1
        if idx == 0 and self.timer_start is None:
            self.timer_start = t
        self.stage_statuses[idx] = "MISSING"
        self.hold_start, self.hold_frames = None, 0
        self._clear_warning_state()
        ev["skipped"] = idx
        if idx == 3:
            verdict = self.finalize(t=t, timed_out=False)
            ev["rejected"] = not verdict["approved"]
            ev["verdict"] = verdict
        else:
            self.stage += 1
        return ev

    def finalize(self, t: Optional[float] = None, timed_out: bool = False) -> Dict:
        """Finalize an active set (on Stage 4 completion, timeout, operator finish, or video end)."""
        self._clear_warning_state()
        if self.final_elapsed is None:
            if t is not None and self.timer_start is not None:
                self.final_elapsed = max(0.0, t - self.timer_start)
            else:
                self.final_elapsed = 0.0
        for i in range(4):
            if self.stage_statuses[i] != "VERIFIED":
                self.stage_statuses[i] = "MISSING"
        verdict = build_final_verdict(
            stage_statuses=self.stage_statuses,
            splits=self.splits,
            confs=self.confs,
            defect_codes=self.defect_codes,
            elapsed_sec=self.final_elapsed,
            timed_out=timed_out,
        )
        self.stage = 5 if verdict["approved"] else 0
        self.last_verdict = verdict
        return verdict

    def update(self, t: float, detections: Sequence[Dict]) -> Dict:
        ev = {
            "locked": None,
            "warning": None,
            "raw_warning": None,
            "waiting_for_clear": False,
            "approved": False,
            "timeout": False,
            "rejected": False,
            "verdict": None,
        }
        if self.stage in (0, 5):
            return ev

        by = best_by_label(detections)

        # Require camera view to clear for >= N empty frames when armed via auto-advance
        if self.stage == 1 and not self.stage1_armed:
            if len(by) == 0:
                self.clear_frames_seen += 1
                if self.clear_frames_seen >= self.required_clear_frames:
                    self.stage1_armed = True
            else:
                self.clear_frames_seen = 0
            if not self.stage1_armed:
                ev["waiting_for_clear"] = True
                return ev

        self._record_opportunistic_defects(by)

        if self.timer_start is not None and (t - self.timer_start) > self.max_window:
            self.final_elapsed = t - self.timer_start
            verdict = self.finalize(t=t, timed_out=True)
            ev["timeout"] = True
            ev["rejected"] = True
            ev["verdict"] = verdict
            return ev

        cand, raw_warn = stage_candidate(self.stage, by)
        if self.stage == 1 and cand is not None:
            if not is_valid_stage1_candidate(cand, self.stage1_min_conf, self.stage1_min_area_ratio):
                cand = None

        ev["raw_warning"] = raw_warn
        if raw_warn is not None:
            self.clean_streak = 0
            self.warn_streak += 1
            if self.warn_streak >= self.defect_show_frames or self.active_warning is not None:
                self.active_warning = raw_warn
        else:
            self.warn_streak = 0
            if self.active_warning is not None:
                self.clean_streak += 1
                if self.clean_streak >= self.defect_clear_frames:
                    self.active_warning = None
                    self.clean_streak = 0
        ev["warning"] = self.active_warning

        if cand is None:
            self.hold_start, self.hold_frames = None, 0
            return ev
        if self.hold_start is None:
            self.hold_start = t
        self.hold_frames += 1

        req_frames = self.stage1_min_frames if self.stage == 1 else self.min_frames
        req_dwell = self.stage1_dwell if self.stage == 1 else self.dwell
        if self.hold_frames >= req_frames and (t - self.hold_start) >= req_dwell:
            idx = self.stage - 1
            self.has_activity = True
            if idx == 0 and self.timer_start is None:
                self.timer_start = t
            self.splits[idx] = round(max(0.0, t - (self.timer_start or t)), 2)
            self.confs[idx] = cand.get("confidence")
            self.segments[idx] = cand
            self.stage_statuses[idx] = "VERIFIED"
            ev["locked"] = idx
            self.hold_start, self.hold_frames = None, 0
            self._clear_warning_state()
            if idx == 3:
                self.final_elapsed = max(0.0, t - (self.timer_start or t))
                verdict = self.finalize(t=t, timed_out=False)
                ev["approved"] = verdict["approved"]
                ev["rejected"] = not verdict["approved"]
                ev["verdict"] = verdict
            else:
                self.stage += 1
        return ev


def evaluate_photo(detections: Sequence[Dict]) -> Dict:
    """Single-image view of the 4 stages + what is missing (used by detect_parts.py)."""
    by = best_by_label(detections)
    stages = []
    defect_msg = None
    defect_codes: List[Optional[str]] = [None] * 4

    for s in range(1, 5):
        cand, warn = stage_candidate(s, by)
        if s == 2 and cand is None and warn and warn[0] == "defect":
            defect_msg = warn[1]
            status = "BLOCKED"
            defect_codes[1] = "empty_cover_only" if warn[1] == MSG_EMPTY_COVER else "loose_allen_key"
        elif cand is not None:
            status = "PASS"
        else:
            status = "NOT_SEEN"
            if s == 4 and warn and warn[0] == "hint":
                defect_codes[3] = "unplated_housing"
        reason, diag, _ = missing_stage_reason(s, defect_codes[s - 1])
        stages.append(
            {
                "stage": s,
                "title": STAGE_TITLES[s - 1],
                "label": STAGE_LABELS[s - 1],
                "status": status,
                "confidence": round(cand["confidence"], 3) if cand else None,
                "message": (warn[1] if warn else (defect_msg if status == "BLOCKED" else "")),
                "missing_diagnostic": "" if status == "PASS" else diag,
                "missing_reason": "" if status == "PASS" else reason,
            }
        )

    passed = sum(1 for x in stages if x["status"] == "PASS")
    if defect_msg:
        verdict = "DEFECT_STAGE2"
    elif passed == 4:
        verdict = "ALL_4_STAGES_VISIBLE"
    elif passed == 0:
        verdict = "NO_STAGE_ITEM"
    else:
        verdict = f"PARTIAL_{passed}_OF_4"

    missing_diags = [x["missing_diagnostic"] for x in stages if x["status"] != "PASS"]
    spoken_phrases = [
        missing_stage_reason(x["stage"], defect_codes[x["stage"] - 1])[2]
        for x in stages
        if x["status"] != "PASS"
    ]
    return {
        "verdict": verdict,
        "stages": stages,
        "defect_message": defect_msg or "",
        "missing_count": 4 - passed,
        "missing_items": missing_diags,
        "spoken_summary": format_spoken_missing_announcement(spoken_phrases),
    }


def summarize_photo_kit(photo_results: Sequence[Dict]) -> Dict:
    """
    Aggregate completeness across 1 photo or a folder of photos for detect_parts.py's
    `=== FINAL KIT COMPLETENESS SUMMARY ===`.
    """
    best_pass: List[Optional[Tuple[float, str]]] = [None] * 4
    defect_codes: List[Optional[str]] = [None] * 4
    defect_warnings: List[str] = []
    saw_flow_detector_without_plate = False

    for item in photo_results:
        fname = item.get("file", "photo")
        dets = item.get("detections", [])
        by = best_by_label(dets)

        for s in range(1, 5):
            cand, warn = stage_candidate(s, by)
            if cand is not None:
                c = float(cand.get("confidence", 0.0))
                if best_pass[s - 1] is None or c > best_pass[s - 1][0]:
                    best_pass[s - 1] = (c, fname)
            elif s == 2 and warn and warn[0] == "defect":
                code = "empty_cover_only" if warn[1] == MSG_EMPTY_COVER else "loose_allen_key"
                if defect_codes[1] != "empty_cover_only":
                    defect_codes[1] = code
                defect_warnings.append(f"{fname}: {warn[1]}")

        if "flow_detector" in by and "front_plate" not in by:
            saw_flow_detector_without_plate = True

    if best_pass[3] is None and saw_flow_detector_without_plate:
        defect_codes[3] = "unplated_housing"

    stage_rows: List[Dict] = []
    missing_diags: List[str] = []
    missing_short: List[str] = []
    spoken_phrases: List[str] = []

    for i in range(4):
        s_num = i + 1
        title = STAGE_TITLES[i]
        if best_pass[i] is not None:
            conf, src = best_pass[i]
            stage_rows.append(
                {
                    "stage": s_num,
                    "title": title,
                    "label": STAGE_LABELS[i],
                    "status": "VERIFIED",
                    "confidence": round(conf, 3),
                    "source_file": src,
                    "diagnostic": f"{title} (verified {int(round(conf * 100))}% in {src})",
                }
            )
        else:
            reason, diag, spoken = missing_stage_reason(s_num, defect_codes[i])
            stage_rows.append(
                {
                    "stage": s_num,
                    "title": title,
                    "label": STAGE_LABELS[i],
                    "status": "MISSING",
                    "confidence": None,
                    "source_file": None,
                    "reason": reason,
                    "diagnostic": diag,
                }
            )
            missing_diags.append(diag)
            missing_short.append(title)
            spoken_phrases.append(spoken)

    missing_count = len(missing_diags)
    complete = missing_count == 0
    return {
        "photos_inspected": len(photo_results),
        "complete": complete,
        "verified_count": 4 - missing_count,
        "missing_count": missing_count,
        "missing_short": missing_short,
        "missing_items": missing_diags,
        "spoken_summary": format_spoken_missing_announcement(spoken_phrases),
        "defect_warnings": defect_warnings,
        "stages": stage_rows,
    }
