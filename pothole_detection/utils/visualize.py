"""
utils/visualize.py
------------------
Visualization Utility Module for Road Pothole Detection System.

Provides three public functions used by the Streamlit app (app.py):
    - draw_detections()     : Draw red bounding boxes on detected potholes.
    - get_detection_summary(): Aggregate detection statistics into a dict.
    - overlay_stats()       : Render a semi-transparent stats panel on the image.

All functions accept NumPy arrays (BGR or RGB) and return NumPy arrays.
"""

import cv2
import numpy as np
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Bounding box colour: RED in BGR colour space
BOX_COLOR: tuple[int, int, int] = (0, 0, 255)

# Label text colour: WHITE for contrast on the red boxes
LABEL_COLOR: tuple[int, int, int] = (255, 255, 255)

# Stats panel background colour: near-black with transparency applied later
PANEL_COLOR: tuple[int, int, int] = (20, 20, 20)

# Stats panel text colours
STAT_TITLE_COLOR: tuple[int, int, int] = (200, 200, 200)   # Light grey for keys
STAT_VALUE_COLOR: tuple[int, int, int] = (0, 0, 255)       # Red for pothole count
STAT_VALUE_NORMAL: tuple[int, int, int] = (100, 220, 100)  # Green for confidence

# Minimum and maximum bounding box line thickness (scales with confidence)
MIN_THICKNESS: int = 2
MAX_THICKNESS: int = 5

# Font used for all text rendering
FONT: int          = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE: float  = 0.55
FONT_THICKNESS: int = 1

# Stats panel layout
PANEL_PADDING: int  = 12    # pixels of padding inside the panel
PANEL_LINE_H: int   = 24    # vertical spacing between lines in the panel
PANEL_ALPHA: float  = 0.65  # opacity of the semi-transparent panel (0=transparent)


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------

def draw_detections(
    image: np.ndarray,
    results: Any,
    show_labels: bool = True,
    show_confidence: bool = True,
) -> np.ndarray:
    """Draw red bounding boxes around each detected pothole.

    Iterates over all detection boxes returned by the YOLO model, draws a red
    rectangle for each pothole, and optionally overlays the class label and
    confidence score.  Box thickness scales linearly with confidence so
    high-confidence detections stand out visually.

    Args:
        image:            Input image as a NumPy array (H, W, 3), BGR or RGB.
        results:          Ultralytics YOLO Results object (single image).
        show_labels:      If True, write the "pothole" label above each box.
        show_confidence:  If True, append the confidence percentage to the label.

    Returns:
        Annotated copy of the input image as a NumPy array (same dtype/shape).
    """
    # Work on a copy to avoid mutating the caller's array
    annotated: np.ndarray = image.copy()

    # results may be a list (when called as model(img)) or a single Results object
    result_list = results if isinstance(results, list) else [results]

    for result in result_list:
        # Guard: no boxes attribute means no detections
        if result.boxes is None or len(result.boxes) == 0:
            continue

        for box in result.boxes:
            # Extract bounding box pixel coordinates (xyxy format)
            coords = box.xyxy[0].cpu().numpy().astype(int)
            x1, y1, x2, y2 = int(coords[0]), int(coords[1]), int(coords[2]), int(coords[3])

            # Confidence as a float in [0, 1]
            confidence: float = float(box.conf[0].cpu().numpy())

            # Scale thickness: 2 at conf=0, 5 at conf=1
            thickness: int = int(MIN_THICKNESS + (MAX_THICKNESS - MIN_THICKNESS) * confidence)

            # Draw the bounding box rectangle
            cv2.rectangle(annotated, (x1, y1), (x2, y2), BOX_COLOR, thickness)

            # Build and render label text
            if show_labels or show_confidence:
                label_parts: list[str] = []
                if show_labels:
                    label_parts.append("pothole")
                if show_confidence:
                    label_parts.append(f"{confidence * 100:.1f}%")

                label_text: str = " ".join(label_parts)

                # Measure text to draw a filled background rectangle
                (text_w, text_h), baseline = cv2.getTextSize(
                    label_text, FONT, FONT_SCALE, FONT_THICKNESS
                )
                # Position the label above the box; clamp so it stays in-frame
                label_y1: int = max(y1 - text_h - baseline - 4, 0)
                label_y2: int = label_y1 + text_h + baseline + 4

                # Filled background for readability
                cv2.rectangle(
                    annotated,
                    (x1, label_y1),
                    (x1 + text_w + 4, label_y2),
                    BOX_COLOR,
                    cv2.FILLED,
                )

                # White text on red background
                cv2.putText(
                    annotated,
                    label_text,
                    (x1 + 2, label_y2 - baseline - 2),
                    FONT,
                    FONT_SCALE,
                    LABEL_COLOR,
                    FONT_THICKNESS,
                    cv2.LINE_AA,
                )

    return annotated


def get_detection_summary(results: Any) -> dict:
    """Aggregate all detection results into a structured summary dictionary.

    Counts potholes, computes average and maximum confidence, and collects
    per-detection detail (bounding box coordinates and confidence).

    Args:
        results: Ultralytics YOLO Results object or list of Results objects.

    Returns:
        Dictionary with keys:
            - total_potholes (int)   : Number of potholes detected.
            - avg_confidence (float) : Mean confidence across all detections.
            - max_confidence (float) : Highest single-detection confidence.
            - detections (list[dict]): Per-detection detail records, each with:
                  index, confidence, x1, y1, x2, y2, width, height.
    """
    result_list = results if isinstance(results, list) else [results]

    all_confidences: list[float] = []
    all_detections:  list[dict]  = []

    detection_index: int = 0

    for result in result_list:
        if result.boxes is None or len(result.boxes) == 0:
            continue

        for box in result.boxes:
            confidence: float = float(box.conf[0].cpu().numpy())
            coords = box.xyxy[0].cpu().numpy().astype(int)
            x1, y1, x2, y2 = int(coords[0]), int(coords[1]), int(coords[2]), int(coords[3])

            all_confidences.append(confidence)
            all_detections.append({
                "index":      detection_index + 1,
                "confidence": round(confidence, 4),
                "x1":         x1,
                "y1":         y1,
                "x2":         x2,
                "y2":         y2,
                "width":      x2 - x1,
                "height":     y2 - y1,
            })
            detection_index += 1

    total_potholes: int   = len(all_confidences)
    avg_confidence: float = float(np.mean(all_confidences)) if all_confidences else 0.0
    max_confidence: float = float(np.max(all_confidences))  if all_confidences else 0.0

    return {
        "total_potholes": total_potholes,
        "avg_confidence": round(avg_confidence, 4),
        "max_confidence": round(max_confidence, 4),
        "detections":     all_detections,
    }


def overlay_stats(image: np.ndarray, summary: dict) -> np.ndarray:
    """Render a semi-transparent statistics panel in the top-left corner.

    Draws a dark, semi-transparent rectangle and writes three lines:
        Total Potholes, Average Confidence, Max Confidence.
    The pothole count is rendered in red; confidence values in green.

    Args:
        image:   Input image as a NumPy array (H, W, 3).
        summary: Dictionary returned by get_detection_summary().

    Returns:
        Image with the stats overlay applied (same shape and dtype as input).
    """
    overlay: np.ndarray = image.copy()
    output:  np.ndarray = image.copy()

    # ---- Prepare text lines ----
    total:    int   = summary.get("total_potholes", 0)
    avg_conf: float = summary.get("avg_confidence", 0.0)
    max_conf: float = summary.get("max_confidence", 0.0)

    lines: list[tuple[str, str, tuple[int, int, int]]] = [
        ("Potholes :",  str(total),                 STAT_VALUE_COLOR  if total > 0 else STAT_VALUE_NORMAL),
        ("Avg Conf :",  f"{avg_conf * 100:.1f}%",   STAT_VALUE_NORMAL),
        ("Max Conf :",  f"{max_conf * 100:.1f}%",   STAT_VALUE_NORMAL),
    ]

    # ---- Calculate panel dimensions ----
    panel_width:  int = 200
    panel_height: int = PANEL_PADDING * 2 + len(lines) * PANEL_LINE_H

    # ---- Panel top-left and bottom-right corners ----
    x1: int = PANEL_PADDING // 2
    y1: int = PANEL_PADDING // 2
    x2: int = x1 + panel_width
    y2: int = y1 + panel_height

    # ---- Draw semi-transparent background ----
    cv2.rectangle(overlay, (x1, y1), (x2, y2), PANEL_COLOR, cv2.FILLED)
    # Blend the overlay with the output image
    cv2.addWeighted(overlay, PANEL_ALPHA, output, 1 - PANEL_ALPHA, 0, output)

    # ---- Draw text lines ----
    key_font_scale:   float = 0.50
    value_font_scale: float = 0.55

    for i, (key_text, value_text, value_colour) in enumerate(lines):
        text_y: int = PANEL_PADDING + (i + 1) * PANEL_LINE_H

        # Key (e.g. "Potholes :")
        cv2.putText(
            output,
            key_text,
            (PANEL_PADDING, text_y),
            FONT,
            key_font_scale,
            STAT_TITLE_COLOR,
            FONT_THICKNESS,
            cv2.LINE_AA,
        )

        # Measure key text width to position value correctly
        (key_text_w, _), _ = cv2.getTextSize(key_text, FONT, key_font_scale, FONT_THICKNESS)

        # Value (e.g. "3" or "82.5%")
        cv2.putText(
            output,
            value_text,
            (PANEL_PADDING + key_text_w + 6, text_y),
            FONT,
            value_font_scale,
            value_colour,
            FONT_THICKNESS,
            cv2.LINE_AA,
        )

    return output
