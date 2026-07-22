"""
app.py
------
Road Pothole Detection System — Streamlit Web Application.

Provides a professional, dark-themed web UI where users can:
    1. Upload a road image (JPG / JPEG / PNG).
    2. Adjust confidence and IOU thresholds via sidebar sliders.
    3. View the original image alongside the annotated detection result.
    4. See pothole count, average confidence, and risk level metrics.
    5. Download the annotated result image.

Prerequisites:
    - models/best.pt must exist (run train.py first).
    - pip install -r requirements.txt.

Run with:      
    streamlit run app.py
"""

import io
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# Internal utilities (must be importable — project root on sys.path by default)
from utils.visualize import draw_detections, get_detection_summary, overlay_stats

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Application metadata
APP_TITLE: str    = "PotholeScan"
APP_ICON: str     = "🚧"
APP_SUBTITLE: str = "AI-powered road damage detection for safer roads"

# Model path (relative to project root)
MODEL_PATH: Path = Path(__file__).resolve().parent / "models" / "best.pt"

# Supported upload formats
SUPPORTED_FORMATS: list[str] = ["jpg", "jpeg", "png"]

# Sidebar slider defaults
DEFAULT_CONF:  float = 0.25
DEFAULT_IOU:   float = 0.45
SLIDER_STEP:   float = 0.05
SLIDER_MIN:    float = 0.10
SLIDER_MAX:    float = 0.90

# Risk level thresholds (pothole count)
RISK_LOW_MAX:    int = 0   # 0 potholes → Low
RISK_MEDIUM_MAX: int = 3   # 1-3 potholes → Medium

# Download filename
DOWNLOAD_FILENAME: str = "pothole_detection_result.png"

# CSS class names
CSS_METRIC_CARD: str = "metric-card"


# ---------------------------------------------------------------------------
# Page configuration  (MUST be the first Streamlit call)
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title=f"{APP_TITLE} — Road Pothole Detection",
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Custom CSS injection
# ---------------------------------------------------------------------------

def _inject_css() -> None:
    """Inject custom CSS for professional dark-card metric styling."""
    css = """
    <style>
        /* ── Global background ── */
        .stApp {
            background-color: #0e1117;
        }

        /* ── Header styling ── */
        .app-header {
            text-align: center;
            padding: 1.5rem 0 0.5rem 0;
        }
        .app-header h1 {
            font-size: 2.6rem;
            font-weight: 800;
            color: #ff4b4b;
            letter-spacing: 1px;
        }
        .app-header p {
            font-size: 1.05rem;
            color: #a0a0a0;
            margin-top: 0.25rem;
        }

        /* ── Metric cards ── */
        .metric-card {
            background: #1a1d27;
            border-radius: 12px;
            padding: 1.1rem 1.4rem;
            border-left: 4px solid #ff4b4b;
            box-shadow: 0 0 12px rgba(255, 75, 75, 0.15);
            margin-bottom: 0.5rem;
        }
        .metric-card .metric-label {
            font-size: 0.78rem;
            color: #888;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-bottom: 0.25rem;
        }
        .metric-card .metric-value {
            font-size: 2rem;
            font-weight: 700;
            color: #ff4b4b;
            line-height: 1.1;
        }
        .metric-card .metric-value.safe {
            color: #00c853;
        }
        .metric-card .metric-value.neutral {
            color: #ffffff;
        }

        /* ── Image captions ── */
        .img-caption {
            text-align: center;
            font-size: 0.9rem;
            color: #a0a0a0;
            margin-top: 0.4rem;
        }
        .img-dim {
            font-size: 0.78rem;
            color: #666;
            text-align: center;
        }

        /* ── Sidebar model info ── */
        .model-info-box {
            background: #1a1d27;
            border-radius: 8px;
            padding: 0.8rem 1rem;
            border: 1px solid #2c2f3e;
            font-size: 0.82rem;
            color: #a0a0a0;
        }
        .model-status-ok  { color: #00c853; font-weight: 600; }
        .model-status-err { color: #ff4b4b; font-weight: 600; }

        /* ── Upload area placeholder ── */
        .upload-placeholder {
            text-align: center;
            padding: 3rem 1rem;
            color: #555;
            border: 2px dashed #2c2f3e;
            border-radius: 12px;
            margin-top: 1.5rem;
        }
        .upload-placeholder span {
            font-size: 4rem;
            display: block;
            margin-bottom: 0.5rem;
        }

        /* ── Divider ── */
        hr { border-color: #2c2f3e; }

        /* ── DataFrame table ── */
        .stDataFrame { background: #1a1d27; border-radius: 8px; }
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading detection model …")
def load_model():
    """Load the fine-tuned YOLOv8 model from models/best.pt.

    Uses Streamlit's cache_resource so the model is loaded once per session
    and reused across reruns.

    Returns:
        Loaded Ultralytics YOLO model object.

    Side-effects:
        Calls st.error / st.info / st.stop if the model file is missing or
        the ultralytics package is not installed.
    """
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError:
        st.error(
            "The `ultralytics` package is not installed.\n"
            "Run:  `pip install ultralytics`"
        )
        st.stop()
    
    # Try to load fine-tuned model, fallback to pretrained if not found
    if MODEL_PATH.exists():
        try:
            model = YOLO(str(MODEL_PATH))
            st.success("✅ Using fine-tuned pothole detection model")
            return model
        except Exception as exc:
            st.warning(f"Could not load fine-tuned model: {exc}. Using pretrained model instead.")
    
    # Fallback: use pretrained YOLOv8n (will auto-download)
    try:
        st.info(
            "⚠️ Fine-tuned model not found. Using pretrained YOLOv8-nano.\n\n"
            "For better accuracy, train the model locally:\n"
            "1. Download dataset from Kaggle\n"
            "2. Run: `python utils/preprocess.py`\n"
            "3. Run: `python train.py`"
        )
        model = YOLO("yolov8n.pt")  # Auto-downloads pretrained model
        return model
    except Exception as exc:
        st.error(f"Failed to load model: {exc}")
        st.stop()


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

def _pil_to_bgr(pil_image: Image.Image) -> np.ndarray:
    """Convert a PIL Image to a BGR NumPy array for OpenCV/YOLO.

    Args:
        pil_image: PIL Image object (any mode).

    Returns:
        BGR NumPy array with shape (H, W, 3).
    """
    # Ensure RGB before conversion
    rgb_array: np.ndarray = np.array(pil_image.convert("RGB"))
    bgr_array: np.ndarray = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    return bgr_array


def _bgr_to_rgb(bgr: np.ndarray) -> np.ndarray:
    """Convert BGR NumPy array to RGB for Streamlit display.

    Args:
        bgr: BGR image array.

    Returns:
        RGB image array.
    """
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _array_to_png_bytes(rgb_array: np.ndarray) -> bytes:
    """Encode an RGB NumPy array as PNG bytes for download.

    Args:
        rgb_array: RGB image (H, W, 3).

    Returns:
        PNG-encoded bytes.
    """
    pil_img = Image.fromarray(rgb_array.astype(np.uint8))
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def _render_sidebar(model_loaded: bool) -> tuple[float, float, bool, bool]:
    """Render sidebar controls and return user-selected parameters.

    Args:
        model_loaded: Whether the model was loaded successfully.

    Returns:
        Tuple of (conf_threshold, iou_threshold, show_conf_scores, show_overlay).
    """
    st.sidebar.markdown(f"## {APP_ICON} Detection Settings")
    st.sidebar.markdown("---")

    conf_threshold: float = st.sidebar.slider(
        label="Detection Confidence",
        min_value=SLIDER_MIN,
        max_value=SLIDER_MAX,
        value=DEFAULT_CONF,
        step=SLIDER_STEP,
        help="Minimum confidence score for a detection to be shown. "
             "Lower → more detections (possibly false positives). "
             "Higher → fewer but more certain detections.",
    )

    iou_threshold: float = st.sidebar.slider(
        label="IOU Threshold",
        min_value=SLIDER_MIN,
        max_value=SLIDER_MAX,
        value=DEFAULT_IOU,
        step=SLIDER_STEP,
        help="Intersection-over-Union threshold for Non-Maximum Suppression. "
             "Lower → overlapping boxes are merged more aggressively.",
    )

    st.sidebar.markdown("---")

    show_conf_scores: bool = st.sidebar.checkbox(
        label="Show confidence scores on boxes",
        value=True,
        help="Display the confidence percentage next to each bounding box.",
    )

    show_overlay: bool = st.sidebar.checkbox(
        label="Show stats overlay on image",
        value=True,
        help="Render a semi-transparent statistics panel in the top-left corner.",
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Model Info")

    model_status_html: str = (
        '<span class="model-status-ok">● Loaded</span>'
        if model_loaded
        else '<span class="model-status-err">● Not loaded</span>'
    )
    st.sidebar.markdown(
        f"""
        <div class="model-info-box">
            <b>Path:</b><br>
            <code>{MODEL_PATH}</code><br><br>
            <b>Status:</b> {model_status_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

    return conf_threshold, iou_threshold, show_conf_scores, show_overlay


# ---------------------------------------------------------------------------
# Metrics row
# ---------------------------------------------------------------------------

def _render_metrics(summary: dict) -> None:
    """Render the three metric cards below the image columns.

    Args:
        summary: Dict returned by get_detection_summary().
    """
    total:     int   = summary["total_potholes"]
    avg_conf:  float = summary["avg_confidence"]
    max_conf:  float = summary["max_confidence"]

    # Determine risk level
    if total == RISK_LOW_MAX:
        risk_label: str = "Low"
        risk_css: str   = "safe"
    elif total <= RISK_MEDIUM_MAX:
        risk_label = "Medium"
        risk_css   = "neutral"
    else:
        risk_label = "High"
        risk_css   = ""  # defaults to red

    col1, col2, col3 = st.columns(3)

    with col1:
        count_css = "" if total > 0 else "safe"
        st.markdown(
            f"""
            <div class="{CSS_METRIC_CARD}">
                <div class="metric-label">🚧 Potholes Detected</div>
                <div class="metric-value {count_css}">{total}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        avg_pct: str = f"{avg_conf * 100:.1f}%" if total > 0 else "—"
        st.markdown(
            f"""
            <div class="{CSS_METRIC_CARD}">
                <div class="metric-label">📊 Avg Confidence</div>
                <div class="metric-value neutral">{avg_pct}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            f"""
            <div class="{CSS_METRIC_CARD}">
                <div class="metric-label">⚠️ Risk Level</div>
                <div class="metric-value {risk_css}">{risk_label}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Severity alert
# ---------------------------------------------------------------------------

def _render_severity_alert(total_potholes: int) -> None:
    """Show a coloured alert banner based on pothole count.

    Args:
        total_potholes: Number of potholes detected.
    """
    if total_potholes == 0:
        st.success("✅ Road looks clear! No potholes detected.")
    elif total_potholes <= RISK_MEDIUM_MAX:
        st.warning(
            f"⚠️ Minor road damage detected — {total_potholes} pothole(s) found. "
            "Inspection recommended."
        )
    else:
        st.error(
            f"🚨 Severe road damage detected — {total_potholes} potholes found! "
            "Immediate maintenance required."
        )


# ---------------------------------------------------------------------------
# Detection details expander
# ---------------------------------------------------------------------------

def _render_detection_details(summary: dict, img_shape: tuple[int, int]) -> None:
    """Render an expandable table of per-detection bounding box data.

    Args:
        summary:   Dict returned by get_detection_summary().
        img_shape: (height, width) of the analysed image.
    """
    detections: list[dict] = summary.get("detections", [])

    with st.expander("View Detection Details", expanded=False):
        if not detections:
            st.info("No potholes detected in this image.")
            return

        img_h, img_w = img_shape

        rows: list[dict] = []
        for det in detections:
            rows.append({
                "#":            det["index"],
                "Confidence":   f"{det['confidence'] * 100:.1f}%",
                "X1 (px)":      det["x1"],
                "Y1 (px)":      det["y1"],
                "X2 (px)":      det["x2"],
                "Y2 (px)":      det["y2"],
                "Width (px)":   det["width"],
                "Height (px)":  det["height"],
                "Area (px²)":   det["width"] * det["height"],
                "% of Image":   f"{(det['width'] * det['height']) / (img_w * img_h) * 100:.2f}%",
            })

        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------

def main() -> None:
    """Entry point for the Streamlit application.

    Orchestrates the full UI: header, sidebar, file uploader, inference,
    result display, metrics, severity alert, download, and detection details.
    """
    # ---- CSS ----
    _inject_css()

    # ---- Load model (cached) ----
    model = load_model()
    model_loaded: bool = model is not None

    # ---- Sidebar ----
    conf_threshold, iou_threshold, show_conf_scores, show_overlay = _render_sidebar(model_loaded)

    # ---- Header ----
    st.markdown(
        f"""
        <div class="app-header">
            <h1>{APP_ICON} {APP_TITLE}</h1>
            <p>{APP_SUBTITLE}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")

    # ---- File uploader ----
    uploaded_file = st.file_uploader(
        label="Upload Road Image",
        type=SUPPORTED_FORMATS,
        help="Upload a road image (JPG, JPEG, or PNG) to detect potholes.",
        label_visibility="visible",
    )

    # ---- No image state ----
    if uploaded_file is None:
        st.markdown(
            """
            <div class="upload-placeholder">
                <span>🛣️</span>
                <b>No image uploaded yet</b><br><br>
                <ol style="text-align:left; display:inline-block;">
                    <li>Use the file uploader above to select a road image.</li>
                    <li>Adjust confidence and IOU thresholds in the sidebar.</li>
                    <li>View the detection result and download the annotated image.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # ---- Process uploaded image ----
    try:
        pil_image: Image.Image = Image.open(uploaded_file).convert("RGB")
    except Exception as exc:
        st.error(f"Could not open the uploaded image: {exc}")
        return

    bgr_image: np.ndarray = _pil_to_bgr(pil_image)
    img_h, img_w = bgr_image.shape[:2]

    # ---- Two-column layout ----
    col_orig, col_result = st.columns(2, gap="medium")

    with col_orig:
        st.markdown('<p class="img-caption"><b>Original Image</b></p>', unsafe_allow_html=True)
        st.image(pil_image, use_container_width=True)
        st.markdown(
            f'<p class="img-dim">{img_w} × {img_h} px &nbsp;|&nbsp; {uploaded_file.name}</p>',
            unsafe_allow_html=True,
        )

    with col_result:
        st.markdown('<p class="img-caption"><b>Detection Result</b></p>', unsafe_allow_html=True)

        # Run inference
        try:
            results = model(
                bgr_image,
                conf=conf_threshold,
                iou=iou_threshold,
                verbose=False,
            )
        except Exception as exc:
            st.error(f"Inference failed: {exc}")
            return

        # Build summary dict
        summary: dict = get_detection_summary(results)

        # Draw bounding boxes
        try:
            annotated_bgr: np.ndarray = draw_detections(
                bgr_image,
                results,
                show_labels=True,
                show_confidence=show_conf_scores,
            )
        except Exception as exc:
            st.error(f"Failed to draw detections: {exc}")
            return

        # Optionally overlay stats panel
        if show_overlay:
            try:
                annotated_bgr = overlay_stats(annotated_bgr, summary)
            except Exception as exc:
                st.warning(f"Stats overlay failed (continuing without it): {exc}")

        # Convert to RGB for display
        annotated_rgb: np.ndarray = _bgr_to_rgb(annotated_bgr)

        st.image(annotated_rgb, use_container_width=True)
        st.markdown(
            f'<p class="img-dim">'
            f'Conf ≥ {conf_threshold:.2f} &nbsp;|&nbsp; IOU = {iou_threshold:.2f}'
            f'</p>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # ---- Metrics row ----
    _render_metrics(summary)

    st.markdown("<br>", unsafe_allow_html=True)

    # ---- Severity alert ----
    _render_severity_alert(summary["total_potholes"])

    st.markdown("---")

    # ---- Download section ----
    try:
        png_bytes: bytes = _array_to_png_bytes(annotated_rgb)
        st.download_button(
            label="⬇️ Download Detection Result",
            data=png_bytes,
            file_name=DOWNLOAD_FILENAME,
            mime="image/png",
            use_container_width=False,
        )
    except Exception as exc:
        st.error(f"Could not prepare download: {exc}")

    st.markdown("---")

    # ---- Detection details ----
    _render_detection_details(summary, (img_h, img_w))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()
