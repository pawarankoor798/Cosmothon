from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

# -----------------------------------------------------------------------------
# Page Config & Custom Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Exoplanet Transit Vetting Lab",
    page_icon="🪐",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; }
    .verdict-planet {
        background: linear-gradient(135deg, rgba(16,185,129,0.18), rgba(6,95,70,0.28));
        border: 1px solid rgba(16,185,129,0.55);
        border-radius: 12px;
        padding: 1.1rem 1.3rem;
    }
    .verdict-fp {
        background: linear-gradient(135deg, rgba(244,63,94,0.18), rgba(136,19,55,0.28));
        border: 1px solid rgba(244,63,94,0.55);
        border-radius: 12px;
        padding: 1.1rem 1.3rem;
    }
    .badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(99,102,241,0.18);
        border: 1px solid rgba(99,102,241,0.45);
        margin-right: 0.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

DEFAULT_BUNDLE_PATH = Path("artifacts/exoplanet_bundle.joblib")

FEATURE_LABELS: dict[str, tuple[str, str]] = {
    "mission": ("Mission", "Space telescope mission (Kepler, TESS, or K2)"),
    "cadence": ("Cadence", "Photometric observation sampling cadence"),
    "fp_flag_not_transit": ("FP Flag: Not Transit-Like", "Kepler vetting flag: light curve shape inconsistent with planetary transit"),
    "fp_flag_stellar": ("FP Flag: Stellar Eclipse", "Kepler vetting flag: secondary eclipse or V-shape indicates eclipsing binary"),
    "fp_flag_centroid": ("FP Flag: Centroid Offset", "Kepler vetting flag: photocenter shifts during transit (background star)"),
    "fp_flag_ephemeris": ("FP Flag: Ephemeris Match", "Kepler vetting flag: matches period/epoch of a known contaminating source"),
    "period_days": ("Orbital Period (days)", "Time between consecutive transits"),
    "epoch_bjd": ("Transit Epoch (BJD)", "Barycentric Julian Date of first detected transit midpoint"),
    "duration_hrs": ("Transit Duration (hrs)", "Total duration of the transit dip"),
    "depth_ppm": ("Transit Depth (ppm)", "Fractional flux drop in parts per million"),
    "planet_radius_earth": ("Planet Radius (R⊕)", "Estimated planetary radius in Earth radii"),
    "teff": ("Stellar Teff (K)", "Host star effective surface temperature in Kelvin"),
    "logg": ("Stellar log(g)", "Host star surface gravity (log10 cm/s²)"),
    "radius": ("Stellar Radius (R☉)", "Host star radius in Solar radii"),
    "mass": ("Stellar Mass (M☉)", "Host star mass in Solar masses"),
    "metallicity": ("Metallicity [Fe/H]", "Host star iron-to-hydrogen abundance ratio"),
    "kepmag": ("Magnitude (KepMag)", "Apparent brightness magnitude in the Kepler/TESS bandpass"),
    "cdpp_3hr": ("CDPP 3-hr Noise (ppm)", "Combined Differential Photometric Precision over 3 hours"),
    "n_planets_in_system": ("Planets in System", "Number of detected threshold-crossing events around the host star"),
    "ra": ("Right Ascension (deg)", "Celestial longitude coordinate"),
    "dec": ("Declination (deg)", "Celestial latitude coordinate"),
    "has_transit_params": ("Has Transit Params", "Indicator whether catalog transit parameters were available"),
    "flux_raw_len": ("Raw Flux Length", "Number of raw light curve cadences"),
    "flux_global_len": ("Global View Length", "Number of bins in global phase-folded flux view"),
    "flux_local_len": ("Local View Length", "Number of bins in zoomed local transit flux view"),
    "flux_folded_len": ("Folded Flux Length", "Number of bins in odd/even phase-folded flux view"),
}

FP_FLAG_COLS = [
    "fp_flag_not_transit",
    "fp_flag_stellar",
    "fp_flag_centroid",
    "fp_flag_ephemeris",
]

TRANSIT_COLS = [
    "period_days",
    "duration_hrs",
    "depth_ppm",
    "planet_radius_earth",
    "epoch_bjd",
    "n_planets_in_system",
    "has_transit_params",
]

STELLAR_COLS = [
    "teff",
    "logg",
    "radius",
    "mass",
    "metallicity",
    "kepmag",
    "cdpp_3hr",
    "ra",
    "dec",
]


# -----------------------------------------------------------------------------
# Data & Model Loading Helpers
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading exoplanet model bundle...")
def load_bundle_from_path(path_str: str) -> dict[str, Any]:
    return joblib.load(path_str)


@st.cache_resource(show_spinner="Loading uploaded model bundle...")
def load_bundle_from_bytes(raw_bytes: bytes) -> dict[str, Any]:
    return joblib.load(io.BytesIO(raw_bytes))

    
def clean_feature_name(raw_name: str) -> str:
    cleaned = raw_name.replace("num__", "").replace("cat__", "")
    if cleaned in FEATURE_LABELS:
        return FEATURE_LABELS[cleaned][0]
    return cleaned


def predict_planet_prob(pipe: Any, X: pd.DataFrame, pos_label: str = "PLANET") -> np.ndarray:
    classes = list(pipe.named_steps["model"].classes_)
    pos_idx = classes.index(pos_label)
    return pipe.predict_proba(X)[:, pos_idx]


def compute_local_attributions(
    pipe: Any,
    row_df: pd.DataFrame,
    feature_stats: dict[str, dict[str, Any]],
    feature_columns: list[str],
    pos_label: str = "PLANET",
) -> pd.DataFrame:
    """
    Fast, dependency-free local attribution:
    Replaces each feature with its training baseline (median/mode) one at a time
    and measures ΔP(PLANET) = P(original) - P(with feature at baseline).
    """
    base_prob = float(predict_planet_prob(pipe, row_df, pos_label)[0])
    batch_rows = []
    tested_cols = []

    for col in feature_columns:
        stats = feature_stats[col]
        baseline_val = stats["median"] if stats["type"] == "numeric" else stats["mode"]
        modified = row_df.iloc[0].copy()
        modified[col] = baseline_val
        batch_rows.append(modified)
        tested_cols.append(col)

    batch_df = pd.DataFrame(batch_rows, columns=feature_columns)
    perturbed_probs = predict_planet_prob(pipe, batch_df, pos_label)
    deltas = base_prob - perturbed_probs

    imp_df = pd.DataFrame(
        {
            "feature": tested_cols,
            "label": [FEATURE_LABELS.get(c, (c, ""))[0] for c in tested_cols],
            "delta_prob": deltas,
            "abs_delta": np.abs(deltas),
            "current_value": [row_df.iloc[0][c] for c in tested_cols],
        }
    ).sort_values("abs_delta", ascending=False)
    return imp_df


def simulate_transit_curve(period_days: float, duration_hrs: float, depth_ppm: float) -> tuple[np.ndarray, np.ndarray]:
    """Generate an educational synthetic phase-folded trapezoid transit curve."""
    period = max(float(period_days) if pd.notna(period_days) else 10.0, 0.2)
    duration_days = max(float(duration_hrs) if pd.notna(duration_hrs) else 3.0, 0.2) / 24.0
    depth = np.clip((float(depth_ppm) if pd.notna(depth_ppm) else 1000.0) / 1e6, 1e-5, 0.25)

    half_dur_phase = np.clip((duration_days / period) / 2.0, 0.015, 0.25)
    window = min(0.5, max(0.15, half_dur_phase * 5.0))
    phase = np.linspace(-window, window, 201)
    flux = np.ones_like(phase)

    ingress = half_dur_phase * 0.2
    in_flat = np.abs(phase) <= (half_dur_phase - ingress)
    in_slope = (np.abs(phase) > (half_dur_phase - ingress)) & (np.abs(phase) < half_dur_phase)

    flux[in_flat] = 1.0 - depth
    flux[in_slope] = 1.0 - depth * (half_dur_phase - np.abs(phase[in_slope])) / max(ingress, 1e-6)

    rng = np.random.default_rng(42)
    noise = rng.normal(0, depth * 0.06, size=phase.size)
    return phase, flux + noise


def apply_plotly_theme(fig: go.Figure, height: int = 400) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.35)",
        margin=dict(l=20, r=20, t=48, b=20),
        font=dict(size=13),
    )
    return fig


# -----------------------------------------------------------------------------
# Sidebar: Bundle Loader & Global Controls
# -----------------------------------------------------------------------------
with st.sidebar:
    st.title("🪐 Exoplanet Vetting")
    st.caption("Kepler · TESS · K2 Transit Classifier")

    bundle: dict[str, Any] | None = None
    if DEFAULT_BUNDLE_PATH.exists():
        bundle = load_bundle_from_path(str(DEFAULT_BUNDLE_PATH))
        st.success("Model bundle loaded", icon="✅")
    else:
        st.warning("`artifacts/exoplanet_bundle.joblib` not found.")
        uploaded_bundle = st.file_uploader(
            "Upload exported `.joblib` bundle",
            type=["joblib"],
            help="Run the Step 1 export cell at the end of your notebook to generate this file.",
        )
        if uploaded_bundle is not None:
            bundle = load_bundle_from_bytes(uploaded_bundle.getvalue())
            st.success("Uploaded bundle loaded", icon="✅")

    if bundle is None:
        st.stop()

    st.divider()
    model_names = list(bundle["models"].keys())
    selected_model_name = st.radio(
        "Active Classifier",
        options=model_names,
        index=0,
        help="Switch between the hyperparameter-tuned and baseline Random Forest pipelines.",
    )
    active_model = bundle["models"][selected_model_name]

    threshold = st.slider(
        "Planet Decision Threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.01,
        help="Candidates with P(PLANET) ≥ threshold are classified as PLANET.",
    )

    st.divider()
    summary = bundle["dataset_summary"]
    st.markdown("**Dataset Split (Binary Vetting)**")
    st.caption(
        f"• Train: **{summary['train_binary']:,}** ({summary['train_planets']:,} Planet / {summary['train_fp']:,} FP)\n"
        f"• Test: **{summary['test_binary']:,}** ({summary['test_planets']:,} Planet / {summary['test_fp']:,} FP)\n"
        f"• Excluded `NO_SIGNAL` rows from raw dataset."
    )

    with st.expander("Tuned RF Best Hyperparameters"):
        for k, v in bundle["best_params"].items():
            st.text(f"{k.replace('model__', '')}: {v}")


# -----------------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------------
st.markdown(
    """
    <span class="badge">Random Forest Pipeline</span>
    <span class="badge">Multi-Mission (Kepler · TESS · K2)</span>
    <span class="badge">PLANET vs FALSE_POSITIVE</span>
    """,
    unsafe_allow_html=True,
)
st.title("Exoplanet Transit Detection & Vetting Studio")
st.caption(
    "Interactive evaluation, real-time candidate vetting, light curve inspection, and error diagnostics "
    "for the `bingbangboom/exoplanet-transit-detection` Random Forest classifier."
)

# Shared references
test_eval_df: pd.DataFrame = bundle["test_eval_df"]
feature_columns: list[str] = bundle["feature_columns"]
feature_stats: dict[str, dict[str, Any]] = bundle["feature_stats"]
sample_stars: list[dict[str, Any]] = bundle["sample_stars"]
prob_col = "prob_tuned" if "Tuned" in selected_model_name else "prob_untuned"
y_true_bin = (test_eval_df["actual"] == "PLANET").astype(int).values
y_prob_active = test_eval_df[prob_col].values
y_pred_bin = (y_prob_active >= threshold).astype(int)

tab_overview, tab_predict, tab_batch, tab_diagnostics = st.tabs(
    [
        "📊 Overview & Threshold Lab",
        "🔭 Candidate Inspector",
        "📂 Batch Screening",
        "🧠 Diagnostics & Insights",
    ]
)

# =============================================================================
# TAB 1: Executive Overview & Threshold Lab
# =============================================================================
with tab_overview:
    acc = accuracy_score(y_true_bin, y_pred_bin)
    wf1 = f1_score(y_true_bin, y_pred_bin, average="weighted")
    auc = roc_auc_score(y_true_bin, y_prob_active)
    ap = average_precision_score(y_true_bin, y_prob_active)
    prec_p = precision_score(y_true_bin, y_pred_bin, zero_division=0)
    rec_p = recall_score(y_true_bin, y_pred_bin, zero_division=0)

    # Compare against the other model at the same threshold
    other_prob_col = "prob_untuned" if prob_col == "prob_tuned" else "prob_tuned"
    y_prob_other = test_eval_df[other_prob_col].values
    y_pred_other = (y_prob_other >= threshold).astype(int)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Test Accuracy", f"{acc:.2%}", f"{(acc - accuracy_score(y_true_bin, y_pred_other))*100:+.2f}% vs alt")
    c2.metric("Weighted F1", f"{wf1:.4f}", f"{(wf1 - f1_score(y_true_bin, y_pred_other, average='weighted')):+.4f} vs alt")
    c3.metric("ROC-AUC", f"{auc:.4f}", f"{(auc - roc_auc_score(y_true_bin, y_prob_other)):+.4f} vs alt")
    c4.metric("Planet Precision", f"{prec_p:.2%}", help="Share of predicted planets that are true planets")
    c5.metric("Planet Recall", f"{rec_p:.2%}", help="Share of true planets recovered at this threshold")

    st.markdown("---")

    col_cm, col_roc = st.columns([1, 1.25])

    with col_cm:
        st.subheader(f"Confusion Matrix (Threshold = {threshold:.2f})")
        cm = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1])
        cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100
        labels_cm = ["FALSE_POSITIVE", "PLANET"]
        annotations = [[f"{cm[i, j]}<br>({cm_pct[i, j]:.1f}%)" for j in range(2)] for i in range(2)]

        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=labels_cm,
                y=labels_cm,
                text=annotations,
                texttemplate="%{text}",
                textfont={"size": 15},
                colorscale="Blues",
                showscale=False,
            )
        )
        fig_cm.update_layout(
            xaxis_title="Predicted Label",
            yaxis_title="True Label",
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(apply_plotly_theme(fig_cm, height=390), width="stretch")

    with col_roc:
        curve_mode = st.segmented_control(
            "Evaluation Curve",
            options=["ROC Curve", "Precision-Recall Curve"],
            default="ROC Curve",
        )
        if curve_mode == "ROC Curve":
            fpr_t, tpr_t, _ = roc_curve(y_true_bin, test_eval_df["prob_tuned"].values)
            fpr_u, tpr_u, _ = roc_curve(y_true_bin, test_eval_df["prob_untuned"].values)

            # Operating point at active threshold
            tn, fp, fn, tp = cm.ravel()
            op_fpr = fp / max(fp + tn, 1)
            op_tpr = tp / max(tp + fn, 1)

            fig_curve = go.Figure()
            fig_curve.add_trace(
                go.Scatter(
                    x=fpr_t,
                    y=tpr_t,
                    mode="lines",
                    name=f"Tuned RF (AUC={roc_auc_score(y_true_bin, test_eval_df['prob_tuned']):.4f})",
                    line=dict(color="#38bdf8", width=2.5),
                )
            )
            fig_curve.add_trace(
                go.Scatter(
                    x=fpr_u,
                    y=tpr_u,
                    mode="lines",
                    name=f"Untuned RF (AUC={roc_auc_score(y_true_bin, test_eval_df['prob_untuned']):.4f})",
                    line=dict(color="#a78bfa", width=2, dash="dot"),
                )
            )
            fig_curve.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Random Chance",
                    line=dict(color="#64748b", dash="dash"),
                )
            )
            fig_curve.add_trace(
                go.Scatter(
                    x=[op_fpr],
                    y=[op_tpr],
                    mode="markers",
                    name=f"Active Point (t={threshold:.2f})",
                    marker=dict(color="#f43f5e", size=13, line=dict(color="white", width=2)),
                )
            )
            fig_curve.update_layout(
                title="ROC Curve Comparison",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate (Recall)",
                legend=dict(x=0.48, y=0.05),
            )
        else:
            p_t, r_t, _ = precision_recall_curve(y_true_bin, test_eval_df["prob_tuned"].values)
            p_u, r_u, _ = precision_recall_curve(y_true_bin, test_eval_df["prob_untuned"].values)

            fig_curve = go.Figure()
            fig_curve.add_trace(
                go.Scatter(
                    x=r_t,
                    y=p_t,
                    mode="lines",
                    name=f"Tuned RF (AP={average_precision_score(y_true_bin, test_eval_df['prob_tuned']):.4f})",
                    line=dict(color="#38bdf8", width=2.5),
                )
            )
            fig_curve.add_trace(
                go.Scatter(
                    x=r_u,
                    y=p_u,
                    mode="lines",
                    name=f"Untuned RF (AP={average_precision_score(y_true_bin, test_eval_df['prob_untuned']):.4f})",
                    line=dict(color="#a78bfa", width=2, dash="dot"),
                )
            )
            fig_curve.add_trace(
                go.Scatter(
                    x=[rec_p],
                    y=[prec_p],
                    mode="markers",
                    name=f"Active Point (t={threshold:.2f})",
                    marker=dict(color="#f43f5e", size=13, line=dict(color="white", width=2)),
                )
            )
            fig_curve.update_layout(
                title="Precision-Recall Curve (Positive = PLANET)",
                xaxis_title="Recall",
                yaxis_title="Precision",
                legend=dict(x=0.05, y=0.08),
            )
        st.plotly_chart(apply_plotly_theme(fig_curve, height=390), width="stretch")

    col_hist, col_rep = st.columns([1.3, 1])

    with col_hist:
        st.subheader("Predicted Probability Separation")
        fig_hist = px.histogram(
            test_eval_df,
            x=prob_col,
            color="actual",
            nbins=40,
            barmode="overlay",
            opacity=0.72,
            color_discrete_map={"PLANET": "#10b981", "FALSE_POSITIVE": "#f43f5e"},
            labels={prob_col: "Predicted P(PLANET)", "actual": "True Disposition"},
        )
        fig_hist.add_vline(
            x=threshold,
            line_dash="dash",
            line_color="#fbbf24",
            annotation_text=f"Threshold {threshold:.2f}",
        )
        st.plotly_chart(apply_plotly_theme(fig_hist, height=330), width="stretch")

    with col_rep:
        st.subheader("Class-Level Metrics")
        report_rows = [
            {
                "Class": "FALSE_POSITIVE",
                "Precision": precision_score(1 - y_true_bin, 1 - y_pred_bin, zero_division=0),
                "Recall": recall_score(1 - y_true_bin, 1 - y_pred_bin, zero_division=0),
                "F1-Score": f1_score(1 - y_true_bin, 1 - y_pred_bin, zero_division=0),
                "Support": int((y_true_bin == 0).sum()),
            },
            {
                "Class": "PLANET",
                "Precision": prec_p,
                "Recall": rec_p,
                "F1-Score": f1_score(y_true_bin, y_pred_bin, zero_division=0),
                "Support": int((y_true_bin == 1).sum()),
            },
        ]
        st.dataframe(
            pd.DataFrame(report_rows).style.format(
                {"Precision": "{:.3f}", "Recall": "{:.3f}", "F1-Score": "{:.3f}"}
            ),
            width="stretch",
            hide_index=True,
        )
        st.info(
            "**Threshold Tip:** Raising the threshold above `0.65` prioritizes high-purity planet "
            "follow-up lists (fewer telescope hours wasted on false positives), while lowering it below "
            "`0.35` maximizes planet recall for broad candidate triage."
        )


# =============================================================================
# TAB 2: Single Candidate Inspector & Light Curve Viewer
# =============================================================================
with tab_predict:
    # Build helpful presets from real held-out test stars
    if "active_star" not in st.session_state:
        st.session_state.active_star = sample_stars[0]

    def _find_preset(kind: str) -> dict[str, Any]:
        if kind == "Confirmed Planet (High Confidence)":
            candidates = [s for s in sample_stars if s["actual"] == "PLANET" and s["prob_tuned"] > 0.92]
        elif kind == "False Positive (High Confidence)":
            candidates = [s for s in sample_stars if s["actual"] == "FALSE_POSITIVE" and s["prob_tuned"] < 0.08]
        elif kind == "Borderline / Ambiguous Star":
            candidates = sorted(sample_stars, key=lambda s: abs(s["prob_tuned"] - 0.50))[:20]
        elif kind == "TESS Candidate":
            candidates = [s for s in sample_stars if str(s.get("mission", "")).lower() == "tess"]
        else:
            candidates = sample_stars
        return candidates[0] if candidates else sample_stars[0]

    p_col1, p_col2, p_col3 = st.columns([2.2, 1, 1])
    with p_col1:
        preset_choice = st.selectbox(
            "Load a Real Held-Out Test Star",
            options=[
                "Confirmed Planet (High Confidence)",
                "False Positive (High Confidence)",
                "Borderline / Ambiguous Star",
                "TESS Candidate",
            ],
        )
    with p_col2:
        st.write("")
        if st.button("Apply Preset", width="stretch"):
            st.session_state.active_star = _find_preset(preset_choice)
    with p_col3:
        st.write("")
        if st.button("🎲 Random Test Star", width="stretch"):
            rng_idx = int(np.random.default_rng().integers(0, len(sample_stars)))
            st.session_state.active_star = sample_stars[rng_idx]

    star = st.session_state.active_star
    star_label = star.get("kepoi_name") or f"Star ID {star.get('star_id', 'Custom')}"
    st.caption(
        f"Loaded reference: **{star_label}** · Mission: **{str(star.get('mission', 'N/A')).upper()}** · "
        f"Ground Truth: **{star.get('actual', 'Unknown')}** *(you can modify any parameter below to run what-if scenarios)*"
    )

    input_col, output_col = st.columns([1.05, 1.25], gap="large")

    user_inputs: dict[str, Any] = {}

    with input_col:
        st.subheader("Candidate Parameters")

        # 1. Mission & Kepler Vetting Flags
        with st.expander("🛰️ Mission & Vetting Flags (Top Predictors)", expanded=True):
            c_cat1, c_cat2 = st.columns(2)
            for idx, col in enumerate(bundle["cat_cols"]):
                stats = feature_stats[col]
                opts = stats["options"]
                curr = str(star.get(col, stats["mode"]))
                default_i = opts.index(curr) if curr in opts else 0
                target_container = c_cat1 if idx % 2 == 0 else c_cat2
                user_inputs[col] = target_container.selectbox(
                    FEATURE_LABELS.get(col, (col, ""))[0],
                    options=opts,
                    index=default_i,
                    help=FEATURE_LABELS.get(col, (col, ""))[1],
                )

            st.caption(
                "Vetting flags are missing in ~65% of the dataset (mainly TESS/K2). "
                "Select **Unknown (NaN)** to mirror unvetted non-Kepler stars."
            )
            f_cols = st.columns(2)
            flag_map = {"Unknown (NaN)": np.nan, "0 — Clear": 0.0, "1 — Flagged": 1.0}
            flag_options = list(flag_map.keys())
            for i, col in enumerate(FP_FLAG_COLS):
                if col not in feature_columns:
                    continue
                raw_val = star.get(col, np.nan)
                if pd.isna(raw_val):
                    default_opt = "Unknown (NaN)"
                elif float(raw_val) >= 0.5:
                    default_opt = "1 — Flagged"
                else:
                    default_opt = "0 — Clear"
                chosen = f_cols[i % 2].selectbox(
                    FEATURE_LABELS[col][0],
                    options=flag_options,
                    index=flag_options.index(default_opt),
                    help=FEATURE_LABELS[col][1],
                )
                user_inputs[col] = flag_map[chosen]

        # 2. Transit Geometry
        with st.expander("🌗 Transit Geometry", expanded=True):
            t_cols = st.columns(2)
            t_present = [c for c in TRANSIT_COLS if c in feature_columns]
            for i, col in enumerate(t_present):
                stats = feature_stats[col]
                raw_val = star.get(col, stats["median"])
                val = stats["median"] if pd.isna(raw_val) else float(raw_val)
                user_inputs[col] = t_cols[i % 2].number_input(
                    FEATURE_LABELS.get(col, (col, ""))[0],
                    value=float(val),
                    format="%.4f" if abs(val) < 100 else "%.2f",
                    help=FEATURE_LABELS.get(col, (col, ""))[1],
                )

        # 3. Host Star & Metadata
        with st.expander("✨ Host Star & Flux Metadata", expanded=False):
            remaining_num = [
                c for c in bundle["num_cols"]
                if c not in FP_FLAG_COLS and c not in TRANSIT_COLS
            ]
            s_cols = st.columns(2)
            for i, col in enumerate(remaining_num):
                stats = feature_stats[col]
                raw_val = star.get(col, stats["median"])
                val = stats["median"] if pd.isna(raw_val) else float(raw_val)
                user_inputs[col] = s_cols[i % 2].number_input(
                    FEATURE_LABELS.get(col, (col, ""))[0],
                    value=float(val),
                    format="%.3f",
                    help=FEATURE_LABELS.get(col, (col, ""))[1],
                )

    # Assemble single-row dataframe in exact pipeline column order
    X_single = pd.DataFrame([{c: user_inputs.get(c, np.nan) for c in feature_columns}], columns=feature_columns)
    prob_active = float(predict_planet_prob(active_model, X_single)[0])
    other_model_name = [m for m in model_names if m != selected_model_name][0]
    prob_other = float(predict_planet_prob(bundle["models"][other_model_name], X_single)[0])
    is_planet = prob_active >= threshold
    verdict_text = "PLANET CANDIDATE" if is_planet else "FALSE POSITIVE"

    with output_col:
        st.subheader("Live Inference & Explanation")

        # Verdict Banner
        banner_cls = "verdict-planet" if is_planet else "verdict-fp"
        icon = "🪐" if is_planet else "⚠️"
        agreement = "✅ Both models agree" if (prob_other >= threshold) == is_planet else "⚡ Models disagree at this threshold"
        st.markdown(
            f"""
            <div class="{banner_cls}">
                <div style="font-size:0.85rem; opacity:0.85;">{selected_model_name} · Threshold {threshold:.2f}</div>
                <div style="font-size:1.65rem; font-weight:700; margin:0.15rem 0;">{icon} {verdict_text}</div>
                <div style="font-size:0.95rem;">
                    P(PLANET) = <b>{prob_active:.2%}</b> &nbsp;|&nbsp;
                    {other_model_name}: <b>{prob_other:.2%}</b> ({agreement})
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Confidence Gauge
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=prob_active * 100,
                number={"suffix": "%", "valueformat": ".1f"},
                title={"text": "Planet Probability"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#10b981" if is_planet else "#f43f5e"},
                    "steps": [
                        {"range": [0, threshold * 100], "color": "rgba(244,63,94,0.18)"},
                        {"range": [threshold * 100, 100], "color": "rgba(16,185,129,0.18)"},
                    ],
                    "threshold": {
                        "line": {"color": "#fbbf24", "width": 3},
                        "thickness": 0.85,
                        "value": threshold * 100,
                    },
                },
            )
        )
        st.plotly_chart(apply_plotly_theme(fig_gauge, height=235), width="stretch")

        # Light Curve Viewer (real folded curve if available, else simulated from transit params)
        st.markdown("**Phase-Folded Transit Light Curve**")
        has_real_flux = bool(star.get("flux_global")) or bool(star.get("flux_local"))
        lc_view = st.segmented_control(
            "Light Curve Source",
            options=["Real Local Zoom", "Real Global View", "Odd vs Even Check", "Simulated from Sliders"],
            default="Real Local Zoom" if has_real_flux else "Simulated from Sliders",
            label_visibility="collapsed",
        )

        fig_lc = go.Figure()
        if lc_view == "Real Local Zoom" and star.get("flux_local"):
            y_lc = np.asarray(star["flux_local"], dtype=float)
            x_lc = np.linspace(-1.0, 1.0, len(y_lc))
            fig_lc.add_trace(go.Scatter(x=x_lc, y=y_lc, mode="lines+markers", marker=dict(size=4, color="#38bdf8"), name="Local Transit"))
            fig_lc.update_layout(title="Real Local Phase-Folded Flux", xaxis_title="Normalized Local Phase", yaxis_title="Relative Flux")
        elif lc_view == "Real Global View" and star.get("flux_global"):
            y_lc = np.asarray(star["flux_global"], dtype=float)
            x_lc = np.linspace(-0.5, 0.5, len(y_lc))
            fig_lc.add_trace(go.Scatter(x=x_lc, y=y_lc, mode="lines", line=dict(color="#818cf8", width=2), name="Global Orbit"))
            fig_lc.update_layout(title="Real Global Phase-Folded Flux", xaxis_title="Orbital Phase", yaxis_title="Relative Flux")
        elif lc_view == "Odd vs Even Check" and star.get("flux_odd") and star.get("flux_even"):
            y_odd = np.asarray(star["flux_odd"], dtype=float)
            y_even = np.asarray(star["flux_even"], dtype=float)
            fig_lc.add_trace(go.Scatter(x=np.linspace(-1, 1, len(y_odd)), y=y_odd, mode="lines", name="Odd Transits", line=dict(color="#38bdf8")))
            fig_lc.add_trace(go.Scatter(x=np.linspace(-1, 1, len(y_even)), y=y_even, mode="lines", name="Even Transits", line=dict(color="#f472b6", dash="dot")))
            fig_lc.update_layout(
                title="Odd vs. Even Transit Depth Check (Divergence suggests Eclipsing Binary)",
                xaxis_title="Normalized Phase",
                yaxis_title="Relative Flux",
            )
        else:
            x_sim, y_sim = simulate_transit_curve(
                user_inputs.get("period_days", 10.0),
                user_inputs.get("duration_hrs", 3.0),
                user_inputs.get("depth_ppm", 1000.0),
            )
            fig_lc.add_trace(go.Scatter(x=x_sim, y=y_sim, mode="lines", line=dict(color="#34d399", width=2), name="Simulated Transit"))
            fig_lc.update_layout(
                title="Simulated Phase-Folded Transit (Driven by Period, Duration & Depth)",
                xaxis_title="Orbital Phase",
                yaxis_title="Normalized Flux",
            )
        st.plotly_chart(apply_plotly_theme(fig_lc, height=270), width="stretch")

        # Per-Prediction Local Feature Attribution
        st.markdown("**Why This Verdict? (Top Local Feature Shifts vs. Training Baseline)**")
        attr_df = compute_local_attributions(active_model, X_single, feature_stats, feature_columns).head(8)
        attr_df = attr_df.iloc[::-1]
        colors = ["#10b981" if d >= 0 else "#f43f5e" for d in attr_df["delta_prob"]]
        fig_attr = go.Figure(
            go.Bar(
                x=attr_df["delta_prob"] * 100,
                y=attr_df["label"],
                orientation="h",
                marker_color=colors,
                text=[f"{v*100:+.1f}%" for v in attr_df["delta_prob"]],
                textposition="outside",
            )
        )
        fig_attr.update_layout(
            xaxis_title="Δ P(PLANET) Percentage Points (+ pushes toward Planet, − toward False Positive)",
            yaxis_title="",
        )
        st.plotly_chart(apply_plotly_theme(fig_attr, height=300), width="stretch")


# =============================================================================
# TAB 3: Batch Screening & CSV Upload
# =============================================================================
with tab_batch:
    st.subheader("Bulk Candidate Triage")
    st.caption(
        "Upload a CSV containing any subset of the 26 model features (missing columns are automatically imputed by the pipeline), "
        "or download a sample template from the held-out test set."
    )

    b_col1, b_col2 = st.columns([1.8, 1])
    with b_col1:
        uploaded_csv = st.file_uploader("Upload Candidate Catalog (.csv)", type=["csv"])
    with b_col2:
        sample_csv_df = test_eval_df[feature_columns].head(50)
        st.write("")
        st.download_button(
            "⬇️ Download 50-Star Sample CSV",
            data=sample_csv_df.to_csv(index=False).encode("utf-8"),
            file_name="exoplanet_sample_candidates.csv",
            mime="text/csv",
            width="stretch",
        )

    if uploaded_csv is not None:
        raw_batch_df = pd.read_csv(uploaded_csv)
        source_note = f"Uploaded file (`{uploaded_csv.name}`)"
    else:
        raw_batch_df = test_eval_df[["star_id", "kepoi_name", "actual"] + feature_columns].head(200).copy()
        source_note = "Previewing first 200 stars from the held-out test set"

    # Align columns safely for the pipeline
    X_batch = pd.DataFrame(index=raw_batch_df.index)
    missing_cols = []
    for col in feature_columns:
        if col in raw_batch_df.columns:
            X_batch[col] = raw_batch_df[col]
        else:
            X_batch[col] = np.nan
            missing_cols.append(col)

    if missing_cols:
        st.info(f"Missing columns imputed automatically by the pipeline: `{', '.join(missing_cols[:8])}`" + (" ..." if len(missing_cols) > 8 else ""))

    batch_probs = predict_planet_prob(active_model, X_batch)
    results_df = raw_batch_df.copy()
    results_df.insert(0, "predicted_disposition", np.where(batch_probs >= threshold, "PLANET", "FALSE_POSITIVE"))
    results_df.insert(1, "planet_probability", batch_probs)

    # Filter bar
    st.caption(source_note)
    f1, f2, f3 = st.columns(3)
    verdict_filter = f1.multiselect(
        "Filter by Verdict",
        options=["PLANET", "FALSE_POSITIVE"],
        default=["PLANET", "FALSE_POSITIVE"],
    )
    min_conf = f2.slider("Minimum P(PLANET)", 0.0, 1.0, 0.0, 0.05)
    mission_opts = sorted(results_df["mission"].dropna().astype(str).unique().tolist()) if "mission" in results_df.columns else []
    mission_filter = f3.multiselect("Filter by Mission", options=mission_opts, default=mission_opts)

    filtered = results_df[
        results_df["predicted_disposition"].isin(verdict_filter)
        & (results_df["planet_probability"] >= min_conf)
    ]
    if mission_opts and mission_filter:
        filtered = filtered[filtered["mission"].astype(str).isin(mission_filter)]

    m1, m2, m3 = st.columns(3)
    m1.metric("Screened Candidates", f"{len(filtered):,}")
    m2.metric("Predicted PLANET", f"{int((filtered['predicted_disposition'] == 'PLANET').sum()):,}")
    m3.metric("Predicted FALSE_POSITIVE", f"{int((filtered['predicted_disposition'] == 'FALSE_POSITIVE').sum()):,}")

    st.dataframe(
        filtered,
        width="stretch",
        height=420,
        column_config={
            "planet_probability": st.column_config.ProgressColumn(
                "P(PLANET)",
                format="%.1f%%",
                min_value=0.0,
                max_value=1.0,
            ),
        },
    )

    st.download_button(
        "⬇️ Export Filtered Predictions (.csv)",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="exoplanet_predictions.csv",
        mime="text/csv",
    )


# =============================================================================
# TAB 4: Model Diagnostics & Astrophysics Explorer
# =============================================================================
with tab_diagnostics:
    d_col1, d_col2 = st.columns([1.2, 1])

    with d_col1:
        st.subheader("Global Feature Importance (Tuned vs. Untuned)")
        top_k = st.slider("Top Features to Display", 5, 20, 12)
        imp_t = pd.Series(bundle["feature_importances"]["Tuned Random Forest"])
        imp_u = pd.Series(bundle["feature_importances"]["Untuned Random Forest"])
        top_feats = imp_t.head(top_k).index.tolist()

        imp_comp = pd.DataFrame(
            {
                "Feature": [clean_feature_name(f) for f in top_feats],
                "Tuned RF": [imp_t.get(f, 0.0) for f in top_feats],
                "Untuned RF": [imp_u.get(f, 0.0) for f in top_feats],
            }
        ).melt(id_vars="Feature", var_name="Model", value_name="Importance")

        fig_imp = px.bar(
            imp_comp,
            x="Importance",
            y="Feature",
            color="Model",
            barmode="group",
            orientation="h",
            color_discrete_map={"Tuned RF": "#38bdf8", "Untuned RF": "#a78bfa"},
        )
        fig_imp.update_layout(yaxis=dict(categoryorder="total ascending"))
        st.plotly_chart(apply_plotly_theme(fig_imp, height=430), width="stretch")

    with d_col2:
        st.subheader("Performance by NASA Mission")
        if "mission" in test_eval_df.columns:
            mission_rows = []
            for mission, grp in test_eval_df.groupby("mission", dropna=False):
                yt = (grp["actual"] == "PLANET").astype(int).values
                yp = (grp[prob_col].values >= threshold).astype(int)
                auc_m = roc_auc_score(yt, grp[prob_col].values) if len(np.unique(yt)) > 1 else np.nan
                mission_rows.append(
                    {
                        "Mission": str(mission).upper(),
                        "Samples": len(grp),
                        "Accuracy": accuracy_score(yt, yp),
                        "Weighted F1": f1_score(yt, yp, average="weighted", zero_division=0),
                        "ROC-AUC": auc_m,
                    }
                )
            mission_df = pd.DataFrame(mission_rows).sort_values("Samples", ascending=False)
            st.dataframe(
                mission_df.style.format({"Accuracy": "{:.2%}", "Weighted F1": "{:.4f}", "ROC-AUC": "{:.4f}"}),
                width="stretch",
                hide_index=True,
            )

            fig_m = px.bar(
                mission_df.melt(id_vars=["Mission", "Samples"], value_vars=["Accuracy", "Weighted F1", "ROC-AUC"], var_name="Metric", value_name="Score"),
                x="Mission",
                y="Score",
                color="Metric",
                barmode="group",
                range_y=[0.5, 1.02],
                color_discrete_sequence=["#38bdf8", "#34d399", "#fbbf24"],
            )
            st.plotly_chart(apply_plotly_theme(fig_m, height=270), width="stretch")

    st.markdown("---")
    st.subheader("Astrophysics Parameter Space & Error Analysis")

    plot_df = test_eval_df.copy()
    pred_labels = np.where(y_pred_bin == 1, "PLANET", "FALSE_POSITIVE")
    plot_df["outcome"] = np.where(
        (plot_df["actual"] == "PLANET") & (pred_labels == "PLANET"),
        "True Planet (TP)",
        np.where(
            (plot_df["actual"] == "FALSE_POSITIVE") & (pred_labels == "FALSE_POSITIVE"),
            "True False Positive (TN)",
            np.where(
                (plot_df["actual"] == "FALSE_POSITIVE") & (pred_labels == "PLANET"),
                "False Alarm (FP)",
                "Missed Planet (FN)",
            ),
        ),
    )

    valid_scatter = plot_df[
        (plot_df["period_days"] > 0) & (plot_df["planet_radius_earth"] > 0)
    ].dropna(subset=["period_days", "planet_radius_earth"])

    fig_scatter = px.scatter(
        valid_scatter,
        x="period_days",
        y="planet_radius_earth",
        color="outcome",
        log_x=True,
        log_y=True,
        hover_data=["star_id", "mission", "depth_ppm", prob_col],
        color_discrete_map={
            "True Planet (TP)": "#10b981",
            "True False Positive (TN)": "#64748b",
            "False Alarm (FP)": "#f43f5e",
            "Missed Planet (FN)": "#fbbf24",
        },
        labels={
            "period_days": "Orbital Period (days, log scale)",
            "planet_radius_earth": "Planet Radius (Earth Radii, log scale)",
            "outcome": "Classification Outcome",
        },
        title="Orbital Period vs. Planet Radius — Model Error Map",
    )
    st.plotly_chart(apply_plotly_theme(fig_scatter, height=440), width="stretch")

    st.warning(
        "**Key Modeling & Domain Notes:**\n"
        "1. **Vetting-Flag Reliance & Missingness:** The top three features (`fp_flag_not_transit`, `fp_flag_stellar`, `fp_flag_centroid`) "
        "drive ~50% of the Tuned RF's split importance, yet are missing in **~65%** of records (primarily TESS/K2). For unvetted stars, "
        "performance relies heavily on transit geometry (`epoch_bjd`, `planet_radius_earth`, `period_days`, `depth_ppm`).\n"
        "2. **Binary Scope:** Because `NO_SIGNAL` rows were filtered out during preprocessing, this classifier should be used as a "
        "**second-stage vetting model** on stars where a periodic transit-like signal has already been detected."
    )
