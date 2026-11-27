"""Shared paths, data loading and small UI helpers for every page."""
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
EXPORT = ROOT / "export"
FIGS = ROOT / "results" / "figures"
RESULTS = ROOT / "results"

GREEN, ORANGE, MOSS, BLUE, GREY = "#2C5F2D", "#D9822B", "#97BC62", "#4F7CAC", "#7A8577"


@st.cache_data
def results() -> dict:
    return {p.stem: json.loads(p.read_text()) for p in RESULTS.glob("0*.json")}


def acc(run: str, split: str = "field_test") -> float:
    """Accuracy in percent for one saved experiment."""
    return round(100 * results()[run][split]["accuracy"], 1)


def ece(run: str, split: str = "field_test") -> float:
    return round(results()[run][split]["ece"], 2)


def figure(name: str, caption: str, alt_text: str | None = None):
    st.image(str(FIGS / name), caption=caption, width="stretch", alt=alt_text or caption)


def intro(one_line: str, module: str):
    st.caption(module)
    st.markdown(f"##### {one_line}")


def what_why_result(what: str, why: str, result: str):
    """The three-box summary used at the top of every explanation page."""
    row = st.container(horizontal=True)
    for title, icon, body in [("What we did", ":material/build:", what), ("Why", ":material/lightbulb:", why),
                              ("Result", ":material/insights:", result)]:
        with row.container(border=True, height="stretch"):
            st.markdown(f"**{icon} {title}**")
            st.markdown(body)


def remember(points: list[str]):
    st.success("\n".join(f"- {p}" for p in points), title="Remember for the viva", icon=":material/school:")


def bars(df: pd.DataFrame, x: str, y: str, color: str | None = None, title: str = "", height: int = 320,
         y_max: float | None = None, colors: list[str] | None = None, sort=None, rule: float | None = None,
         rule_label: str = "", fmt: str = ".1f"):
    """Bar chart with value labels; grouped when `color` is given."""
    enc_y = alt.Y(f"{y}:Q", title=None, scale=alt.Scale(domain=[0, y_max]) if y_max else alt.Undefined,
                  axis=alt.Axis(grid=False, labels=False, ticks=False, domain=False))
    enc_x = alt.X(f"{x}:N", title=None, sort=sort, axis=alt.Axis(labelAngle=0, labelLimit=140, labelFontSize=12))
    base = alt.Chart(df).encode(x=enc_x, y=enc_y)
    if color:
        domain = list(dict.fromkeys(df[color]))  # keep the order the groups appear in the data
        scale = alt.Scale(domain=domain, range=colors) if colors else alt.Scale(domain=domain)
        base = base.encode(color=alt.Color(f"{color}:N", title=None, scale=scale, sort=domain, legend=alt.Legend(orient="top")),
                           xOffset=alt.XOffset(f"{color}:N", sort=domain))
        chart = base.mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
    else:
        chart = base.mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, color=(colors or [GREEN])[0])
    labels = base.mark_text(dy=-7, fontSize=11, color="#1F2A1F").encode(text=alt.Text(f"{y}:Q", format=fmt))
    layers = [chart, labels]
    if rule is not None:
        r = alt.Chart(pd.DataFrame({"v": [rule], "t": [rule_label]}))
        layers += [r.mark_rule(strokeDash=[4, 4], color=GREY).encode(y="v:Q"),
                   r.mark_text(align="left", dx=4, dy=-6, color=GREY, fontSize=11).encode(y="v:Q", text="t:N", x=alt.value(2))]
    st.altair_chart(alt.layer(*layers).properties(title=title, height=height), width="stretch")


SUMMARIES = {
    "overview": """My project is called Lab to Field. It is an AI that detects crop diseases from a photo of a leaf.

Most plant-disease AI is trained on lab photos: a single clean leaf on a grey board. These models score about 99% in the lab, but on real farm photos they drop to about 30%. This is called domain shift. My goal was to measure this gap honestly, reduce it, and make the model say "not sure" when it does not know.

The chart shows the journey. The first model got 8.9% on field photos, and the final model gets 64.4%. Each step is one module of the course.""",
    "p1": """The input is one leaf photo and the output is one disease name. I do not need the location of the disease or its exact pixels, so this is image classification, not detection or segmentation.

I used two datasets: PlantVillage (lab photos) for training, and PlantDoc (real field photos) for testing, with the 28 diseases both datasets share.

Before training, I checked the data and found two problems. 37 leaves were in both the training and test sets of the official split, which is data leakage, so I removed them. 15 images in PlantDoc were exact copies between train and test; I found them with perceptual hashing and removed them.

I also found a shortcut. Using only the background corners of the photos, a simple model could guess the disease 46% of the time on lab photos, but only 6% on field photos. So lab accuracy rewards shortcuts.

The field test set is the final exam. Every setting was chosen on a separate validation set.""",
    "p2": """I built a CNN from scratch. It has four blocks; each block is a convolution, batch normalization, ReLU and max pooling. Then global average pooling and a linear layer give scores for 28 diseases.

The tensor shapes go from 3 × 224 × 224 down to 256 × 14 × 14, then to 28 outputs. I counted the parameters by hand: 396,092, which matches PyTorch.

The result: 95.8% in the lab but only 8.9% in the field, while still 78% confident. The model was confidently wrong.""",
    "p3": """Then I used transfer learning: models already trained on millions of images. I compared a linear probe, where only the last layer is trained, with fine-tuning, where the whole network is trained with a small learning rate.

I compared four architectures: ResNet-50, which uses residual connections; MobileNetV3, which uses depthwise separable convolutions, so it is small enough for a phone; EfficientNet; and DINOv2, a vision transformer.

Pretraining raised field accuracy to about 30%, and DINOv2 reached 46%. I deploy MobileNetV3 because it is small and fast.""",
    "p4": """I changed one augmentation at a time, which is called an ablation.

The best was background replacement: I cut out the leaf and pasted it onto new backgrounds, so the model cannot use the background as a shortcut. It improved field accuracy by about 13 points. Generic RandAugment did not help, because it does not target the real problem.""",
    "p5": """Optimizers: I compared SGD with momentum and AdamW; they performed about the same, and I kept AdamW.

Loss functions: I compared cross-entropy, focal loss and label smoothing. Label smoothing reduced the calibration error from 0.44 to 0.16, so the model stopped being overconfident.

Activations: ReLU, SiLU and GELU differed by only about 1 point.

For metrics, I used precision, recall, F1, the confusion matrix, and calibration error, which checks whether the model's confidence is honest. I also used temperature scaling to adjust the confidence.""",
    "p6": """The final model is MobileNetV3, trained on lab photos plus real field photos, with background replacement and label smoothing. It reaches 64.4% on real field photos. When it is less than 54% sure, it says "not sure"; on the photos it does answer, it is right 78% of the time.

Grad-CAM heatmaps show where the model looks. I exported it to ONNX in FP16, so it is 8.5 MB and runs offline.

In conclusion: lab accuracy can be misleading, so always test on real data; remove leakage and shortcuts before trusting any number; and a model that knows when it is unsure is more useful.""",
    "diagnose": """These are random field photos the model never saw during training. It answers most of them correctly, and when it is unsure, it says "not sure" instead of guessing.

For each photo it shows the top 3 diseases with their probabilities, and below, how the answer was calculated: the temperature and the "not sure" threshold.""",
}


def summary(key: str):
    """A collapsed summary of the page, written in plain first-person prose."""
    with st.expander("Summary", icon=":material/notes:"):
        st.markdown(SUMMARIES[key])
