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
    "pitch": """**The problem.** Many research papers say they can detect plant diseases with 99% accuracy. But they test on PlantVillage, which is lab photos: one clean leaf on a plain board. Give these models a real photo from a farm and accuracy drops to around 30%. A farmer in Punjab will take a messy phone photo, not a lab photo. So I set out to measure this lab-to-field gap honestly and reduce it.

**What I found.** My CNN built from scratch got **95.8% on lab photos** but only **8.9% on field photos**, and it was still 78% confident: confidently wrong. The reason was that the model was cheating with the background. Using only the corner pixels of the image, a model could guess the disease 46% of the time on lab photos. I also found data leakage: 37 leaves were in both train and test in the official split, and 15 duplicate images were in PlantDoc. I removed both, so the numbers are honest.

**How I improved it.** Transfer learning with pretrained models raised field accuracy to about 30%, and self-supervised DINOv2 reached 46%. Background replacement, pasting the leaf onto new backgrounds, removed the shortcut and added about 13 points. Label smoothing fixed overconfidence, cutting calibration error from 0.44 to 0.16. Adding real field photos to training gave the final **MobileNetV3: 64.4% on field photos**.

**The app.** The most important feature is that the model **says "not sure"** when its confidence is low. It answers 71% of photos, and when it answers, it is right **77.8%** of the time. Otherwise it tells the farmer to take a clearer photo or ask an agriculture officer. Grad-CAM shows where the model is looking. The model is only **8.5 MB**, runs **offline on a CPU**, and is deployed as this Streamlit app.

**The lesson.** Lab accuracy is misleading. Remove shortcuts and leakage before trusting any number. A model that knows when it is unsure is more useful to a farmer.""",
    "overview": """**Project.** Lab to Field is an AI that identifies crop diseases from a photo of a leaf, and is built to work on real farm photos, not just clean lab photos.

**Problem.** Most plant-disease AI is trained on lab photos: a single leaf on a grey board. These models score about 99% in the lab but only about 30% on real farm photos. This is called domain shift: the training photos look different from real-world photos. My goal was to measure this gap honestly, reduce it, and make the model say "not sure" when it does not know.

**Task.** The input is one leaf photo and the output is one disease name, so this is image classification. I do not need the location of the disease (detection) or its exact pixels (segmentation).

**Data.** PlantVillage (54,306 lab photos) for training and PlantDoc (2,598 real field photos) for testing, using the 28 diseases both share. Chance level is 3.6%. The field test set has 236 photos and was never used for training or for choosing any setting; every choice was made on a separate validation set.

**Making the test honest.** I found 37 leaves that appeared in both the training and test sets of the official split, and 15 PlantDoc images that were exact copies between train and test (found with perceptual hashing). This is data leakage, so I removed them. I also found a shortcut: using only the background corners of the photos, a simple model guessed the disease 46% of the time on lab photos but only 6% on field photos.

**Baseline CNN.** I built a CNN from scratch: four blocks of convolution, batch normalization, ReLU and max pooling, then global average pooling, dropout and a final layer for 28 diseases. Shapes go from 3 × 224 × 224 to 256 × 14 × 14 to 28 outputs, with 396,092 parameters. It scored 95.8% on lab photos but only 8.9% on field photos, while still 78% confident.

**Transfer learning.** I reused models pretrained on millions of images and compared a linear probe (only the last layer trained) with fine-tuning (all layers trained with a small learning rate). I compared ResNet-50 (residual connections), EfficientNet-B0 (compound scaling), MobileNetV3 (depthwise separable convolutions, built for phones) and DINOv2 (a Vision Transformer trained without labels on 142 million images). Pretraining raised field accuracy to about 30% (ResNet-50 32.2%, MobileNetV3 30.1%), and DINOv2 reached 46.2%. I deploy MobileNetV3 because it is small and fast.

**Data augmentation.** I ran an ablation, changing one augmentation at a time: none, flips and crops, colour and blur, RandAugment, and background replacement. Background replacement, where I cut out the leaf and paste it on new backgrounds, worked best: about 13 points better, because the model can no longer use the background as a shortcut. RandAugment did not help because it does not target the real problem.

**Training.** Optimizer: AdamW, compared with SGD with momentum; they were about equal and AdamW was better on validation. Learning rate 0.001 with a short warm-up and cosine decay, batch size 64, mixed precision. Loss: cross-entropy with label smoothing of 0.1, compared with plain cross-entropy and focal loss. Label smoothing reduced calibration error from 0.44 to 0.16. Focal loss did not help because the classes were already balanced. ReLU, SiLU and GELU activations differed by only about 1 point.

**Metrics and confidence.** I used accuracy, precision, recall, macro-F1, the confusion matrix, and calibration error (whether the model's confidence is honest), with 95% confidence intervals. Temperature scaling (T = 0.90) adjusts the confidence without changing the prediction. The app says "not sure" when the top probability is below 54%.

**Final model.** MobileNetV3 trained on lab photos plus real field photos, with background replacement, AdamW and label smoothing. It reaches 64.4% on real field photos (95% CI 58.1–70.3%), up from 8.9%. Calibration error is 0.09 (0.11 as deployed). It answers 71% of photos and is right on 77.8% of them. Grad-CAM heatmaps show where it looks.

**Deployment.** Exported to ONNX. FP16 is 8.5 MB with no accuracy loss; INT8 is 4.7 MB but loses 3.8 points. It runs offline on a CPU in this Streamlit app.

**Comparison.** Published lab-trained models get about 30% on field photos, and my baseline matched that (ResNet-50 32.2% vs the published 32.05%). Very large models reach about 77%, but mine is phone-sized and works offline. GPT-4.1 names crop and disease correctly only 36.6% of the time in a published test and needs internet. My contribution is an honest, calibrated, offline system, not the highest raw accuracy.

**Novelty.** Removing leakage from standard datasets, a controlled augmentation comparison including background replacement, honest confidence with "not sure" on a small model, and choosing every setting on validation only.

**Limitations and future work.** The test set is small (236 photos), there is no wheat or rice, and the model sometimes still looks at the background. Next: Punjab field photos, learning from the larger DINOv2 model, accurate INT8, and an Android app.

**Conclusion.** Lab accuracy can be misleading, so always test on real data; remove leakage and shortcuts before trusting any number; and a model that knows when it is unsure is more useful.""",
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


def summary(key: str, label: str = "Summary", icon: str = ":material/notes:"):
    """A collapsed summary of the page, written in plain first-person prose."""
    with st.expander(label, icon=icon):
        st.markdown(SUMMARIES[key])
