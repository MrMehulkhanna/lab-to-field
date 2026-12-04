import altair as alt
import pandas as pd
import streamlit as st

from common import SUMMARIES, GREEN, ORANGE, acc, ece, figure

st.markdown("#### Crop disease detection that works on real farm photos, not just lab images")
st.markdown(
    "Plant-disease models score about **99% on lab photos** (one leaf on a plain board) but collapse on **real field photos**. "
    "This project measures that gap honestly, closes part of it with the techniques from Modules 1–5, "
    "and makes the model say **“not sure”** when it doesn't know."
)

PITCH = """**The problem.** Many research papers say they can detect plant diseases with 99% accuracy. But they test on PlantVillage, which is lab photos: one clean leaf on a plain board. Give these models a real photo from a farm and accuracy drops to around 30%. A farmer in Punjab will take a messy phone photo, not a lab photo. So I set out to measure this lab-to-field gap honestly and reduce it.

**What I found.** My CNN built from scratch got **95.8% on lab photos** but only **8.9% on field photos**, and it was still 78% confident: confidently wrong. The reason was that the model was cheating with the background. Using only the corner pixels of the image, a model could guess the disease 46% of the time on lab photos. I also found data leakage: 37 leaves were in both train and test in the official split, and 15 duplicate images were in PlantDoc. I removed both, so the numbers are honest.

**How I improved it.** Transfer learning with pretrained models raised field accuracy to about 30%, and self-supervised DINOv2 reached 46%. Background replacement, pasting the leaf onto new backgrounds, removed the shortcut and added about 13 points. Label smoothing fixed overconfidence, cutting calibration error from 0.44 to 0.16. Adding real field photos to training gave the final **MobileNetV3: 64.4% on field photos**.

**The app.** The most important feature is that the model **says "not sure"** when its confidence is low. It answers 71% of photos, and when it answers, it is right **77.8%** of the time. Otherwise it tells the farmer to take a clearer photo or ask an agriculture officer. Grad-CAM shows where the model is looking. The model is only **8.5 MB**, runs **offline on a CPU**, and is deployed as this Streamlit app.

**The lesson.** Lab accuracy is misleading. Remove shortcuts and leakage before trusting any number. A model that knows when it is unsure is more useful to a farmer."""

with st.expander("Summary", icon=":material/notes:"):
    st.markdown(PITCH)
with st.expander("Full project details", icon=":material/description:"):
    st.markdown(SUMMARIES["overview"])

row = st.container(horizontal=True)
row.metric("Scratch CNN, lab photos", f"{acc('02_simple_cnn', 'lab_test')}%", border=True)
row.metric("Scratch CNN, field photos", f"{acc('02_simple_cnn')}%", border=True)
row.metric("Final model, field photos", f"{acc('05_final_field')}%", f"+{acc('05_final_field') - acc('02_simple_cnn'):.1f} pts", border=True)
row.metric("Calibration error", f"{ece('05_final_field'):.2f}", f"{ece('05_final_field') - ece('02_simple_cnn'):.2f}",
           delta_color="inverse", border=True, help="0.09 from label smoothing alone; 0.11 as deployed with temperature scaling (T = 0.90).")
row.metric("Model size", "8.5 MB", "runs offline", delta_color="off", border=True)

left, right = st.columns([3, 2], gap="large")
with left:
    st.subheader("The journey: field accuracy at each step", anchor=False)
    steps = pd.DataFrame({
        "step": ["1 · CNN from scratch", "2 · Transfer learning", "3 · Background augmentation", "4 · Final model"],
        "field accuracy": [acc("02_simple_cnn"), acc("03_mnv3_finetune"), acc("04_aug_bg_synthetic"), acc("05_final_field")],
        "module": ["M2–M3", "M2–M3", "M4", "M5 + field photos"],
    })
    base = alt.Chart(steps).encode(
        x=alt.X("step:N", sort=None, title=None, axis=alt.Axis(labelAngle=0, labelLimit=170)),
        y=alt.Y("field accuracy:Q", title="Field accuracy (%)", scale=alt.Scale(domain=[0, 80])))
    chart = (base.mark_line(color=GREEN, strokeWidth=3)
             + base.mark_circle(size=160, color=ORANGE)
             + base.mark_text(dy=-16, fontSize=13, fontWeight="bold").encode(text=alt.Text("field accuracy:Q", format=".1f"))
             + base.mark_text(dy=20, fontSize=11, color="#7A8577").encode(text="module:N"))
    st.altair_chart(chart.properties(height=330), width="stretch")
with right:
    st.subheader("Lab photo vs field photo", anchor=False)
    figure("01_lab_vs_field.png", "Left: lab photos (PlantVillage). Right: field photos (PlantDoc), same diseases.")

st.subheader("How the project is built: one step per course module", anchor=False)
st.graphviz_chart("""
digraph {
  rankdir=LR; bgcolor="transparent"; node [shape=box style="rounded,filled" fontname="Helvetica" fontsize=11 color="#2C5F2D" fillcolor="#EEF4E6" margin="0.18,0.1"];
  edge [color="#7A8577"];
  a [label="Problem and data\\nM1: task, leakage, shortcut"];
  b [label="CNN from scratch\\nM2, M3: blocks, shapes, params"];
  c [label="Transfer learning\\nM2, M3: probe, fine-tune, architectures"];
  d [label="Augmentation\\nM4: ablation, background replacement"];
  e [label="Training choices\\nM5: optimizers, losses, activations, metrics"];
  f [label="Final model and app\\nGrad-CAM, ONNX, Streamlit" fillcolor="#2C5F2D" fontcolor="white"];
  a -> b -> c -> d -> e -> f;
}
""", width="stretch")

st.info("Use the **Explained step by step** menu at the top to walk through each part, with the charts that prove each claim. "
        "**Diagnose a leaf** runs the real model.", icon=":material/info:")
