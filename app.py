"""Interactive demo dashboard for FederatedVision AI.

The aggregation playground uses toy parameter vectors to explain FedAvg.
It is explicitly not a trained PathMNIST model or a reported experiment result.
"""
from __future__ import annotations

import io
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="FederatedVision AI", page_icon="🧬",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1200px;}
.hero {padding: 1.5rem 1.7rem; border-radius: 18px;
       background: linear-gradient(120deg,#10243a,#174d5a); color: white;}
.hero h1 {color:white; margin:0 0 .35rem 0;}
.hero p {color:#d8e8ef; margin:0;}
.small-note {font-size:.88rem; opacity:.8;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>🧬 FederatedVision AI</h1>
  <p>Privacy-aware distributed learning · PathMNIST benchmark · Flower + PyTorch</p>
  <p class="small-note">Academic prototype — not a clinical diagnostic system.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.title("Demo controls")
    page = st.radio("Navigate", ["Live concept demo", "Experiment results", "Run locally", "Research notes"])
    st.divider()
    st.caption("Project author: Bhargav Reddy")

if page == "Live concept demo":
    st.subheader("How federated averaging works")
    st.write("Each client trains locally. The server combines model updates; raw training images are not sent to the server in this simulation.")
    st.info("This playground uses small illustrative parameter vectors to demonstrate aggregation mathematics. It does not run the PathMNIST CNN and its numbers are not model accuracy.")
    c1, c2 = st.columns(2)
    with c1:
        n1 = st.slider("Client 1 training samples", 10, 500, 100, 10)
        w1 = st.slider("Client 1 example model weight", -2.0, 2.0, 0.8, 0.1)
    with c2:
        n2 = st.slider("Client 2 training samples", 10, 500, 300, 10)
        w2 = st.slider("Client 2 example model weight", -2.0, 2.0, -0.2, 0.1)
    total = n1 + n2
    fedavg = (n1 * w1 + n2 * w2) / total
    simple = (w1 + w2) / 2
    m1, m2, m3 = st.columns(3)
    m1.metric("Client 1 weight", f"{w1:.2f}")
    m2.metric("Client 2 weight", f"{w2:.2f}")
    m3.metric("FedAvg combined weight", f"{fedavg:.3f}")
    st.markdown("**Aggregation formula**")
    st.latex(r"w_{global}=\sum_{k=1}^{K}\frac{n_k}{\sum_j n_j}w_k")
    st.write(f"Sample-weighted FedAvg: **{fedavg:.3f}** · Equal-client average: **{simple:.3f}**")
    st.progress(n1 / total, text=f"Client 1 share: {n1/total:.0%}")
    st.progress(n2 / total, text=f"Client 2 share: {n2/total:.0%}")
    st.caption("Try changing the client sample counts. FedAvg gives more influence to clients with more training examples.")

    st.subheader("System flow")
    st.code("PathMNIST data → client partitions → local CNN training\n"
            "          ↓ client model updates (not raw images)\n"
            "Flower server → FedAvg / FedProx aggregation → global model\n"
            "          ↓\n"
            "Held-out evaluation → accuracy / macro precision / recall / F1", language="text")

elif page == "Experiment results":
    st.subheader("Measured experiment results")
    st.write("Upload a CSV exported from your completed experiments. No sample performance scores are fabricated or displayed as real results.")
    uploaded = st.file_uploader("Upload results CSV", type=["csv"])
    expected = ["method", "partition", "seed", "accuracy", "macro_precision",
                "macro_recall", "macro_f1"]
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
            missing = [col for col in expected if col not in df.columns]
            if missing:
                st.error("CSV is missing required columns: " + ", ".join(missing))
            else:
                st.dataframe(df, use_container_width=True)
                metrics = [c for c in ["accuracy", "macro_precision", "macro_recall", "macro_f1"] if c in df]
                st.bar_chart(df.set_index("method")[metrics])
                st.download_button("Download uploaded results", df.to_csv(index=False),
                                   file_name="federatedvision_results.csv", mime="text/csv")
        except Exception as exc:
            st.error(f"Could not read CSV: {exc}")
    else:
        st.warning("No measured results loaded yet. Run the experiments first; then upload your CSV here.")
        st.code(",".join(expected), language="text")

elif page == "Run locally":
    st.subheader("Launch the real training experiments")
    st.write("Run these commands from the project root in the same Python environment where the requirements are installed.")
    commands = {
        "Centralized baseline": "python -m src.centralized",
        "FedAvg · IID": "python -m src.server --strategy fedavg --partition iid --rounds 3",
        "FedAvg · non-IID": "python -m src.server --strategy fedavg --partition noniid --rounds 3",
        "FedProx · non-IID": "python -m src.server --strategy fedprox --partition noniid --rounds 3",
        "Loss-aware aggregation · non-IID": "python -m src.server --strategy lossaware --partition noniid --rounds 3",
    }
    for label, command in commands.items():
        st.markdown(f"**{label}**")
        st.code(command, language="powershell")
    st.warning("The first training run downloads PathMNIST. Runtime depends on internet speed and available CPU/GPU. The dashboard itself does not claim that training has completed.")
    st.markdown("**Install and launch dashboard**")
    st.code("pip install -r requirements.txt\nstreamlit run app.py", language="powershell")

else:
    st.subheader("Research notes")
    st.markdown("""
- **Dataset:** PathMNIST from MedMNIST; 9-class histopathology image benchmark.
- **Framework:** Flower for federated orchestration; PyTorch for the CNN.
- **Baselines:** centralized CNN, FedAvg, FedProx.
- **Extension:** loss-aware FedAvg heuristic, evaluated against the baselines.
- **Non-IID setup:** Dirichlet label-skew partitioning.
- **Metrics:** accuracy, macro precision, macro recall, macro F1, training time and communication rounds.
    """)
    st.warning("Federated learning does not automatically guarantee privacy. This prototype does not yet implement differential privacy or secure aggregation.")
    st.markdown("**Open-source foundations**")
    st.markdown("- Flower: https://github.com/adap/flower")
    st.markdown("- MedMNIST: https://github.com/MedMNIST/MedMNIST")
    st.markdown("- FedAvg paper: https://arxiv.org/abs/1602.05629")
    st.markdown("- FedProx paper: https://arxiv.org/abs/1812.06127")

st.divider()
st.caption("FederatedVision AI · Educational research prototype · Results must come from actual runs.")
