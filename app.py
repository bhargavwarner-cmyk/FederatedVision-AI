"""Premium Streamlit dashboard for FederatedVision AI.

The interactive playground uses toy values to explain FedAvg; it does not train
PathMNIST or represent measured experimental results.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="FederatedVision AI",
    page_icon="logo.svg",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
:root { --ink:#142b4a; --muted:#657b98; --blue:#2463d7; --cyan:#16a9d4; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; color:var(--ink); }
.stApp { background:linear-gradient(180deg,#f4f8ff 0%,#f8fbff 38%,#ffffff 100%); }
.block-container { max-width:1420px; padding-top:1.5rem; padding-bottom:3rem; }
[data-testid="stSidebar"] { background:#f0f5ff; border-right:1px solid #dce7f7; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#58708e; }
.hero { position:relative; overflow:hidden; padding:30px 34px; border:1px solid #d8e7fb;
  border-radius:24px; background:linear-gradient(115deg,#ffffff 0%,#eaf4ff 58%,#e4faff 100%);
  box-shadow:0 14px 40px rgba(41,91,160,.08); }
.hero:after { content:""; position:absolute; width:290px;height:290px;right:-70px;top:-150px;
  border-radius:50%;background:radial-gradient(circle,#b9eaff 0%,rgba(185,234,255,0) 70%); }
.hero h1 { font-family:Manrope,sans-serif; font-size:clamp(2rem,4vw,3rem); letter-spacing:-1.6px;
  color:#12396f; margin:0 0 8px 0; font-weight:800; }
.hero p { color:#5c7392; font-size:1.03rem; max-width:760px; margin:0; }
.eyebrow { color:#2674c8; font-size:.72rem; letter-spacing:2px; font-weight:800; text-transform:uppercase; margin-bottom:8px; }
.pill { display:inline-block; margin-top:17px; padding:6px 11px; border-radius:30px;
  color:#17649a; background:#e1f5ff; border:1px solid #c4eaff; font-size:.78rem; font-weight:700; }
.section-title { font-family:Manrope,sans-serif; color:#173d70; font-size:1.35rem; font-weight:800; margin:1.25rem 0 .35rem; }
.subtle { color:#7185a0; font-size:.9rem; }
.kpi { background:#fff; border:1px solid #e0eaf7; border-radius:17px; padding:17px 18px;
  box-shadow:0 6px 20px rgba(33,78,135,.045); min-height:118px; }
.kpi-label { color:#7286a0; font-size:.78rem; font-weight:700; text-transform:uppercase; letter-spacing:.6px; }
.kpi-value { color:#1e59b7; font:800 1.55rem Manrope,sans-serif; margin-top:7px; }
.kpi-note { color:#8495aa; font-size:.78rem; margin-top:3px; }
.info-card { background:#fff; border:1px solid #e1eaf6; border-radius:17px; padding:19px 20px;
  box-shadow:0 6px 22px rgba(33,78,135,.04); height:100%; }
.info-card h3 { color:#214b80; font:800 1.02rem Manrope,sans-serif; margin:0 0 7px; }
.info-card p { color:#6b7f99; margin:0; font-size:.9rem; }
.step { background:#fff; border:1px solid #e0eaf7; border-radius:14px; padding:16px 12px; text-align:center; height:100%; }
.step-num { color:#2b78d4; font:800 1.25rem Manrope,sans-serif; }
.step strong { display:block; color:#244b7a; margin:5px 0; }
.step small { color:#7b8da5; }
div[data-testid="stMetric"] { background:#fff; border:1px solid #e0eaf7; border-radius:14px; padding:12px 15px; }
.stButton>button, .stDownloadButton>button { border-radius:10px; border:1px solid #cbdcf2; font-weight:700; }
hr { border-color:#e4ecf7; }
footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)

LOGO = """<svg viewBox="0 0 240 240" width="58" xmlns="http://www.w3.org/2000/svg"><defs><linearGradient id="lg" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#1747bd"/><stop offset=".55" stop-color="#168fe8"/><stop offset="1" stop-color="#28d3df"/></linearGradient></defs><path d="M120 9 213 48v66c0 57-38 94-93 117-55-23-93-60-93-117V48z" fill="url(#lg)"/><path d="M120 24 199 57v56c0 47-30 79-79 101-49-22-79-54-79-101V57z" fill="#08275b" stroke="#bdeeff" stroke-width="4"/><g fill="none" stroke="#44d8f4" stroke-width="4"><path d="m52 82 27-23 41 13 41-13 27 23M79 59l15 39 26-26 26 26 15-39"/></g><path d="M43 127q77-72 154 0-77 72-154 0Z" fill="#effaff" stroke="#37c9ef" stroke-width="5"/><circle cx="120" cy="127" r="31" fill="#1475df"/><circle cx="120" cy="127" r="18" fill="#071e50"/><circle cx="131" cy="116" r="7" fill="#fff"/><path d="M120 160v36m-24-26v17m48-17v17" stroke="#d8f7ff" stroke-width="4" stroke-linecap="round"/></svg>"""

with st.sidebar:
    st.markdown(f'<div style="display:flex;align-items:center;gap:10px;padding:6px 0 18px">{LOGO}<div><div style="font:800 1.03rem Manrope;color:#183f77">FederatedVision</div><div style="font-size:.76rem;color:#7a91ae">AI research studio</div></div></div>', unsafe_allow_html=True)
    page = st.radio("WORKSPACE", ["Overview", "FedAvg playground", "Methods & workflow", "Experiment results", "Run experiments"], label_visibility="visible")
    st.divider()
    st.markdown("**PROJECT STATUS**")
    st.caption("Interactive concept demo")
    st.caption("Training results: not yet verified")
    st.divider()
    st.caption("Student project author")
    st.markdown("**Bhargav Reddy**")

st.markdown(f"""
<div class="hero">
 <div style="display:flex;align-items:center;gap:18px;position:relative;z-index:1">
  {LOGO}
  <div><div class="eyebrow">Privacy-aware distributed machine learning</div>
   <h1>FederatedVision AI</h1>
   <p>Explore how multiple clients can collaboratively train an image-classification model while keeping their raw training images local.</p>
   <span class="pill">PATHMNIST · PYTORCH · FLOWER</span>
  </div>
 </div>
</div>
""", unsafe_allow_html=True)

def section(title: str, note: str = "") -> None:
    st.markdown(f'<div class="section-title">{title}</div><div class="subtle">{note}</div>', unsafe_allow_html=True)

if page == "Overview":
    section("Research at a glance", "A clean overview of the benchmark, learning setup and current project status.")
    cols = st.columns(4)
    cards = [
        ("DATASET", "PathMNIST", "9 tissue image classes"),
        ("MODEL", "CNN", "PyTorch baseline"),
        ("FRAMEWORK", "Flower", "Federated simulation"),
        ("METHODS", "FedAvg / FedProx", "Plus experimental loss-aware strategy"),
    ]
    for col, (label, value, note) in zip(cols, cards):
        col.markdown(f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>', unsafe_allow_html=True)
    section("The idea in four steps", "A simple view of the federated learning loop.")
    steps = st.columns(4)
    for i, (name, desc) in enumerate([
        ("Local data", "Each client keeps its own image partition."),
        ("Local learning", "A CNN learns from each client's data."),
        ("Model updates", "Clients send model parameters to the server."),
        ("Global model", "The server aggregates updates for the next round."),
    ]):
        steps[i].markdown(f'<div class="step"><div class="step-num">0{i+1}</div><strong>{name}</strong><small>{desc}</small></div>', unsafe_allow_html=True)
    section("What makes this project useful?", "The project compares learning behaviour under different data distributions.")
    a,b,c = st.columns(3)
    for col, title, body in [
        (a,"Compare methods","Study centralized training, FedAvg and FedProx using a consistent benchmark."),
        (b,"Study data imbalance","Compare IID and label-skewed non-IID client partitions."),
        (c,"Report responsibly","Track macro precision, recall, F1, accuracy, runtime and communication rounds."),
    ]:
        col.markdown(f'<div class="info-card"><h3>{title}</h3><p>{body}</p></div>', unsafe_allow_html=True)
    st.info("Important: this dashboard is an educational interface. No PathMNIST training result or model accuracy is claimed until experiments are actually run and their output is uploaded.")

elif page == "FedAvg playground":
    section("Live aggregation playground", "Adjust toy client values and watch sample-weighted FedAvg update instantly.")
    st.info("This is a mathematical illustration with toy scalar parameters. It does not train the CNN and is not an accuracy measurement.")
    left, right = st.columns(2)
    with left:
        st.markdown("**CLIENT A**")
        n1 = st.slider("Training samples · A", 10, 500, 100, 10)
        w1 = st.slider("Example parameter · A", -2.0, 2.0, 0.8, 0.05)
    with right:
        st.markdown("**CLIENT B**")
        n2 = st.slider("Training samples · B", 10, 500, 300, 10)
        w2 = st.slider("Example parameter · B", -2.0, 2.0, -0.2, 0.05)
    total = n1 + n2
    result = (n1*w1+n2*w2)/total
    c1,c2,c3 = st.columns(3)
    c1.metric("Client A parameter", f"{w1:.2f}")
    c2.metric("Client B parameter", f"{w2:.2f}")
    c3.metric("FedAvg result", f"{result:.3f}")
    st.latex(r"w_{global}=\sum_{k=1}^{K}\frac{n_k}{\sum_j n_j}w_k")
    st.progress(n1/total, text=f"Client A contribution · {n1/total:.1%}")
    st.progress(n2/total, text=f"Client B contribution · {n2/total:.1%}")
    st.success(f"Combined example parameter: {result:.4f}")
    st.caption("FedAvg weights each client's model update by its number of local training examples.")

elif page == "Methods & workflow":
    section("Research methods", "The core methods used in the repository and what each comparison tells us.")
    methods = [
        ("Centralized CNN", "A reference baseline trained with centrally available training data."),
        ("FedAvg", "A server averages client model updates, weighted by local sample counts."),
        ("FedProx", "Adds a proximal regularization term to help limit client drift under heterogeneous data."),
        ("Loss-aware aggregation", "An experimental aggregation heuristic; evaluate carefully for bias toward easier clients."),
        ("IID vs non-IID", "IID partitions have similar class distributions; non-IID partitions intentionally introduce label skew."),
    ]
    for title, body in methods:
        with st.expander(title, expanded=(title=="FedAvg")):
            st.write(body)
    section("End-to-end workflow")
    st.code("PathMNIST → client partitioning → local PyTorch CNN training\n"
            "         → client model updates → Flower server aggregation\n"
            "         → updated global model → held-out evaluation", language="text")
    st.warning("Federated learning reduces the need to centralize raw images, but it does not guarantee privacy. This repository does not currently implement differential privacy or secure aggregation.")

elif page == "Experiment results":
    section("Measured results workspace", "Upload a CSV generated by completed experiments. The dashboard validates and visualizes the supplied measurements.")
    required = ["method","partition","seed","accuracy","macro_precision","macro_recall","macro_f1"]
    template = pd.DataFrame(columns=required)
    st.download_button("Download CSV template", template.to_csv(index=False), "federatedvision_results_template.csv", "text/csv")
    uploaded = st.file_uploader("Upload experiment results (.csv)", type=["csv"])
    if uploaded is None:
        st.info("No measured results uploaded yet. Run the experiments first. This workspace intentionally does not generate sample scores.")
    else:
        try:
            df = pd.read_csv(uploaded)
            missing = [x for x in required if x not in df.columns]
            if missing:
                st.error("Missing columns: " + ", ".join(missing))
            elif df.empty:
                st.warning("The CSV has column headers but no experiment rows yet.")
            else:
                numeric = ["accuracy","macro_precision","macro_recall","macro_f1"]
                for col in numeric:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
                if df[numeric].isna().any().any():
                    st.error("Some metric cells are empty or non-numeric. Please correct the CSV.")
                elif ((df[numeric] < 0) | (df[numeric] > 1)).any().any():
                    st.error("Expected classification metrics in the range 0 to 1.")
                else:
                    st.dataframe(df, use_container_width=True, hide_index=True)
                    st.download_button("Download validated results", df.to_csv(index=False), "federatedvision_validated_results.csv", "text/csv")
                    st.bar_chart(df.set_index("method")[numeric])
        except Exception as exc:
            st.error(f"Could not read this CSV: {exc}")

else:
    section("Run the real experiments", "Use the terminal from the repository root after installing requirements.")
    st.code("python -m src.server --strategy fedavg --partition iid --rounds 1 --clients 2 --local-epochs 1 --batch-size 32", language="powershell")
    st.caption("A small smoke test. The first run may download PathMNIST and can take time.")
    st.code("python -m src.server --strategy fedavg --partition noniid --rounds 3", language="powershell")
    st.code("python -m src.server --strategy fedprox --partition noniid --rounds 3", language="powershell")
    st.code("python -m src.server --strategy lossaware --partition noniid --rounds 3", language="powershell")
    st.code("python -m src.centralized", language="powershell")
    st.warning("Run each command and preserve its real terminal output. Do not put invented metrics in the report. Runtime depends on your hardware, Python environment and dataset download.")

st.divider()
st.markdown('<div style="text-align:center;color:#8294aa;font-size:.8rem">FEDERATEDVISION AI · STUDENT RESEARCH PROTOTYPE · BHARGAV REDDY<br>Educational use only · Not a clinical diagnostic system · Respect upstream licenses and dataset terms</div>', unsafe_allow_html=True)
