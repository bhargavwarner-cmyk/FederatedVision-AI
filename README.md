# FederatedVision AI
### Privacy-Preserving Distributed Medical Image Classification

FederatedVision AI is a reproducible academic project that compares centralized learning with federated learning on the **PathMNIST** dataset from MedMNIST. Each simulated client trains on its own partition; only model parameters and training metrics are exchanged with the server.

> **Research/education only.** PathMNIST is a curated benchmark, not a clinical dataset for making diagnoses. This project is not a medical device or diagnostic tool. Federated learning reduces the need to centralize raw training data, but it does **not** guarantee privacy by itself: model updates can leak information. Differential privacy and secure aggregation are important future extensions.

## Research questions
1. How does FedAvg compare with centralized training under the same model and data split?
2. How does non-IID client data affect convergence and per-class performance?
3. Does FedProx improve stability when clients have heterogeneous data?
4. Can a loss-aware aggregation baseline improve robustness without hiding its trade-offs?

## Methods
- **Dataset:** PathMNIST (9 tissue classes, 28×28 RGB images), loaded through MedMNIST.
- **Model:** small CNN implemented in PyTorch.
- **Federated framework:** Flower simulation API.
- **Baselines:** centralized training, FedAvg, FedProx.
- **Evaluation:** accuracy, macro precision, macro recall, macro F1, confusion matrix, training time, and communication rounds.
- **Splits:** IID and label-skewed non-IID partitions.

No performance numbers are claimed in this repository. Run the experiments and report the values actually produced on your machine.

## Repository layout
```
FederatedVision-AI/
├── configs/config.yaml
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── model.py
│   ├── client.py
│   ├── strategy.py
│   ├── server.py
│   └── centralized.py
├── app.py                  # Interactive demo dashboard
├── results/README.md
├── requirements.txt
└── README.md
```

## Windows setup (PowerShell)
Use Python 3.10 or 3.11 in a fresh virtual environment.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks environment activation, use:
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run experiments
From the repository root:

```powershell
# Centralized baseline
python -m src.centralized

# Federated IID with FedAvg
python -m src.server --strategy fedavg --partition iid

# Federated non-IID with FedAvg
python -m src.server --strategy fedavg --partition noniid

# Federated non-IID with FedProx
python -m src.server --strategy fedprox --partition noniid

# Experimental loss-aware aggregation baseline
python -m src.server --strategy lossaware --partition noniid
```

The first run downloads PathMNIST. Results are printed to the terminal. Record the configuration, random seed, hardware, and output metrics for every run.

## Experimental protocol
For a fair comparison:
1. Keep the model, dataset version, test set, local epochs, and random seed fixed.
2. Use the same training examples for centralized and federated experiments.
3. Run each setting with at least three seeds when resources permit.
4. Report mean and standard deviation, not only the best run.
5. Compare IID and non-IID settings separately.
6. Do not interpret a single accuracy score as clinical performance.

## Important limitations
- Flower's simulation runs multiple logical clients on one machine; it is not a deployment across real hospitals or devices.
- The baseline does not implement differential privacy, secure aggregation, or encrypted transport.
- PathMNIST is a benchmark subset and should not be treated as representative of real-world clinical populations.
- A loss-aware strategy can favour clients with easier local data. Its results must be compared against FedAvg and examined for fairness.

## References
1. McMahan et al., “Communication-Efficient Learning of Deep Networks from Decentralized Data,” AISTATS 2017. https://arxiv.org/abs/1602.05629
2. Li et al., “Federated Optimization in Heterogeneous Networks,” MLSys 2020. https://arxiv.org/abs/1812.06127
3. Flower federated learning framework: https://github.com/adap/flower
4. MedMNIST: https://medmnist.com/ and https://github.com/MedMNIST/MedMNIST

## Attribution and licensing
This repository contains an independent educational implementation. Flower, MedMNIST, PyTorch, and the referenced papers remain the property of their respective authors and are governed by their own licenses/terms. Check dataset terms before redistribution. A project license has intentionally not been selected yet; add one only after the repository owner chooses it.


## Interactive demo dashboard
Launch the dashboard from the repository root:

```powershell
streamlit run app.py
```

The **Live concept demo** page interactively demonstrates sample-weighted FedAvg using toy parameter values. It is a teaching visualization, **not** a PathMNIST training result. The **Experiment results** page accepts a CSV of measured results; it deliberately does not invent accuracy scores.

## Project authorship
**Student project author:** Bhargav Reddy.

The project uses and builds with the open-source Flower framework, MedMNIST benchmark, PyTorch, and scikit-learn. Their upstream authors retain their respective copyrights and licenses; see the references and notices. Authorship of this student project does not transfer ownership of third-party software or datasets.

## Windows dashboard quick start

From PowerShell in the repository folder, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\run_dashboard.ps1
```

The launcher reuses the existing `.venv`, checks the Streamlit/Pandas dashboard dependencies, checks the app syntax, and starts the dashboard at `http://localhost:8501`. It does not require importing scikit-learn just to display the dashboard. The separate training workflow still requires the full project dependencies.

If Windows displays an Application Control policy message for a compiled Python extension (for example, scikit-learn's `_cyutility`), do not disable Windows security controls. Ask the device administrator to review the blocked file/policy. The Streamlit overview and FedAvg teaching playground do not import scikit-learn.
