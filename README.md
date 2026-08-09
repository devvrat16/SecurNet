# DDoS Attack Detection and Mitigation in SDN using Deep Neural Network

An implementation of real-time DDoS detection in a Software-Defined Network using a Deep Neural Network, based on the research paper by Hnamte et al. (2024).

---

## What This Project Does

1. A DNN model is trained on the InSDN dataset (and optionally the Kaggle DDoS balanced dataset) to classify network traffic as normal or attack.
2. A Ryu SDN controller runs in real time, polling OpenFlow flow statistics from switches every 2 seconds.
3. Per-flow features are extracted from the flow stats and fed into the DNN model.
4. If the model predicts attack probability above the threshold (0.8), the controller installs a high-priority drop rule on the switch to block the attacker's source IP.
5. All detections are logged to a CSV file.

The system achieves **99.65% detection accuracy** with **100% precision and recall on normal traffic** (no false positives on legitimate traffic).

---

## Project Structure

```text
EPICS Project/
├── .gitignore                 # Excludes heavy datasets/models and local env files
├── sdn_controller.py            # Ryu SDN controller with live DNN inference
├── train_dnn.py                 # Training script (InSDN + Kaggle datasets)
├── scripts/
│   ├── mininet_topology.py      # 6-switch 18-host Mininet topology (paper Section 4.4)
│   ├── preprocess_insdn.py      # Dataset preprocessing pipeline
│   └── train_ddos.py            # Alternative DNN training from numpy arrays
├── models/
│   ├── ddos_dnn_model.h5        # Trained DNN model (primary)
│   └── ddos_dnn.h5              # Fallback model
├── datasets/
│   ├── InSDN_DatasetCSV/        # InSDN dataset (Normal, OVS, metasploitable-2)
│   ├── Kaggle_DDoS/             # Kaggle DDoS dataset (Balanced + Unbalanced)
│   ├── scaler.pkl               # StandardScaler fitted on training data
│   ├── feature_names.npy        # Ordered feature names used by the model
│   ├── label_encoder.pkl        # Label encoder for traffic classes
│   └── sdn_attack_log.csv       # Runtime detection log (auto-generated)
└── tests/
    └── mock_traffic_test.py     # Controller logic unit tests
```

---

## System Requirements

### OS and Tools
- Linux (Fedora / Ubuntu)
- Python 3.11+
- Mininet + Open vSwitch
- Ryu SDN Framework
- hping3 (for attack simulation)

### Install system dependencies
```bash
sudo apt-get update
sudo apt-get install -y mininet openvswitch-switch hping3
```

### Install Python dependencies
```bash
pip install ryu tensorflow scikit-learn pandas numpy joblib
```

---

## Setup

```bash
cd "/home/kp/Downloads/EPICS Project"
source antigravity_env/bin/activate
```

Verify model artifacts exist:
```bash
ls -lh models/ddos_dnn_model.h5
ls -lh datasets/scaler.pkl datasets/feature_names.npy datasets/label_encoder.pkl
```

If missing, retrain:
```bash
python train_dnn.py
```

---

## Running the Demo

### Terminal 1 — Start Ryu Controller
```bash
cd "/home/kp/Downloads/EPICS Project"
source antigravity_env/bin/activate
python -m ryu.cmd.manager --ofp-tcp-listen-port 6633 sdn_controller.py
```

Wait until you see:
```
Loaded DNN model: .../models/ddos_dnn_model.h5
Loaded 81 feature names.
instantiating app ryu.controller.ofp_handler of OFPHandler
Registered datapath=1 (via features)
...
```

### Terminal 2 — Start Mininet Topology
```bash
sudo mn -c
sudo python3 "/home/kp/Downloads/EPICS Project/scripts/mininet_topology.py"
```

### Terminal 3 — Watch Detection Log
```bash
tail -f "/home/kp/Downloads/EPICS Project/datasets/sdn_attack_log.csv"
```

---

## Running the Attack Simulation

Inside the `mininet>` prompt:

**Step 1 — Send normal traffic (should not trigger detection):**
```bash
h1 ping -c 10 h2
```

**Step 2 — Simulate DDoS SYN flood attack:**
```bash
h3 hping3 -S --flood -p 80 10.0.0.2
```

Let it run for 30 seconds, then press `Ctrl+C`.

**Expected controller output:**
```
DDoS DETECTED dpid=1 src=10.0.0.3 dst=10.0.0.2 p=1.0000
Blocked attacker IP: 10.0.0.3
```

**Expected log file entry:**
```
timestamp,dpid,src_ip,dst_ip,src_port,dst_port,protocol,packet_count,byte_count,duration,attack_probability
1774864246,1,10.0.0.3,10.0.0.2,0,80,6,83617,4515318,0.04,1.0
```

---

## Detection Logic

| Parameter | Value |
|---|---|
| Poll interval | 2.0 seconds |
| Minimum packet rate to evaluate | 100 packets/s |
| Attack probability threshold | 0.8 (80%) |
| Block rule priority | 100 (high) |
| Model architecture | 4-layer DNN: 128→256→128→128 neurons |
| Optimizer | Adam (lr=0.0001) |
| Training epochs | 30 |
| Activation | ReLU (hidden), Softmax (output) |

---

## Model Performance

Trained on InSDN + Kaggle DDoS Balanced datasets combined:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Normal | 1.00 | 1.00 | 1.00 |
| DDoS | 0.99 | 1.00 | 0.99 |
| DoS | 1.00 | 1.00 | 1.00 |
| Probe | 1.00 | 1.00 | 1.00 |
| BFA | 0.98 | 0.99 | 0.98 |
| **Overall** | **1.00** | **1.00** | **1.00** |

**Overall accuracy: 99.65%**

---

## Network Topology (Paper Section 4.4)

```
h1  h2  h3        h4  h5  h6        h7  h8  h9
 \  |  /           \  |  /           \  |  /
  [s1]──────────[s2]──────────[s3]
                  |
                  |
  [s4]──────────[s5]──────────[s6]
 /  |  \           /  |  \           /  |  \
h10 h11 h12      h13 h14 h15      h16 h17 h18

All switches connected to Ryu Controller via OpenFlow 1.3 (port 6633)
```

- 6 switches (s1–s6), 18 hosts (h1–h18), 3 hosts per switch
- OpenFlow 1.3 protocol
- Controller: Ryu on port 6633

---

## Known Behaviour

- First observation of a new flow is skipped — no delta exists yet. Detection begins from the second polling cycle onward.
- Detection generally triggers within 4–6 seconds of a flood attack starting.
- Blocking is source-IP based and persists until the controller or network is restarted.
- Not all switches may register on every run due to a race condition between OVS 3.6 and Ryu's event loop on newer Linux kernels. Detection still works on registered switches.
- The attack simulation host (h3) must be on a registered switch for detection to work.

---

## Troubleshooting

**Controller shows no `Registered datapath` lines:**
Restart both the controller and the Mininet topology. Ensure the controller starts before Mininet.

**No DDoS DETECTED after flood:**
Run the flood for at least 30 seconds. The controller needs 2+ polling cycles to compute flow deltas.

**`ModuleNotFoundError: No module named 'joblib'`:**
```bash
pip install joblib numpy pandas scikit-learn tensorflow
```

**`eventlet.wsgi` attribute error:**
Apply the wsgi.py patch described in the setup notes, or reinstall Ryu inside the virtualenv.

---

## Reference

Hnamte, V., Najar, A.A., Nhung-Nguyen, H., Hussain, J., Sugali, M.N. (2024).
*DDoS attack detection and mitigation using deep neural network in SDN environment.*
Computers & Security, 138, 103661.
https://doi.org/10.1016/j.cose.2023.103661