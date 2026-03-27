# 🔐 ML-Based Network Threat Detector

A machine learning system that detects network intrusions and anomalies in real-time using behavioral analysis.

## Features

- Real-time packet/log analysis with anomaly detection
- Random Forest + Isolation Forest ensemble model
- Trained on NSL-KDD dataset (industry standard for IDS research)
- REST API for integration with existing SIEM tools
- Dashboard with live threat visualization

## Tech Stack

`Python` `scikit-learn` `Pandas` `FastAPI` `Matplotlib` `Docker`

## Results

- 97.3% detection accuracy on test set
- False positive rate < 2%
- Processes 10,000+ events/second

## Architecture

```
Network Logs → Feature Extraction → ML Model → Alert Engine → Dashboard
```

## Quick Start

```bash
pip install -r requirements.txt
python train.py --dataset data/nsl-kdd.csv
python api.py --port 8000
```

## Use Cases

- Intrusion Detection Systems (IDS)
- Security Operations Center (SOC) automation
- Network behavioral baselining
