# Smart Electrical Fault Prediction System

A Machine Learning-based Smart Electrical Fault Prediction System that uses real-time simulated sensor data (Digital Twin approach) to detect and predict electrical faults before they occur.

---

## Project Overview

Electrical equipment failures can cause power interruptions, downtime, and high maintenance costs. Traditional systems only detect faults after they happen. This project uses **Machine Learning** to predict faults in advance by analyzing simulated electrical parameters.

The system acts as a **software-based Digital Twin** of an electrical monitoring system — no physical sensors or hardware required.

---

## Key Features

- Real-time electrical parameter simulation (Voltage, Current, Temperature, Power, Frequency)
- Generation of 25,000 sample dataset with 5 different conditions
- Machine Learning models: Decision Tree, Random Forest, and XGBoost
- Best performing model: **Random Forest (98.12% accuracy)**
- Interactive real-time monitoring dashboard built with Streamlit
- Two modes: Live Simulation & Manual Input
- Fault prediction with confidence scores

---

## Fault Categories

| Label | Condition              |
|-------|------------------------|
| 0     | Normal                 |
| 1     | Overload               |
| 2     | Overheating            |
| 3     | Voltage Instability    |
| 4     | Short Circuit Risk     |

---

## Tech Stack

- **Language:** Python 3
- **Libraries:** Pandas, NumPy, Scikit-learn, XGBoost, Joblib
- **Visualization & Dashboard:** Streamlit, Matplotlib, Seaborn
- **Model Persistence:** Joblib

---

## Project Structure
