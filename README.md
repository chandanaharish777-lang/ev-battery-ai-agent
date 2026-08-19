#  Autonomous EV Battery Health & Safety Agent

An end-to-end, industry-grade MLOps data engineering and machine learning system that serves as an autonomous safety agent for electric vehicle lithium-ion battery cells. This application monitors high-speed telemetry streams, engineers domain-specific physical metrics, and leverages a trained machine learning classification brain wrapped in deterministic engineering safety guardrails to mitigate thermal runaway hazards in real time.

##  Live Application Showcase
👉 **[Click Here to Test the Live AI Safety Agent Web Application](https://streamlit.app)**

---

##  Core Systems Architecture & Workflow

The system is built sequentially across a 30-day agile engineering implementation pipeline:

1. **Perceive (Data Engineering Pipeline):** Ingests multi-cycle operational battery sensor logs (Voltage, Current, Temperature, Internal Resistance). Implements dynamic **Mean Imputation** to seamlessly repair data gaps caused by real-world IoT hardware glitches.
2. **Reason (Feature Engineering & Core ML Brain):** Engineers an electrical physics parameter, **Voltage Drop Estimation ($V = I \times R$)**, to provide deep domain context to the models. Employs a highly optimized **Random Forest Classifier** achieving a elite **99% predictive accuracy** and **0.99 hazard recall rating**, vastly outperforming Support Vector Machine (SVM) baselines.
3. **Act (Deterministic Safety Agent Layer):** Wraps the machine learning algorithm inside a strict hardware fallback rule. If cell temperature crosses **52°C**, the agent bypasses model inference to force an immediate emergency safe-state relay isolation protocol.
4. **Deploy (Cloud serving infrastructure):** Containers are fully version-controlled locally using **Git** and hosted live via an interactive **Streamlit Community Cloud** dashboard showcasing automated real-time IoT stress-test simulation streams.

---

##  Feature Importance Analysis Insights

During system validation, internal model property evaluations revealed the following sensor priority distribution weights:
*   **Internal Resistance:** 68.52% (Primary physical indicator of capacity loss and structural cell aging)
*   **Engineered Voltage Drop Estimate ($I \times R$):** 23.89% (Bypasses ambient noise by explicitly targeting active loading stresses)
*   **Core Temperature / Voltage / Current:** Remaining marginal baseline distribution shares.

---

##  Repository File Structures

*   `app.py` - The core application script managing the Streamlit visual grid, automated session-state IoT streaming loops, and integrated guardrail logic.
*   `ev_battery_ai_model (1).joblib` - The calibrated, frozen Random Forest classifier binary brain file.
*   `ev_battery_scaler (1).joblib` - The Z-score standardization scaling profile parameter matrix preventing decimal range feature bias.
*   `requirements.txt` - The explicit dependency mapping framework detailing Python module limits for remote cloud installation.

---

##  Local Development Re-run Guide

To run this dashboard webpage application server locally on your physical machine setup:

1. Clone this repository directory down to your operating system.
2. Launch your command prompt terminal inside the folder and execute the installation requirements checklist:
   ```bash
   pip install -r requirements.txt
   ```
3. Initialize the live hosting web server loop by running:
   ```bash
   python -m streamlit run app.py
   ```
