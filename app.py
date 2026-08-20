import streamlit as st
import joblib
import pandas as pd
import numpy as np
import os
import time

# 1. Configure page framework layout
st.set_page_config(page_title="EV Battery Safety Agent", layout="wide")

st.title("🛡️ Autonomous EV Battery Health & Safety Agent")
st.write("Real-time sensory telemetry tracking and predictive thermal hazard mitigation.")
st.markdown("---")

# 2. SMART CACHE LOAD
@st.cache_resource
def load_serialized_ai_brain():
    all_files = os.listdir('.')
    scaler_matches = [f for f in all_files if 'scaler' in f.lower() and f.endswith('.joblib')]
    model_matches = [f for f in all_files if 'model' in f.lower() and f.endswith('.joblib')]
    
    if not scaler_matches or not model_matches:
        raise FileNotFoundError("Could not find matching .joblib files in the folder dashboard track.")
        
    scaler = joblib.load(scaler_matches[0])
    model = joblib.load(model_matches[0])
    return scaler, model

try:
    app_scaler, app_model = load_serialized_ai_brain()
    engine_status = "ONLINE"
except Exception as e:
    engine_status = f"OFFLINE - Error loading model assets: {str(e)}"

# 3. SETUP USER INTERFACE CONTROLS & PLACEHOLDERS
st.sidebar.header("📊 Live Telemetry Inputs")

# Create placeholder slots in the sidebar layout so they can be modified dynamically
telemetry_status_box = st.sidebar.empty()
v_holder = st.sidebar.empty()
i_holder = st.sidebar.empty()
t_holder = st.sidebar.empty()
r_holder = st.sidebar.empty()

st.sidebar.markdown("---")
st.sidebar.subheader("🔌 IoT Stress-Test Simulation")
st.sidebar.write("Simulate an incoming high-speed telemetry stream from an aging cell during fast-charging.")
trigger_sim = st.sidebar.button("🚀 Trigger Real-Time IoT Stream Loop")

# 4. DEFAULT CONTROL CONFIGURATIONS
voltage_in = 3.70
current_in = 15.0
temp_in = 30.0
res_in = 0.01500

# 5. EXECUTE AUTOMATED REAL-TIME STREAM INTERACTION IF CLICKED
if trigger_sim:
    telemetry_stages = [
        {"v": 3.80, "i": 15.0, "t": 32.0, "r": 0.01200, "log": "Phase 1: Safe ambient charging profile active. Scanning cell geometry baseline..."},
        {"v": 3.65, "i": 45.0, "t": 48.0, "r": 0.04500, "log": "Phase 2: Fast Charging Active. High current load detected, internal resistance scaling up..."},
        {"v": 3.20, "i": 55.0, "t": 56.0, "r": 0.09500, "log": "Phase 3: Critical Thermal Acceleration Event! Bypassing ML layers for emergency override..."}
    ]
    
    # Create empty containers for main view animation overrides
    main_alert_holder = st.empty()
    main_chart_holder = st.empty()
    
    # Initialize your new custom animated loading widgets inside the sidebar panel
    progress_bar_holder = st.sidebar.progress(0)
    
    for idx, stage in enumerate(telemetry_stages):
        voltage_in = stage["v"]
        current_in = stage["i"]
        temp_in = stage["t"]
        res_in = stage["r"]
        
        # Dynamic calculation to translate index into a clean percentage bar scale
        progress_percentage = int(((idx + 1) / len(telemetry_stages)) * 100)
        progress_bar_holder.progress(progress_percentage, text=f"📡 Ingesting Telemetry Frame {idx + 1}/3 ({progress_percentage}%)")
        
        # Repaint Sidebar Meters Live
        telemetry_status_box.info(f"📊 **System Status:**\n\n_{stage['log']}_")
        v_holder.metric("Cell Voltage (V)", f"{voltage_in:.2f} V")
        i_holder.metric("Pack Current (A)", f"{current_in:.1f} A")
        t_holder.metric("Cell Temperature (°C)", f"{temp_in:.1f} °C")
        r_holder.metric("Internal Resistance (Ω)", f"{res_in:.5f} Ω")
        
        # Calculate Math Features
        voltage_drop_est = current_in * res_in
        live_telemetry_matrix = pd.DataFrame([{'Voltage': voltage_in, 'Current': current_in, 'Temperature': temp_in, 'InternalResistance': res_in, 'Voltage_Drop_Est': voltage_drop_est}])
        
        # Evaluate Intelligence Decisions
        scaled_telemetry_array = app_scaler.transform(live_telemetry_matrix)
        ai_raw_prediction = app_model.predict(scaled_telemetry_array)
        
        if temp_in > 52.0:
            final_agent_decision = 1
            mitigation_reason = "🚨 OVERRIDE TRIP: Hardware boundary threshold exception! Core temperature exceeds 52.0°C."
        else:
            final_agent_decision = ai_raw_prediction
            mitigation_reason = "🤖 AI INSIGHT: Environmental parameters processed within model safety limits."
            
        # Animate Main Interface Cards inside the wrapper slot
        with main_alert_holder.container():
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("⚙️ Safety Agent Decision Status")
                if final_agent_decision == 0:
                    st.success("🟢 CELL STATUS: HEALTHY OPERATIONAL REGIME")
                else:
                    st.error("🔴 CRITICAL WARNING: IMMINENT HAZARD FLAGGED")
            with col2:
                st.subheader("📈 Computation View")
                st.metric(label="Voltage Drop Estimate (V)", value=f"{voltage_drop_est:.4f} V")
                st.caption(f"Logs: {mitigation_reason}")
                
        # Animate Charts inside the wrapper slot
        with main_chart_holder.container():
            cycles_timeline = np.arange(1, 101)
            sim_res = res_in + (cycles_timeline * 0.0002)
            sim_v_drop = current_in * sim_res
            chart_data = pd.DataFrame({'Cycle': cycles_timeline, 'Resistance': sim_res, 'Drop': sim_v_drop})
            
            cc1, cc2 = st.columns(2)
            with cc1:
                st.line_chart(data=chart_data, x='Cycle', y='Resistance', color='#1f77b4')
            with cc2:
                st.line_chart(data=chart_data, x='Cycle', y='Drop', color='#ff7f0e')
                
        time.sleep(2.5) # Wait 2.5 seconds to watch numbers scale before next run
    
    # Remove the progress loading widget cleanly once the packet streaming loop finishes
    progress_bar_holder.empty()
    telemetry_status_box.success("✅ IoT Telemetry stream loop complete. Core pipeline synced.")


# 6. RENDER STANDARD FALLBACK UI WIDGETS IF STREAM IS IDLE
else:
    # Render interactive input controls into the placeholders
    telemetry_status_box.info("Status: Awaiting IoT stream trigger inputs.")
    voltage_in = v_holder.number_input("Cell Voltage (V)", min_value=2.5, max_value=4.5, value=float(voltage_in), step=0.01)
    current_in = i_holder.number_input("Pack Current (A)", min_value=0.0, max_value=60.0, value=float(current_in), step=0.5)
    temp_in = t_holder.number_input("Cell Temperature (°C)", min_value=10.0, max_value=80.0, value=float(temp_in), step=0.5)
    res_in = r_holder.number_input("Internal Resistance (Ω)", min_value=0.00100, max_value=0.20000, value=float(res_in), step=0.00005, format="%.5f")
    
    # Standard static math evaluation
    voltage_drop_est = current_in * res_in
    live_telemetry_matrix = pd.DataFrame([{'Voltage': voltage_in, 'Current': current_in, 'Temperature': temp_in, 'InternalResistance': res_in, 'Voltage_Drop_Est': voltage_drop_est}])
    
    if engine_status == "ONLINE":
        scaled_telemetry_array = app_scaler.transform(live_telemetry_matrix)
        ai_raw_prediction = app_model.predict(scaled_telemetry_array)
        if temp_in > 52.0:
            final_agent_decision = 1
            mitigation_reason = "🚨 OVERRIDE TRIP: Core temperature exceeds 52.0°C."
        else:
            final_agent_decision = ai_raw_prediction[0]
            mitigation_reason = "🤖 AI INSIGHT: System operational within safe bounds."
    else:
        final_agent_decision = -1
        mitigation_reason = "Model pipeline offline."
        
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("⚙️ Safety Agent Decision Status")
        if final_agent_decision == 0:
            st.success("🟢 CELL STATUS: HEALTHY OPERATIONAL REGIME")
        else:
            st.error("🔴 CRITICAL WARNING: IMMINENT HAZARD FLAGGED")
    with col2:
        st.subheader("📈 Real-time Computation Analytics View")
        st.metric(label="Voltage Drop Estimate (V)", value=f"{voltage_drop_est:.4f} V")
        st.caption(f"Logs: {mitigation_reason}")
        
    cycles_timeline = np.arange(1, 101)
    sim_res = res_in + (cycles_timeline * 0.0002)
    sim_v_drop = current_in * sim_res
    chart_data = pd.DataFrame({'Cycle': cycles_timeline, 'Resistance': sim_res, 'Drop': sim_v_drop})
    
    st.markdown("---")
    cc1, cc2 = st.columns(2)
    with cc1:
        st.line_chart(data=chart_data, x='Cycle', y='Resistance', color='#1f77b4')
    with cc2:
        st.line_chart(data=chart_data, x='Cycle', y='Drop', color='#ff7f0e')
