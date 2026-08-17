import numpy as np
import pandas as pd
import os

def generate_electrical_data(n_samples=20000, save_path="../data/electrical_data.csv"):
    np.random.seed(42)

    # ========== NORMAL CONDITIONS ==========
    n_normal = int(n_samples * 0.60)  # 60% Normal

    voltage_normal = np.random.normal(230, 5, n_normal)
    current_normal = np.random.normal(10, 1.5, n_normal)
    temperature_normal = np.random.normal(45, 5, n_normal)
    frequency_normal = np.random.normal(50, 0.2, n_normal)
    power_normal = voltage_normal * current_normal * np.random.uniform(0.85, 0.95, n_normal)

    normal_data = pd.DataFrame({
        "Voltage": voltage_normal,
        "Current": current_normal,
        "Temperature": temperature_normal,
        "Power": power_normal,
        "Frequency": frequency_normal,
        "Fault_Type": 0  # Normal
    })

    # ========== OVERLOAD ==========
    n_overload = int(n_samples * 0.10)

    voltage_ol = np.random.normal(225, 8, n_overload)
    current_ol = np.random.normal(18, 2.5, n_overload)          # High current
    temperature_ol = np.random.normal(65, 8, n_overload)        # Higher temp
    frequency_ol = np.random.normal(49.8, 0.3, n_overload)
    power_ol = voltage_ol * current_ol * np.random.uniform(0.8, 0.9, n_overload)

    overload_data = pd.DataFrame({
        "Voltage": voltage_ol,
        "Current": current_ol,
        "Temperature": temperature_ol,
        "Power": power_ol,
        "Frequency": frequency_ol,
        "Fault_Type": 1  # Overload
    })

    # ========== OVERHEATING ==========
    n_overheat = int(n_samples * 0.10)

    voltage_oh = np.random.normal(228, 6, n_overheat)
    current_oh = np.random.normal(12, 2, n_overheat)
    temperature_oh = np.random.normal(85, 10, n_overheat)       # Very high temperature
    frequency_oh = np.random.normal(50, 0.25, n_overheat)
    power_oh = voltage_oh * current_oh * np.random.uniform(0.8, 0.9, n_overheat)

    overheat_data = pd.DataFrame({
        "Voltage": voltage_oh,
        "Current": current_oh,
        "Temperature": temperature_oh,
        "Power": power_oh,
        "Frequency": frequency_oh,
        "Fault_Type": 2  # Overheating
    })

    # ========== VOLTAGE INSTABILITY ==========
    n_voltage = int(n_samples * 0.10)

    voltage_vi = np.random.normal(195, 15, n_voltage)           # Low / fluctuating voltage
    current_vi = np.random.normal(11, 2, n_voltage)
    temperature_vi = np.random.normal(50, 6, n_voltage)
    frequency_vi = np.random.normal(49.5, 0.5, n_voltage)
    power_vi = voltage_vi * current_vi * np.random.uniform(0.75, 0.9, n_voltage)

    voltage_data = pd.DataFrame({
        "Voltage": voltage_vi,
        "Current": current_vi,
        "Temperature": temperature_vi,
        "Power": power_vi,
        "Frequency": frequency_vi,
        "Fault_Type": 3  # Voltage Instability
    })

    # ========== SHORT CIRCUIT RISK ==========
    n_short = n_samples - (n_normal + n_overload + n_overheat + n_voltage)

    voltage_sc = np.random.normal(210, 20, n_short)
    current_sc = np.random.normal(28, 5, n_short)               # Very high current
    temperature_sc = np.random.normal(75, 12, n_short)
    frequency_sc = np.random.normal(48.5, 1.0, n_short)
    power_sc = voltage_sc * current_sc * np.random.uniform(0.7, 0.85, n_short)

    short_data = pd.DataFrame({
        "Voltage": voltage_sc,
        "Current": current_sc,
        "Temperature": temperature_sc,
        "Power": power_sc,
        "Frequency": frequency_sc,
        "Fault_Type": 4  # Short Circuit Risk
    })

    # Combine all data
    df = pd.concat([normal_data, overload_data, overheat_data, voltage_data, short_data], ignore_index=True)

    # Shuffle the dataset
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Round values for realism
    df = df.round(2)

    # Create folder if it doesn't exist
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # Save to CSV
    df.to_csv(save_path, index=False)
    print(f"✅ Dataset generated successfully!")
    print(f"📁 Saved at: {save_path}")
    print(f"📊 Total samples: {len(df)}")
    print("\nFault Type Distribution:")
    print(df["Fault_Type"].value_counts().sort_index())

    return df


if __name__ == "__main__":
    generate_electrical_data(n_samples=25000)