import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import logging
from src.config import *


def get_ieee9_bus_data():
    """Returns standard IEEE 9-bus system parameters."""
    gen_data = {
        "H": np.array([23.64, 6.4, 3.01]),
        # --- DEBUGGING/SANITY CHECK SETTINGS ---
        # Increased damping to make the system more stable and predictable.
        # Revert to a smaller value for a more challenging dataset.
        "D": np.array([0.05, 0.05, 0.05]),  # Original: [0.005, 0.005, 0.005]
        "P_m": np.array([0.716, 1.63, 0.85]),
        "E": np.array([1.025, 1.025, 1.025]),
    }
    Y_bus = np.array(
        [
            [1.0 - 0.0j, -0.2 - 0.5j, -0.3 - 0.4j, 0, -0.5 + 0.1j, 0, 0, 0, 0],
            [-0.2 - 0.5j, 1.5 - 0.0j, -0.4 - 0.3j, 0, 0, -0.9 + 0.2j, 0, 0, 0],
            [
                -0.3 - 0.4j,
                -0.4 - 0.3j,
                2.0 - 0.0j,
                -0.6 - 0.2j,
                0,
                0,
                -0.7 + 0.1j,
                0,
                0,
            ],
            [0, 0, -0.6 - 0.2j, 1.2 - 0.0j, -0.3 - 0.1j, -0.3 - 0.1j, 0, 0, 0],
            [
                -0.5 + 0.1j,
                0,
                0,
                -0.3 - 0.1j,
                1.8 - 0.0j,
                -0.4 - 0.3j,
                0,
                -0.6 + 0.1j,
                0,
            ],
            [
                0,
                -0.9 + 0.2j,
                0,
                -0.3 - 0.1j,
                -0.4 - 0.3j,
                2.1 - 0.0j,
                0,
                0,
                -0.5 + 0.1j,
            ],
            [0, 0, -0.7 + 0.1j, 0, 0, 0, 1.4 - 0.0j, -0.3 - 0.2j, -0.4 - 0.2j],
            [0, 0, 0, 0, -0.6 + 0.1j, 0, -0.3 - 0.2j, 1.6 - 0.0j, -0.7 - 0.1j],
            [0, 0, 0, 0, 0, -0.5 + 0.1j, -0.4 - 0.2j, -0.7 - 0.1j, 2.0 - 0.0j],
        ],
        dtype=np.complex64,
    )
    load_data = {"P_L": np.array([0, 0, 0, 0, 1.25, 0.9, 1.0, 0, 0])}
    return gen_data, Y_bus, load_data


def swing_equation_system(t, y, gen_data, Y_bus, load_data, wind_Pm, disturbance_Pl):
    num_gen = len(gen_data["H"])
    delta, omega = y[0:num_gen], y[num_gen:]
    P_e, E = np.zeros(num_gen), gen_data["E"]
    for i in range(num_gen):
        for j in range(NUM_BUSES):
            V_j = 1.0
            mag_Y_ij, angle_Y_ij = np.abs(Y_bus[i, j]), np.angle(Y_bus[i, j])
            delta_j = delta[j] if j < num_gen else 0
            P_e[i] += E[i] * V_j * mag_Y_ij * np.cos(delta[i] - delta_j - angle_Y_ij)
    P_m = gen_data["P_m"].copy()
    P_m[0] = wind_Pm(t)
    P_L = load_data["P_L"].copy()
    if DISTURBANCE_START_TIME <= t <= DISTURBANCE_END_TIME:
        P_L[DISTURBANCE_BUS_IDX] += disturbance_Pl
    P_m_net = P_m - P_L[GEN_BUS_INDICES]
    d_delta_dt = omega
    d_omega_dt = (P_m_net - P_e - gen_data["D"] * omega) / (2 * gen_data["H"])
    return np.concatenate((d_delta_dt, d_omega_dt))


def generate_grid_data():
    logging.info("--- Generating complex multivariate grid data ---")
    gen_data, Y_bus, load_data = get_ieee9_bus_data()
    num_gen = len(gen_data["H"])
    dt = T_SPAN_END / N_POINTS
    wind_process = np.zeros(N_POINTS)
    wind_process[0] = WIND_MU
    for i in range(1, N_POINTS):
        dW = np.random.normal(0, np.sqrt(dt))
        wind_process[i] = (
            wind_process[i - 1]
            + WIND_THETA * (WIND_MU - wind_process[i - 1]) * dt
            + WIND_SIGMA * dW
        )
    t_eval = np.linspace(0, T_SPAN_END, N_POINTS)

    def wind_Pm_interp(t):
        return np.interp(t, t_eval, wind_process)

    y0 = np.zeros(2 * num_gen)
    logging.info("Solving coupled swing equations for the 9-bus system...")
    sol = solve_ivp(
        swing_equation_system,
        [0, T_SPAN_END],
        y0,
        t_eval=t_eval,
        args=(gen_data, Y_bus, load_data, wind_Pm_interp, DISTURBANCE_MAGNITUDE),
        method="RK45",
    )
    omega_gen = sol.y[num_gen:]
    bus_freq_dev = np.zeros((N_POINTS, NUM_BUSES))
    if REALISTIC_MAPPING:
        admittance_mag = np.abs(Y_bus)
        weights = 1.0 / (1.0 / (admittance_mag + 1e-9) + 1e-9)
        for i in range(NUM_BUSES):
            bus_weights = weights[i, GEN_BUS_INDICES]
            normalized_weights = bus_weights / np.sum(bus_weights)
            bus_freq_dev[:, i] = np.dot(normalized_weights, omega_gen)
    else:  # Simplified mapping
        bus_freq_dev[:, 0:5] = omega_gen[0, :][:, np.newaxis]
        bus_freq_dev[:, 5:7] = omega_gen[1, :][:, np.newaxis]
        bus_freq_dev[:, 7:9] = omega_gen[2, :][:, np.newaxis]
    col_names = [f"bus_{i+1}_freq_dev" for i in range(NUM_BUSES)]
    df = pd.DataFrame(bus_freq_dev, columns=col_names)
    df.insert(0, "time", sol.t)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    logging.info(f"Multivariate grid data generated and saved to {DATA_PATH}")
    plt.figure(figsize=(15, 8))
    for i in range(NUM_BUSES):
        plt.plot(
            df["time"],
            df[f"bus_{i+1}_freq_dev"],
            label=f"Bus {i+1} Freq Dev",
            alpha=0.7,
        )
    plt.title("Generated Grid Frequency Deviation (9-Bus System with Wind)")
    plt.xlabel("Time (s)"), plt.ylabel("Frequency Deviation (p.u.)")
    plt.legend(loc="upper right", ncol=3), plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plot_path = DATA_DIR / "generated_multivariate_data_plot.png"
    plt.savefig(plot_path)
    logging.info(f"Data plot saved to {plot_path}")
    plt.close()
