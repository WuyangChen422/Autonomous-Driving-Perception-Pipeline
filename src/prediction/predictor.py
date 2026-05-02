import numpy as np

def predict_trajectory(
    track_history: list[dict],
    num_future_steps: int,
) -> list[tuple[float, float]]:
    """
    Main entry point for trajectory prediction called by grading/evaluate.py.
    Now dispatches to the Constant Turn Rate and Velocity (CTRV) model.
    """
    return predict_ctrv(track_history, num_future_steps)

# ====================================================================
# Constant Turn Rate and Velocity (CTRV) Model
# ====================================================================

def predict_ctrv(
    track_history: list[dict],
    num_future_steps: int,
) -> list[tuple[float, float]]:
    """
    Improved trajectory prediction using the CTRV kinematic model.
    Handles turning maneuvers by estimating the yaw rate.
    """
    # Fallback to CV if history is too short for yaw rate calculation
    if len(track_history) < 3:
        return predict_cv(track_history, num_future_steps)

    dt = 0.5  # nuScenes keyframe interval (2Hz)

    last = track_history[-1]
    prev = track_history[-2]

    # Calculate magnitude of velocity (speed)
    v_last = np.hypot(last["vx"], last["vy"])
    v_prev = np.hypot(prev["vx"], prev["vy"])
    
    # Smooth speed and clamp to a reasonable max value to prevent explosions
    v = (v_last + v_prev) / 2.0
    v = min(v, 25.0) 

    # Calculate heading angle (yaw)
    yaw_last = np.arctan2(last["vy"], last["vx"])
    yaw_prev = np.arctan2(prev["vy"], prev["vx"])

    # Calculate time difference
    t_diff = (last["timestamp"] - prev["timestamp"]) / 1e6
    if t_diff <= 0:
        return predict_cv(track_history, num_future_steps)

    # Calculate yaw rate (omega) and map to [-pi, pi]
    yaw_diff = (yaw_last - yaw_prev + np.pi) % (2 * np.pi) - np.pi
    omega = yaw_diff / t_diff
    
    # Clamp extreme turn rates to prevent spinning in place
    omega = np.clip(omega, -0.4, 0.4)

    predictions = []
    x, y = last["x"], last["y"]
    yaw = yaw_last

    for _ in range(num_future_steps):
        if abs(omega) > 1e-4:
            # CTRV integration for turning state
            x_next = x + (v / omega) * (np.sin(yaw + omega * dt) - np.sin(yaw))
            y_next = y - (v / omega) * (np.cos(yaw + omega * dt) - np.cos(yaw))
            yaw += omega * dt
        else:
            # Degrade to Constant Velocity if turn rate is negligible
            x_next = x + v * np.cos(yaw) * dt
            y_next = y + v * np.sin(yaw) * dt

        x, y = x_next, y_next
        predictions.append((float(x), float(y)))

    return predictions


# ====================================================================
# Constant Velocity (CV) Baseline (Fallback)
# ====================================================================

def predict_cv(
    track_history: list[dict],
    num_future_steps: int,
) -> list[tuple[float, float]]:
    """
    Constant-velocity prediction fallback.
    """
    if not track_history:
        return [(0.0, 0.0)] * num_future_steps

    dt = 0.5  # seconds between keyframes

    last = track_history[-1]
    x0 = last["x"]
    y0 = last["y"]

    vx = last.get("vx", 0.0)
    vy = last.get("vy", 0.0)

    if abs(vx) < 1e-6 and abs(vy) < 1e-6 and len(track_history) >= 2:
        prev = track_history[-2]
        t_diff = (last["timestamp"] - prev["timestamp"]) / 1e6 
        if t_diff > 0:
            vx = (last["x"] - prev["x"]) / t_diff
            vy = (last["y"] - prev["y"]) / t_diff

    predictions = []
    for k in range(1, num_future_steps + 1):
        px = x0 + vx * k * dt
        py = y0 + vy * k * dt
        predictions.append((float(px), float(py)))

    return predictions