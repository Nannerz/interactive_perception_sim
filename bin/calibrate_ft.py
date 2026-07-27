"""
calibrate_ft.py - Identify the gravity/bias model for the wrist F/T sensor.

This reproduces the standard real-hardware F/T calibration (Kubus et al.): drive
the arm to several diverse, contact-free orientations, record the raw sensor
wrench at each, and least-squares fit the tool's mass, center of mass, and force/
torque bias. The raw sensor here is PyBullet's joint reaction on the fixed flange
joint (panda_joint8), which transmits exactly the wrench distal to the wrist.

All wrenches are recorded in the HAND frame (panda_hand), matching the frame the
live controller compensates in. The result is written to config/ft_calibration.json.

Because we are in simulation we also compute the *true* mass/COM from getDynamicsInfo
and print it next to the fit as a ground-truth check.

Run:  python bin/calibrate_ft.py
"""

import os
import json
import numpy as np
import pybullet as p
import pybullet_data
from typing import Any

p: Any = p

G = 9.81
N_POSES = 100          # number of contact-free poses to fit
SETTLE_STEPS = 1000    # sim steps to let each pose come to rest
AVG_STEPS = 100        # steps averaged per pose to de-noise the reading
FINGER_OPEN = 0.04    # finger opening held during calibration (matches operation)
MIN_HAND_HEIGHT = 0.20  # reject poses whose hand is too close to the ground


# -----------------------------------------------------------------------------------------------------------
def skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]],
                     [v[2], 0.0, -v[0]],
                     [-v[1], v[0], 0.0]])


# -----------------------------------------------------------------------------------------------------------
def resolve_indices(robot: int) -> tuple[dict[str, int], list[int], list[int], np.ndarray, np.ndarray]:
    """ Resolve the joint/link indices we need, plus movable arm/finger joints and their limits. """
    idxs: dict[str, int] = {}
    arm_idxs: list[int] = []
    finger_idxs: list[int] = []
    lower: list[float] = []
    upper: list[float] = []

    for i in range(p.getNumJoints(robot)):
        info = p.getJointInfo(robot, i)
        name = info[1].decode("utf-8")
        match name:
            case "panda_joint8":
                idxs["flange"] = i
            case "panda_hand_joint":
                idxs["wrist"] = i
            case "panda_finger_joint1":
                idxs["right"] = i
            case "panda_finger_joint2":
                idxs["left"] = i
        if info[2] != p.JOINT_FIXED:
            if "finger" in name:
                finger_idxs.append(i)
            else:
                arm_idxs.append(i)
                lower.append(info[8])
                upper.append(info[9])

    for key in ("flange", "wrist", "right", "left"):
        if key not in idxs:
            raise RuntimeError(f"Could not resolve joint index for '{key}'")

    return idxs, arm_idxs, finger_idxs, np.array(lower), np.array(upper)


# -----------------------------------------------------------------------------------------------------------
def sample_pose(q_lower: np.ndarray, q_upper: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """ Nominal upright posture with the wrist joints (5,6,7) swung widely for
        orientation diversity - what conditions the least-squares fit. """
    q = np.array([0.0, -0.3, 0.0, -1.9, 0.0, 1.6, 0.0])
    q[3] += rng.uniform(-0.6, 0.6)
    q[4] = rng.uniform(-2.7, 2.7)
    q[5] = rng.uniform(0.2, 3.5)
    q[6] = rng.uniform(-2.7, 2.7)
    return np.clip(q, q_lower, q_upper)


# -----------------------------------------------------------------------------------------------------------
def read_pose(robot: int, idxs: dict[str, int]) -> tuple[np.ndarray, np.ndarray, float]:
    """ Average the flange reaction over AVG_STEPS as a 6-wrench in the hand frame.
        Returns (ghat, W_hand, hand_height), where ghat is the gravity direction
        expressed in the hand frame (the regressor for the affine gravity map). """
    W_acc = np.zeros(6)
    for _ in range(AVG_STEPS):
        p.stepSimulation()
        # PyBullet's joint reaction is the force the parent exerts on the child (it
        # supports the distal weight). Negate it so the sensor reports the wrench
        # applied TO the distal body (gravity + environment), i.e. the physical
        # "force on the robot" convention used by the contact-sum and the FSM.
        reaction = -np.array(p.getJointState(robot, idxs["flange"])[2])

        flange_ls = p.getLinkState(robot, idxs["flange"], computeForwardKinematics=True)
        hand_ls = p.getLinkState(robot, idxs["wrist"], computeForwardKinematics=True)
        R_flange = np.array(p.getMatrixFromQuaternion(flange_ls[5])).reshape(3, 3)
        R_hand = np.array(p.getMatrixFromQuaternion(hand_ls[5])).reshape(3, 3)
        Rwh = R_hand.T  # world -> hand

        W_acc[:3] += Rwh @ (R_flange @ reaction[:3])
        W_acc[3:] += Rwh @ (R_flange @ reaction[3:])

    hand_ls = p.getLinkState(robot, idxs["wrist"], computeForwardKinematics=True)
    R_hand = np.array(p.getMatrixFromQuaternion(hand_ls[5])).reshape(3, 3)
    ghat = R_hand.T @ np.array([0.0, 0.0, -1.0])
    return ghat, W_acc / AVG_STEPS, hand_ls[4][2]


# -----------------------------------------------------------------------------------------------------------
def solve_affine_model(Gs: list[np.ndarray], Ws: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ Fit the affine gravity map  W_gravity = Gmat @ ghat + b  by least squares.
        Gmat (6x3) captures mass, COM, cross-axis sensitivity and mount misalignment
        together; b (6) is the sensor bias. Returns (Gmat, b, per_axis_rms). """
    A = np.array([np.concatenate([g, [1.0]]) for g in Gs])   # (N, 4): [ghat, 1]
    B = np.array(Ws)                                          # (N, 6): measured wrench
    X, _, _, _ = np.linalg.lstsq(A, B, rcond=None)            # (4, 6)
    Gmat = X[:3, :].T                                         # (6, 3)
    b = X[3, :]                                               # (6,)
    rms = np.sqrt(((B - A @ X) ** 2).mean(axis=0))
    return Gmat, b, rms


# -----------------------------------------------------------------------------------------------------------
def extract_mass_com(Gmat: np.ndarray) -> tuple[float, np.ndarray]:
    """ Recover point-mass parameters from the affine map, for a ground-truth check.
        Force rows ~ (m g) I -> mass;  torque rows ~ (m g)[com]_x -> com (axial vector). """
    Gf, Gt = Gmat[:3, :], Gmat[3:, :]
    mass = float(np.trace(Gf) / (3.0 * G))
    S = Gt / (mass * G)                                       # ~ [com]_x
    com = np.array([(S[2, 1] - S[1, 2]) / 2,
                    (S[0, 2] - S[2, 0]) / 2,
                    (S[1, 0] - S[0, 1]) / 2])
    return mass, com


# -----------------------------------------------------------------------------------------------------------
def true_mass_com(robot: int, idxs: dict[str, int]) -> tuple[float, np.ndarray]:
    """ Ground-truth distal mass and COM (in the hand frame) from getDynamicsInfo. """
    distal = [idxs["flange"], idxs["wrist"], idxs["right"], idxs["left"]]
    total_m = 0.0
    m_c = np.zeros(3)
    for li in distal:
        m = p.getDynamicsInfo(robot, li)[0]
        com_w = np.array(p.getLinkState(robot, li, computeForwardKinematics=True)[0])
        total_m += m
        m_c += m * com_w
    com_w = m_c / total_m

    hand_ls = p.getLinkState(robot, idxs["wrist"], computeForwardKinematics=True)
    hand_pos = np.array(hand_ls[4])
    R_hand = np.array(p.getMatrixFromQuaternion(hand_ls[5])).reshape(3, 3)
    com_hand = R_hand.T @ (com_w - hand_pos)
    return total_m, com_hand


# -----------------------------------------------------------------------------------------------------------
def main() -> None:
    rng = np.random.default_rng(0)

    # p.connect(p.GUI)
    p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -G)
    robot = p.loadURDF("franka_panda/panda.urdf", useFixedBase=True)

    idxs, arm_idxs, finger_idxs, q_lower, q_upper = resolve_indices(robot)
    p.enableJointForceTorqueSensor(robot, idxs["flange"], enableSensor=1)

    Gs: list[np.ndarray] = []
    Ws: list[np.ndarray] = []

    attempts = 0
    while len(Gs) < N_POSES and attempts < N_POSES * 5:
        attempts += 1
        q = sample_pose(q_lower, q_upper, rng)

        for idx, val in zip(arm_idxs, q):
            p.resetJointState(robot, idx, float(val))
        for idx in finger_idxs:
            p.resetJointState(robot, idx, FINGER_OPEN)

        p.setJointMotorControlArray(robot, arm_idxs, p.POSITION_CONTROL,
                                    targetPositions=q.tolist(), forces=[2000.0] * len(arm_idxs))
        p.setJointMotorControlArray(robot, finger_idxs, p.POSITION_CONTROL,
                                    targetPositions=[FINGER_OPEN] * len(finger_idxs),
                                    forces=[50.0] * len(finger_idxs))

        for _ in range(SETTLE_STEPS):
            p.stepSimulation()

        ghat, W_hand, hand_h = read_pose(robot, idxs)
        if hand_h < MIN_HAND_HEIGHT:
            continue

        Gs.append(ghat)
        Ws.append(W_hand)
        print(f"  pose {len(Gs):2d}/{N_POSES}: W_hand={np.round(W_hand, 3)}")

    if len(Gs) < 4:
        raise RuntimeError(f"Only collected {len(Gs)} valid poses; need >= 4 for a fit")

    Gmat, b, rms = solve_affine_model(Gs, Ws)
    mass_fit, com_fit = extract_mass_com(Gmat)
    m_true, com_true = true_mass_com(robot, idxs)

    model = {
        "type": "affine_gravity",
        "G": Gmat.tolist(),          # 6x3 gravity-direction -> wrench map (hand frame)
        "b": b.tolist(),             # 6   sensor bias (hand frame)
        "verify": {
            "fit_rms": rms.tolist(),
            "mass_fit": mass_fit, "mass_true": float(m_true),
            "com_fit": com_fit.tolist(), "com_true": com_true.tolist(),
            "n_poses": len(Gs),
        },
    }

    config_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config")
    os.makedirs(config_dir, exist_ok=True)
    out_path = os.path.join(config_dir, "ft_calibration.json")
    with open(out_path, "w") as f:
        json.dump(model, f, indent=2)

    print("\n=== F/T affine gravity calibration ===")
    print(f"  poses used : {len(Gs)}")
    print(f"  fit RMS    : F={np.round(rms[:3], 4)} N   T={np.round(rms[3:], 5)} Nm")
    print(f"  mass  fit  : {mass_fit:.4f} kg      true: {m_true:.4f} kg")
    print(f"  com   fit  : {np.round(com_fit, 4)}  true: {np.round(com_true, 4)}")
    print(f"  written to : {out_path}")

    dm = abs(mass_fit - m_true)
    dc = float(np.linalg.norm(com_fit - com_true))
    if dm > 0.03 or dc > 0.015:
        print(f"\n  WARNING: fit disagrees with ground truth (dmass={dm:.4f} kg, dcom={dc:.4f} m).")
    else:
        print("\n  OK: fit matches ground truth within tolerance.")

    
    p.disconnect()


# -----------------------------------------------------------------------------------------------------------
if __name__ == "__main__":
    main()
