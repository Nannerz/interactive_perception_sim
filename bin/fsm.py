# import csv, math, os, time
from collections import defaultdict
import numpy as np
# import pybullet as p
from numpy.typing import NDArray
from typing import TYPE_CHECKING, Any
# p: Any = p
import time
import math
if TYPE_CHECKING:
    from controller import Controller

fx = 0
fy = 1
fz = 2
tx = 3
ty = 4
tz = 5

class FSM:
    def __init__(self, 
                 controller: "Controller", 
                 initial_pos: NDArray[np.float64], 
                 initial_orn: NDArray[np.float64],
                 no_move: bool = False
    ) -> None:

        self.state = "start"
        self.controller = controller
        self.sim_lock = controller.sim_lock
        self.do_timers = controller.do_timers
        self.interval = controller.interval
        self.initial_pos = initial_pos
        self.initial_orn = initial_orn
        self.no_move = no_move

        self.max_speed = 0.15
        self.prev_speed = np.zeros(6)

        # Flags
        self.done = False
        self.touched_once = False
        self.is_touching = False
        self.align_axes = False

        self.align_pos_world = np.zeros(3)
        self.align_quat_world = np.zeros(4)
        self.prev_pos_world = np.zeros(3)
        self.prev_quat_world = np.zeros(4)
        self.rel_angle_sum = np.zeros(3)

        # Force/torque
        self.ft_comp = np.zeros(6)
        self.ft_ema = np.zeros(6)
        self.ft_avg = np.zeros((1, 6))
        self.alpha_ft_ema = 0.9

        self.N = 20
        self.ft_buf = np.zeros((self.N, 6))
        self.ft_idx = 0
        self.ft_samples = 0

        self.kp = {
            "z_initial": 0.8,
            "z": 0.12,
            "grab": 0.3,
            "grab_min": 0.12,
        }
        self.kp_cur = self.kp["z"]

        self.beta = {
            # "aln_y": 200.0,
            "aln_y": 55.0,
            "aln_yaw": 28.0,
            "aln_pitch": 240.0,
        }
        self.recovery_rate = 1.0/400.0

        self.thresh = {
            "fx": 0.01,  # threshold for force in x direction (pitch algn, unused)
            "fz": -0.23,  # threshold for force in z direction (touch)
            "fz_max": -0.50,  # threshold for force in z direction
            "fz_min": -0.05,
            "fy": 0.0015,  # threshold for force in y direction (yaw algn)
            "tx": 0.0012,
            "ty": 0.0001,  # threshold for torque in y direction (pitch algn)
            "tz": 0.006,
        }

        self.aligned = {
            "yaw": False,
            "pitch": False,
            "axes": False,
            "roll": False
        }
        self.check_fz = False
        self.max_y = False
        self.tx_flipped = False
        self.tx_sign = 0
        self.tz_flipped = False
        self.tz_sign = 0
        self.prev_roll_angle = 0
        self.initial_roll_dir = 0
        self.initial_contact_pt = np.zeros(3)
        self.final_contact_pt = np.zeros(3)

        self.fsmstart = 0
        self.interactperceivestart = 0
        self.endtime = 0

        self.testset = 0

        self.timers: dict[str, float] = defaultdict(float)
        self.loop_timers: dict[str, float] = defaultdict(float)

    # -----------------------------------------------------------------------------------------------------------
    def next_state(self) -> dict[str, float]:
        """ Finite state machine to determine next control action """
        self.timers.clear()
        self.loop_timers["prev_time"] = time.perf_counter()
        self.next_timer("fsm_top")
        
        match self.state:
            case "start":
                self.fsmstart = time.perf_counter()
                self.controller.reset_robot_pos()
                self.state = "do_initial_pos"
                self.next_timer("state_start")

            case "do_initial_pos":
                self.state_initial_pos()
                self.next_timer("state_initial_pos")

            case "open_gripper":
                self.state_open_gripper()
                self.next_timer("state_open_gripper")

            case "interact_perceive":
                if self.interactperceivestart == 0:
                    self.interactperceivestart = time.perf_counter()
                    
                if self.no_move:
                    self.controller.toggle_pause_sim(True)
                    self.state = "done"
                else:
                    self.state_interact_perceive()

                self.next_timer("state_interact_perceive")

            case "done":
                self.endtime = time.perf_counter()
                print(f"FSM done. Total time: {self.endtime - self.fsmstart:.3f}s, interact/perceive time: {self.endtime - self.interactperceivestart:.3f}s")
                self.controller.toggle_pause_sim(True)
                # self.controller.shutdown_event.set()


            case _:
                print("WARNING: Unknown FSM state.")
                pass

        return self.timers

    def next_timer(self, timer_name: str) -> None:
        """ Record incremental time between timer calls """
        
        if self.do_timers:
            cur_time = time.perf_counter()
            self.timers[timer_name] = cur_time - self.loop_timers["prev_time"]
            self.loop_timers["prev_time"] = cur_time


    # -----------------------------------------------------------------------------------------------------------
    def state_initial_pos(self) -> None:
        """ Move to desired initial position """
        
        self.controller.mode = "velocity"
        ret = self.controller.do_move_pos(pos_world=self.initial_pos, quat_world=self.initial_orn)
        if ret:
            self.state = "open_gripper"
            print(f"Waiting for gripper to open ...")

    # -----------------------------------------------------------------------------------------------------------
    def state_open_gripper(self) -> None:
        """ Open grippers before starting """
        
        if self.controller.is_gripper_open():
            print(f"Gripper opened")
            self.state = "interact_perceive"
            # self.controller.toggle_pause_sim(True)  # skip pause for auto-run

        else:
            self.controller.open_gripper()

    # -----------------------------------------------------------------------------------------------------------
    def state_interact_perceive(self) -> None:
        """
        Main interact/perceive control function
        
        1. Move in wrist's +Z direction to find object
        2. (Always on) Maintain light contact (Force Z) with object, increasing Z movement speed if force decreases
        3. Continuously estimate contact geometry from force/torque data
        4. Align wrist's pitch and yaw axes with object based on the estimate
        5. Once aligned, move in wrist's Y direction to slide along object & attempt to grab
        6. If max Y movement reached, adjust roll to attempt to grab
        7. If max Z movement reached after alignment, stop and assume object has been grasped
        8. If max Y, Z, and roll movement reached, stop and assume failure
        """

        self.ft_comp = np.array(self.controller.ft_comp)
        alpha_ema = self.alpha_ft_ema
        self.ft_ema = alpha_ema * self.ft_comp + (1 - alpha_ema) * self.ft_ema
        self.controller.ft_ema = self.ft_ema.tolist()

        # Move in the z direction to maintain light contact with object
        twist_contact = self.do_keep_contact()
        
        twist_grab = np.zeros(6)
        twist_roll = np.zeros(6)
        twist_oneshot = np.zeros(6)


        # if self.testset >= 400:
        #     # Apply speed
        #     self.controller.mode = "velocity"
        #     self.controller.set_next_dq(v=np.array([0, 0, 0]), w=np.array([0, 0, 0]), world_frame=False)
        #     # self.prev_speed = speed_total.copy()
        #     return
            
        if not self.aligned["axes"] and self.touched_once:
            # self.testset += 1
            self.update_avg_ft()
            twist_oneshot = self.test_align()
        # if self.aligned["axes"]:

        #     self.update_avg_ft()
        #     relative_pos, relative_angle = self.controller.get_relative_pos(pos_world=self.align_pos_world, quat_world=self.align_quat_world, link_name="wrist")
            
        #     # End if we reach max Z movement
        #     if abs(relative_pos[2]) > 0.04:
        #         print(f"DEBUG reached max movement, relative pos: {[f"{x:.3f}" for x in relative_pos]}")
        #         self.done = True
        #         self.state = "done"
        #         self.controller.set_next_dq(v=np.zeros(3), w=np.zeros(3), world_frame=False)
        #         return

        #     # Roll if TX flips sign or max Y movement reached
        #     if abs(relative_pos[1]) >= 0.08:
        #         self.max_y = True
                
        #     if self.tx_sign * np.sign(self.ft_ema[tx]) < 0 and not self.tx_flipped:
        #         print(f"DEBUG tx flipped!")
        #         self.tx_flipped = True

        #     self.tx_sign = np.sign(self.ft_ema[tx])
                
        #     if self.max_y or self.tx_flipped:
        #     # if (self.max_y or abs(self.ft_ema[tx]) < self.thresh["tx"]) and (self.ft_ema[fz] < self.thresh["fz_min"]):
        #     # if (self.max_y or self.tx_flipped) and (self.ft_ema[fz] < self.thresh["fz_min"]):
        #     # if (self.max_y or (self.tx_flipped and abs(self.ft_ema[tx]) < self.thresh["tx"])) and (self.ft_ema[fz] < self.thresh["fz_min"]):
        #     # if (self.max_y or self.tx_flipped) and (self.ft_ema[fz] < self.thresh["fz_min"]):
        #         # End if max roll
        #         if ((abs(self.prev_roll_angle) > 150.0) 
        #             and (np.sign(self.prev_roll_angle) * np.sign(relative_angle[2])) < 0):
                    
        #             print(f"DEBUG COULD NOT ALIGN ROLL, stopping. Relative pos: {[f"{x:.3f}" for x in relative_pos]}, relative angle: {[f"{x:.3f}" for x in relative_angle]}, prev angle: {self.prev_roll_angle:.3f}, rel angle: {relative_angle[2]:.3f}")
        #             self.done = True
        #             self.state = "done"
        #             self.controller.set_next_dq(v=np.zeros(3), w=np.zeros(3), world_frame=False)
        #             return
                
        #         if abs(self.ft_ema[tz]) > self.thresh["tz"]:
        #             print(f"DEBUG tz TOO HIGH! ENDING")
        #             self.tz_flipped = True
        #             self.done = True
        #             self.state = "done"
        #             self.controller.set_next_dq(v=np.zeros(3), w=np.zeros(3), world_frame=False)
        #             return
        #         elif self.ft_ema[fz] <= self.thresh["fz_min"]:
        #             self.prev_roll_angle = relative_angle[2]
        #             # print(f"DEBUG doing roll. Relative pos: {[f"{x:.3f}" for x in relative_pos]}, relative angle: {[f"{x:.3f}" for x in relative_angle]}, prev angle: {self.prev_roll_angle:.3f}, rel angle: {relative_angle[2]:.3f}")
        #             self.tz_sign = np.sign(self.ft_ema[tz])
        #             twist_roll = self.do_align_roll()
                    
        #         # self.tz_sign = np.sign(self.ft_ema[tz])
        #     else:
        #         twist_grab = self.do_align_y()

        # Sum up all the speed components
        speed_total = np.zeros(6)
        twists_all: list[np.ndarray] = [twist_contact, twist_grab, twist_roll, twist_oneshot]
        for t in twists_all:
            speed_total += t

        # Apply speed
        self.controller.mode = "velocity"
        self.controller.set_next_dq(v=speed_total[:3], w=speed_total[3:], world_frame=False)
        self.prev_speed = speed_total.copy()

    # -----------------------------------------------------------------------------------------------------------
    def update_avg_ft(self) -> None:
        """ Update avg forces/torques with new sample """
        
        self.ft_buf[self.ft_idx] = self.ft_comp
        self.ft_idx = (self.ft_idx + 1) % self.N
        self.ft_samples = min(self.ft_samples + 1, self.N)
        self.ft_avg = self.ft_buf[: self.ft_samples].mean(axis=0)
        self.controller.ft_feeling = self.ft_avg.tolist()

    # -----------------------------------------------------------------------------------------------------------
    def do_keep_contact(self) -> NDArray[np.float64]:
        """ 
        Move in the z direction to maintain light contact with object based on force in z direction 

        Returns:
            twist_contact: 6D twist to apply to wrist to maintain contact
        """

        # small offset so if we are just under, it's still "touching"
        # if self.ft_ema[fz] <= self.thresh["fz_min"] and self.ft_ema[fz] > self.thresh["fz_max"]:
        #     self.is_touching = True
        #     if not self.touched_once:
        #         self.initial_contact_pt = self.controller.get_cur_contact_pt()
        #         self.ft_idx = 0
        #         self.ft_samples = 0
        #         self.ft_buf[:] = 0.0
        #         self.touched_once = True
        # else:
        #     self.is_touching = False

        # if not self.touched_once:
        #     dist = self.controller.get_closest_point()
        #     if dist > 0.005:
        #         kp = self.kp["z_initial"]
        #     else:
        #         kp = self.kp["z"]
        # elif self.aligned["axes"]:
        #     if self.ft_ema[fz] > self.thresh["fz_min"]:
        #         if self.kp_cur < self.kp["grab"]:
        #             self.kp_cur += (self.kp["grab"] - self.kp["grab_min"]) * self.recovery_rate
        #         else:
        #             self.kp_cur = self.kp["grab"]
        #     else:
        #         # if self.kp_cur > self.kp["grab_min"]:
        #         #     self.kp_cur -= (self.kp["grab"] - self.kp["grab_min"]) * self.recovery_rate
        #         # else:
        #         #     self.kp_cur = self.kp["grab_min"]
        #         self.kp_cur = self.kp["grab_min"]

        #     kp = self.kp_cur
        # else:
        #     kp = self.kp["z"]

        self.is_touching = False
        if self.ft_ema[fz] <= -0.07:
            self.is_touching = True
            if not self.touched_once:
                self.initial_contact_pt = self.controller.get_cur_contact_pt()
                self.ft_idx = 0
                self.ft_samples = 0
                self.ft_buf[:] = 0.0
                self.touched_once = True
            

        kp = 0.03

        max_speed = 0.2
        force_diff = self.ft_ema[fz] - self.thresh["fz"]
        # speed = max(-self.max_speed, min(self.max_speed, kp * force_diff))
        speed = max(-max_speed, min(max_speed, kp * force_diff))
        twist_contact = np.array([0, 0, speed, 0, 0, 0])


        return twist_contact

    # -----------------------------------------------------------------------------------------------------------
    def test_align(self) -> NDArray[np.float64]:

        # return np.zeros(6)

        max_speed = 0.2
        mult_theta = 2.0
        mult_phi = 2.0

        right_tip, left_tip = self.controller.get_fingertip_pos_wrist()
        right_finger = self.ft_avg[tx] > 0
        align_r = np.array(right_tip if right_finger else left_tip)
        align_r[0] = 0.0
        alpha_0 = math.atan(-align_r[1] / align_r[2])
        r_lever = math.sqrt(align_r[1]**2 + align_r[2]**2)

        r = align_r
        r_hypot = r_lever

        # tx = r * Fn * sin (a0 - theta)
        # theta = a0 - asin(tx/(r * Fn))
        # Fn = sqrt (Fy^2 + Fz^2)
        theta_denom = r_hypot * math.sqrt(self.ft_avg[fy]**2 + self.ft_avg[fz]**2)
        if not theta_denom or theta_denom < 1e-12:
            theta_denom = 1e-12
        # Clamp: at light contact, measured tx can exceed r*Fn (the max torque a
        # normal force Fn at lever r can produce), pushing asin out of [-1, 1].
        # Saturating means theta maxes out at alpha_0 +/- pi/2 instead of crashing.
        theta_arg = max(-1.0, min(1.0, self.ft_avg[tx] / theta_denom))
        theta = alpha_0 - math.asin(theta_arg)
        
        # ty = r * Fn * sin(phi)
        # phi = asin(ty / (r * Fn))
        # phi = math.asin(self.ft_avg[ty] / (align_r[2] * math.sqrt(self.ft_avg[fx]**2 + self.ft_avg[fz]**2)))
        phi_denom = align_r[2] * math.sqrt(self.ft_avg[fx]**2 + self.ft_avg[fz]**2)
        if not phi_denom or phi_denom < 1e-12:
            phi_denom = 1e-12

        phi_arg = max(-1, min(1.0, self.ft_avg[ty] / phi_denom))
        phi = math.asin(phi_arg)


        speed_theta = max(-max_speed, min(max_speed, mult_theta * theta))
        speed_phi = max(-max_speed, min(max_speed, -1 * mult_phi * phi)) 
        w = np.array([speed_theta, speed_phi, 0])

        v = -np.cross(w, r)
        twist_oneshot = np.concatenate((v, w))

        real_theta, real_phi = self.controller.get_surface_misalign()
        print(f"ALIGN | theta calc={math.degrees(theta):7.2f} real={real_theta:7.2f} err={math.degrees(theta)-real_theta:7.2f} "
              f"| phi calc={math.degrees(phi):7.2f} real={real_phi:7.2f} err={math.degrees(phi)-real_phi:7.2f}")
        print(f"DEBUG theta: {math.degrees(theta)}, tx: {self.ft_avg[tx]}, phi: {math.degrees(phi)}, ty: {self.ft_avg[ty]}, twist: {[f"{x:.4f}, " for x in twist_oneshot]}")
        # {[f"{x:.6f}" for x in twist_roll]}

        return twist_oneshot

    # -----------------------------------------------------------------------------------------------------------
    def do_align_y(self) -> NDArray[np.float64]:
        """
        Move in wrist's Y direction to slide along object

        Returns:
            twist_y: 6D twist to apply to wrist to move in Y direction
        """
        twist_y = np.zeros(6)
        
        # speed = -1 * self.max_speed * math.tanh(self.beta["aln_y"] * self.ft_ema[tx])
        speed = -1 * self.max_speed * math.tanh(self.beta["aln_y"] * self.ft_avg[tx])
        if abs(speed) > self.max_speed:
            speed = self.max_speed * np.sign(speed)

        v_ee: list[float] = [0, speed, 0]
        w_ee: list[float] = [0, 0, 0]

        twist_y = np.array(v_ee + w_ee)

        # print(f"DEBUG y align: tx: {self.ft_ema[tx]:.6f}, y align: {[f"{x:.6f}" for x in twist_y]}")
        return twist_y

    # -----------------------------------------------------------------------------------------------------------
    def do_align_roll(self) -> NDArray[np.float64]:
        """
        Adjust wrist's roll to attempt to grab object

        Returns:
            twist_roll: 6D twist to apply to wrist to adjust roll
        """
        twist_roll = np.zeros(6)

        self.prev_pos_world, self.prev_quat_world = self.controller.get_pos(link_name="wrist")
        max_speed_roll = 0.3

        speed = -1 * max_speed_roll * np.sign(self.ft_ema[tz]) * (1 + (self.ft_ema[tz] / self.thresh["tz"]))
        if self.initial_roll_dir == 0:
            self.initial_roll_dir = np.sign(speed)
        speed = abs(speed) * self.initial_roll_dir
        # speed = 0
        # if abs(self.ft_ema[tz]) > 0.001:
        #     speed = max_speed_roll * np.sign(self.ft_ema[tz])

        if abs(speed) > max_speed_roll:
            speed = max_speed_roll * np.sign(speed)

        v_ee: list[float] = [0, 0, 0]
        w_ee: list[float] = [0, 0, speed]

        twist_roll = np.array(v_ee + w_ee)

        # print(f"DEBUG roll align: speed: {speed:.4f}, tz ema/avg: {self.ft_ema[tz]:.6f}/{self.ft_avg[tz]:.6f}, twist: {[f"{x:.6f}" for x in twist_roll]}")
        return twist_roll
    
    
# -----------------------------------------------------------------------------------------------------------
