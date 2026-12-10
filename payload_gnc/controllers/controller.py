import numpy as np

from dataclasses import dataclass
from enum import Enum, auto

import pfh.glidersim as gsim

from payload_gnc.gsim_helper import *
from payload_gnc.controllers.pid import PID_Orbital, PID_Radial
from payload_gnc.logger import Log
from payload_gnc.controllers.body import Body

# ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
# ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––





class FP(Enum):
    STABILISATION = auto()
    APPROACH = auto()
    LOOP = auto()
    LANDED = auto()





class GN_Controller:

    class Phase:

        def __init__(self, now, time, pos, goal_pos):
            self.now: FP = now
            self.ex: FP = now
            self.time_now: float = time
            self.time_ex: float = time
            self.pos_now: np.ndarray = pos
            self.pos_ex: np.ndarray = pos
            self.goal_pos: np.ndarray = goal_pos

        def __eq__(self, other):
            if isinstance(other, GN_Controller.Phase):
                return self.now == other.now

            if isinstance(other, FP):
                return self.now == other

        def __str__(self):
            return str(self.now)

        def set(self, phase, time, pos, goal_pos):

            self.ex = self.now
            self.time_ex = self.time_now
            self.pos_ex = self.pos_now

            self.now = phase
            self.time_now = float(time)

            self.pos_now = np.array(pos, dtype=float, copy=True)
            self.goal_pos = np.array(goal_pos, dtype=float, copy=True)

    def __init__(self, log: Log, config, initial_position):

        # VERBOSE ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
        self.VRB_ID = "GNC"
        self.vrb_phase = True
        self.vrb_landed = True
        self.vrb_init = True
        self.vrb_loop = True

        # CONFIG –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

        self.dt = config["dt"]

        self.stabilisation_time = config["stabilisation_time"]

        # Status ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

        self.time = 0
        self.is_landed = False
        self.is_goal_reached = False
        self.is_goal_reached_XY = False

        # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

        self.loops_nb = None
        self.h_loop = None
        self.center_pos = None
        self.r = None

        self.init_r_coeff = config["init_r_coeff"]
        self.opti_loops_nb = config["opti_loops_nb"]
        self.init_circle_pos = None
        self.init_circle_side = None
        # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

        self.B = Body(goal_position=np.asarray(config["goal_position"]),
                      initial_position=np.asarray(initial_position))

        self.PID_O = PID_Orbital(config["pid_O"],
                                 config["dt"],
                                 config["max_brake"],
                                 goal_pos=self.B.goal_pos)

        self.C = self.PID_O

        self.C_R = PID_Radial(config["pid_R"], config["dt"])

        self.L = log

        self.P = self.Phase(FP.STABILISATION, self.time, self.B.init_pos, goal_pos=self.B.goal_pos)

    # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
    # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
    # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

    def __print_landed(self):
        if self.vrb_landed:
            print_message(self.VRB_ID, "! –––––––––– LANDED –––––––––– !", self.time)

    def __print_center(self):
        if self.vrb_init:
            text = f"Init center=[{', '.join(f'{pos:.2f}' for pos in self.center_pos)}], R={self.r:.1f}"
            print_message(self.VRB_ID, text, self.B.time)

    def __print_loop_no_found(self, r_pot):
        if self.vrb_loop and len(r_pot) == 0:
            print_message(self.VRB_ID, "NO LOOP FOUND, BLYAT'!", self.time)

    # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

    def __set_phase(self, phase):

        self.P.set(phase, self.time, self.B.pos, self.B.goal_pos)

        if self.vrb_phase:
            print_change(self.VRB_ID, self.P.ex, self.P.now, self.time)

    # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

    def __get_r_loop_h(self, h, angle=2 * np.pi):
        speed_xy = self.B.get_speed(Body.ST.XY)

        duration = h / self.B.vel[Z]

        return float(duration * speed_xy / abs(angle))

    def __get_r(self, h, angle=(2 * np.pi)):

        speed_xy = self.B.get_speed(Body.ST.XY)
        duration = h / self.B.vel[Z]
        return duration * speed_xy / abs(angle)

    # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

    def __is_stabilisation_done(self):
        return self.time >= self.stabilisation_time

    # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

    def __init_circle(self):
        pos = self.B.pos[: XY]
        goal = self.B.goal_pos[: XY]
        self.center_pos = [0, 0, self.B.pos[Z]]

        to_goal = pos - goal
        to_goal_norm = np.linalg.norm(to_goal)
        to_goal_dir = to_goal / to_goal_norm

        # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

        self.r = to_goal_norm / self.init_r_coeff
        self.center_pos[: XY] = goal + to_goal_dir * self.r

        self.__print_center()

    def __init_loops(self):

        direction = self.center_pos[: XY] - self.B.goal_pos[: XY]
        self.center_dir = direction / np.linalg.norm(direction)

        B = self.B
        self.center_pos = self.B.pos.copy()

        h = max(float(B.goal_pos[Z] - B.pos[Z]), 0.0)

        loop_nb = 1
        r_pot = []
        while True:

            h_loop = h / loop_nb
            r = self.__get_r_loop_h(h_loop)

            if r < self.C_R.r_min: break

            r_pot.append((loop_nb, r))
            loop_nb += 1

        self.__print_loop_no_found(r_pot)



        self.loops_nb, self.r = min(
            r_pot,
            key=lambda candidate: (abs(candidate[0] - self.opti_loops_nb), candidate[0]))

        self.h_loop = h / self.loops_nb

        print_message(self.VRB_ID,
                      f"Found {len(r_pot)} possible R. Best: R={self.r:.1f}",
                      self.time)

        self.center_pos[: XY] = (np.asarray(self.B.goal_pos[: XY], dtype=float) +
                                 self.center_dir * self.r)

    # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
    # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

    def __update_phase(self):

        # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
        # LAST PHASE: LANDING
        if self.B.is_landed():
            self.__set_phase(FP.LANDED)
            self.__print_landed()

        # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
        # PHASE STABILISATION: Wait for the payload to stabilise
        elif self.P == FP.STABILISATION and self.__is_stabilisation_done():
            self.__set_phase(FP.APPROACH)
            self.__init_circle()
            self.C.reset()

            self.L.update_centers(self.center_pos, self.r)

        # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
        # PHASE DEFAULT: Approach the final goal position
        elif self.P == FP.APPROACH and self.B.is_goal_passed(self.center_pos):
            self.__set_phase(FP.LOOP)
            self.__init_loops()

            self.C_R.init_looping(self.B, self.h_loop, self.center_pos)

            self.L.update_centers(self.center_pos, self.r)

    def update(self, state, time):

        # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
        if self.P == FP.LANDED: return
        # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

        self.time = float(time)
        self.B.update(state, time)
        self.__update_phase()

        # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
        if self.P == FP.STABILISATION: return
        # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
        if self.P == FP.LOOP:
            self.r, self.center_pos[: XY], error_r = self.C_R.update(self.B, self.r, self.center_pos, self.center_dir)
            self.L.update_r(self.r, self.center_pos, error_r, self.time)
        # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

        self.B.brakes, error, brake_command, integral, recovery = self.C.update(self.B, self.center_pos, self.r)

        # Update Logger ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

        self.L.update(self.B, brake_command, integral, error, self.P, recovery)

    # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––





# self.PID_H = PID_Header(config["pid_H"],
#                         config["dt"],
#                         config["max_brake"],
#                         goal_pos=self.B.goal_pos_final)
