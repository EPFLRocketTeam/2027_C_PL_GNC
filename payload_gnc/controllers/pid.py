import numpy as np

from dataclasses import dataclass
from enum import Enum, auto
from abc import ABC, abstractmethod

from payload_gnc.gsim_helper import *

from payload_gnc.controllers.body import Body





R_MAX = 300





class Controller(ABC):

    def __init__(self, config, VRB_ID, dt, max_brake, goal_pos=None, unity="m"):

        self.VRB_ID = VRB_ID
        self.vrb_init = True
        self.vrb_err = False
        self.unity = unity

        self.dt = dt

        self.kp = config["kp"]
        self.ki = config["ki"]
        self.kd = config["kd"]

        self.ki_max = config["ki_max"]
        self.max_brake = max_brake

        # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

        self.error: float
        self.brake: list[float]
        self.command: float = 0.0
        self.integral: float
        self.prev_error: float
        self.goal_pos = None

        self.reset(goal_pos)

        self._print_init()

    # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

    @abstractmethod
    def _update_error(self, body):
        pass

    @abstractmethod
    def update(self):
        pass

    # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

    def reset(self, goal_pos=None):

        self.brake = [0, 0]
        self.integral = 0
        self.prev_error = 0
        self.error = 0

        if goal_pos is None: return

        self.goal_pos = np.array(goal_pos, dtype=float, copy=True)

    # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

    def _update_ki(self):
        self.integral = float(
                    np.clip(self.integral + self.error * self.dt, -self.ki_max, self.ki_max))

    def _update_basic(self):

        self._update_ki()

        derivative = (self.error - self.prev_error) / self.dt
        self.prev_error = self.error

        self.command = (self.kp * self.error + self.ki * self.integral + self.kd * derivative)

    def _print_init(self):
        if self.vrb_init:
            text = f"kp={self.kp}, ki={self.ki}, kd={self.kd}, max_brake={self.max_brake}."
            print_message(self.VRB_ID, text)

    def _print_error(self):
        if self.vrb_err:
            print(f"Error = {self.error} [{self.unity}]")





# ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
# ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
# ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––





class PID_Radial(Controller):

    def __init__(self, config, dt):
        super().__init__(config=config, VRB_ID="P_R", dt=dt, max_brake=0.0)

        self.enable = True

        self.r_min = config["r_min"]
        self.r_max = config["r_max"]

        self.h_goal = None
        self.h_loop = None

        self.loop_direction = None
        self.new_loop = None

        self.prev_remaining_angle = None

    # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
    # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
    def init_looping(self, B: Body, h_loop, center_pos):
        self.h_loop = h_loop

        to_position = B.pos[: XY] - center_pos[: XY]
        vel = np.asarray(B.vel[: XY], dtype=float)

        # 1. Determine the orbit direction once per loop phase.
        if self.loop_direction is None:
            cross = (to_position[X] * vel[Y] - to_position[Y] * vel[X])

            if abs(cross) <= 1e-12: return

            self.loop_direction = 1 if cross > 0 else -1

        h = max(float(B.goal_pos[Z] - B.pos[Z]), 0.0)
        self.h_goal = max(h - self.h_loop, 0.0)

    # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

    def __update__new_loop(self, remaining_angle):
        self.new_loop = (self.prev_remaining_angle is not None and
                         remaining_angle - self.prev_remaining_angle > np.pi)

    def __update_prev(self, remaining_angle):

        # Avoid a derivative kick at initialization or target changes.
        if self.prev_remaining_angle is None or self.new_loop:
            self.prev_error = self.error

        self.prev_remaining_angle = remaining_angle

    # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

    def __get_h_loop_r(self, B: Body, R, angle=(2 * np.pi)):

        speed_xy = B.get_speed(Body.ST.XY)
        duration = R * abs(angle) / speed_xy

        return B.vel[Z] * duration

    def __get_remaining_height(self, height):

        if self.new_loop: self.h_goal = max(self.h_goal - self.h_loop, 0.0)

        remaining_height = height - self.h_goal

        return remaining_height

    def __get_remaining_angle(self, to_goal, to_position):

        # Directed angle from the goal radius to the current radius.
        cross = (to_goal[X] * to_position[Y] - to_goal[Y] * to_position[X])
        dot = np.dot(to_goal, to_position)

        progress_angle = (self.loop_direction * np.arctan2(cross, dot)) % (2 * np.pi)

        return (2 * np.pi) - progress_angle

    # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

    def _update_error(self, B: Body, r, center_pos):
        to_position = B.pos[: XY] - center_pos[: XY]
        to_goal = B.goal_pos[: XY] - center_pos[: XY]
        height = max(float(B.goal_pos[Z] - B.pos[Z]), 0.0)

        remaining_angle = self.__get_remaining_angle(to_goal, to_position)

        self.__update__new_loop(remaining_angle)

        remaining_height = self.__get_remaining_height(height)

        estimated_loss = self.__get_h_loop_r(B, r, remaining_angle)

        self.error = remaining_height - estimated_loss

        self.__update_prev(remaining_angle)

        print_message(
                    self.VRB_ID,
                    f"h_remaining={remaining_height:.1f}, "
                    f"angle={remaining_angle:.2f}, "
                    f"r={r:.1f}, required_r={self.command:.1f}",
                    B.time,
        )

    def update(self, B: Body, r, center_pos, center_dir):

        if not self.enable or self.h_loop == None or self.loop_direction == None:
            return r, center_pos[: XY], self.error

        self._update_error(B, r, center_pos)

        self._update_basic()

        r_new = float(np.clip(r + self.command, self.r_min, self.r_max))

        center_pos = B.goal_pos[: XY] + center_dir * r_new

        return r_new, center_pos, self.error





# ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
# ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
# ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––





class PID_Orbital(Controller):

    def __init__(self, config, dt, max_brake, goal_pos=None):
        super().__init__(config, "P_O", dt, max_brake, goal_pos)
        self.vrb_rec = True

        self.max_ang_tan = config["max_ang_tan"]
        self.min_ang_tan = config["min_ang_tan"]

        self.to_center = None
        self.r = None

        self.recovery = False

    # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

    def _set_brake(self, command=None):
        if command is None: command = self.command
        brake_command = float(np.clip(command, -self.max_brake, self.max_brake))
        self.brake = [max(-brake_command, 0.0), max(brake_command, 0.0)]

    # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

    def _update_error(self, B: Body, center_pos, r):

        self.to_center = np.asarray(center_pos, dtype=float)[: XY] - B.pos[: XY]
        distance = np.linalg.norm(self.to_center)

        self.error = float(distance - r)

    def __update_brake_side(self, B: Body):

        brake = self.brake.copy()

        # Signed 2D cross product, using North–East coordinates.
        side = (B.vel[X] * self.to_center[Y] - B.vel[Y] * self.to_center[X])

        # Centre on the left: reverse steering.
        if side <= 0:
            self.brake = [brake[Y], brake[X]]
            self.command = -self.command

    def __update_recovery(self, B: Body, center_pos):
        ang = B.get_ang_tan(center_pos)
        # print_message(self.VRB_ID, f"ang_tan: {ang_tan}", time=B.time)

        if abs(ang) > self.max_ang_tan and self.recovery == False:
            self.recovery = True

            if self.vrb_rec:
                print_message(self.VRB_ID, f"Recovery mode: {self.recovery}", time=B.time)

        elif abs(ang) < self.min_ang_tan and self.recovery ==True:
            self.recovery = False

            if self.vrb_rec:
                print_message(self.VRB_ID, f"Recovery mode: {self.recovery}", time=B.time)

        if self.recovery:
            self.command = self.max_brake * np.sign(ang)

            self._set_brake()

        self.ang_tan = ang

    def update(self, B, center_pos, r):

        self._update_error(B, center_pos, r)
        self._print_error()

        self._update_basic()

        self._set_brake()

        self.__update_brake_side(B)

        self.__update_recovery(B, center_pos)

        return self.brake, self.error, self.command, self.integral, self.ang_tan
