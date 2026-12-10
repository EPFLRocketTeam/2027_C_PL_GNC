import numpy as np
from dataclasses import dataclass
from payload_gnc.gsim_helper import *
from payload_gnc.logger import *





class Body:

    class ST(Enum):
        Z = auto()
        XY = auto()
        XYZ = auto()

    def __init__(self, goal_position, initial_position, brakes=[0, 0], n=5, time=0):

        # Verboooooooose ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

        self.VRB_ID = "BOD"
        self.vrb_goal = True
        self.vrb_arr = False
        self.vrb_rad = True

        # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
        self.time = time    # s
        self.brakes = brakes

        self.pos: np.ndarray    # m
        self.vel: np.ndarray    # m/s
        self.ori: np.ndarray    # rad
        self.rot: np.ndarray    # rad/s

        # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
        # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

        self.init_pos = initial_position
        self.goal_pos = goal_position

        self.set_goal()

        self.prev_pos_goal_sign: bool | None = None
        self.pos_goal_sign: bool | None = None

    # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
    # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

    def set_state(self, state):
        state_new = state.copy()

        self.pos = state_new[POS]
        self.vel = state_new[VEL]
        self.ori = q2euler(state_new[ORI])
        # self.rot = None    # rad/s

    # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

    def get_dist(self, goal, pos=None, XY=True):
        if pos is None: pos = self.pos

        dist = np.asarray(goal, dtype=float) - np.asarray(pos, dtype=float)

        if XY: dist = dist[: XY]

        return float(np.linalg.norm(dist))

    def get_speed(self, st):

        if st == self.ST.Z: return float(self.vel[Z])    # Signed: positive down in NED.
        if st == self.ST.XY: return float(np.linalg.norm(self.vel[: XY]))
        if st == self.ST.XYZ: return float(np.linalg.norm(self.vel))
        else: return self.vel.copy()

    def get_ang_tan(self, center_pos):

        velocity = np.asarray(self.vel[: XY], dtype=float)
        radial = (np.asarray(self.pos[: XY], dtype=float) -
                  np.asarray(center_pos[: XY], dtype=float))

        speed = np.linalg.norm(velocity)
        distance = np.linalg.norm(radial)

        if speed <= 1e-6 or distance <= 1e-6:
            return np.nan

        velocity_unit = velocity / speed
        tangent = np.array([-radial[Y], radial[X]]) / distance

        # Choose the tangent direction closest to the velocity.
        if np.dot(velocity_unit, tangent) < 0:
            tangent = -tangent

        cross = (velocity_unit[X] * tangent[Y] - velocity_unit[Y] * tangent[X])
        dot = np.dot(velocity_unit, tangent)

        return float(np.arctan2(cross, dot))

    # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

    def set_goal(self, goal_pos=None, grounded=False):

        if goal_pos is None: goal_pos = self.goal_pos

        self.goal_pos = goal_pos.copy()

        if grounded: self.goal_pos[Z] = 0

        if self.vrb_goal: print_change(self.VRB_ID, f"New Goal is: {self.goal_pos}", self.time)

    # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
    # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

    def is_landed(self):
        return self.pos[Z] >= 0

    def is_goal_passed(self, center_pos):
        center = np.asarray(center_pos, dtype=float)[: 2]
        to_goal = self.goal_pos[: XY] - center
        to_pos = self.pos[: XY] - center

        # Signed perpendicular distance from the centre–goal line [m].
        goal_distance = np.linalg.norm(to_goal)
        if goal_distance <= 1e-12:
            return False

        side = (to_goal[X] * to_pos[Y] - to_goal[Y] * to_pos[X]) / goal_distance

        # On the line: keep the last known side until we clearly cross.
        if abs(side) <= 1e-6:
            return False

        self.prev_pos_goal_sign = self.pos_goal_sign
        self.pos_goal_sign = bool(side > 0)

        crossed = (self.prev_pos_goal_sign is not None and
                   self.pos_goal_sign != self.prev_pos_goal_sign)

        # A circle crosses the line twice. Count only the goal side.
        return crossed and bool(np.dot(to_goal, to_pos) > 0)

    # ––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––

    def update(self, state, time):

        self.time = float(time)
        self.set_state(state)
