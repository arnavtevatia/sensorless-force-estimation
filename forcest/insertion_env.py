"""A connector-style insertion cell: the Panda holds a square peg over a
chamfered socket with a spring-loaded snap latch.

Seating profile (pushing straight down):
  chamfer guides the tip in -> the peg reaches the latch and has to push it
  aside (force peak) -> the peg slides past it with friction -> the latch
  snaps into a groove on the peg (force drop: the "click") -> the tip hits
  the bottom of the socket (force rises steeply).
A peg that stops anywhere before the click is half-seated.
"""
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from robosuite.controllers import load_composite_controller_config
from robosuite.environments.manipulation.lift import Lift
from robosuite.models.arenas import TableArena
from robosuite.models.tasks import ManipulationTask

from . import robosuite_patch  # noqa: F401
import robosuite

import config

G = config.INSERTION["geometry"]
PEG_GEOMS = ["peg_tip", "peg_groove", "peg_shank"]
SOCKET_BODY, LATCH_JOINT, PEG_BODY = "socket", "latch_slide", "peg"
EEF_BODY = "gripper0_right_eef"


def _fmt(v):
    return " ".join(f"{x:.6g}" for x in np.atleast_1d(v))


def _geom(parent, name, size, pos, quat=(1, 0, 0, 0), kind="box", rgba="0.75 0.75 0.78 1", **extra):
    attrs = dict(name=name, type=kind, size=_fmt(size), pos=_fmt(pos), quat=_fmt(quat), rgba=rgba,
                 friction=f"{G['friction']} 0.005 0.0001", contype="3", conaffinity="3", condim="3",
                 solref="0.004 1", solimp="0.95 0.99 0.001")
    attrs.update(extra)
    return ET.SubElement(parent, "geom", attrs)


def _quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    return q


def _rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def socket_xml(pos):
    """Socket body in the socket's frame: z=0 is the table, the top face is
    at z = height, the hole runs from the top down to height - depth."""
    h, d, c, r_out = G["socket_height"], G["hole_depth"], G["chamfer"], G["socket_half"]
    a = G["peg_half"] + G["clearance"]  # hole half-width
    body = ET.Element("body", name=SOCKET_BODY, pos=_fmt(pos))
    floor = h - d
    _geom(body, "socket_floor", [r_out, r_out, floor / 2], [0, 0, floor / 2], rgba="0.25 0.27 0.32 1")
    # Four walls, each a box from the hole edge to the outer edge, below the chamfer.
    wall_h = (d - c) / 2
    for k in range(4):
        R = _rot_z(k * np.pi / 2)
        half_t = (r_out - a) / 2
        # walls on +-x span the full outer y; walls on +-y fit between them
        span = r_out if k % 2 == 0 else a
        _geom(body, f"socket_wall{k}", [half_t, span, wall_h], R @ [a + half_t, 0, floor + wall_h], _quat(R),
              rgba="0.25 0.27 0.32 1")
        # Rim above the chamfer zone, outside it.
        rim_t = (r_out - a - c) / 2
        span = r_out if k % 2 == 0 else a + c
        _geom(body, f"socket_rim{k}", [rim_t, span, c / 2], R @ [a + c + rim_t, 0, h - c / 2], _quat(R),
              rgba="0.25 0.27 0.32 1")
        # 45-degree chamfer plate: its inner face runs from (a, h - c) to (a + c, h).
        t = 0.002
        n_out = np.array([1, 0, -1]) / np.sqrt(2)
        mid = np.array([a + c / 2, 0, h - c / 2])
        Rk = R @ _rot_y(np.pi / 4)
        _geom(body, f"socket_chamfer{k}", [t, a + c, c / np.sqrt(2)], R @ (mid + t * n_out), _quat(Rk),
              rgba="0.55 0.58 0.65 1")
    # Latch: a spring-loaded rod across the -x wall, protruding into the hole.
    latch_z = h - G["latch_depth"]
    lr = G["latch_radius"]
    latch = ET.SubElement(body, "body", name="latch", pos=_fmt([-a + G["latch_protrusion"] - lr, 0, latch_z]))
    ET.SubElement(latch, "joint", name=LATCH_JOINT, type="slide", axis="-1 0 0", range=_fmt([0, 0.006]), limited="true",
                  stiffness="5000", damping="10", armature="0.02")
    ET.SubElement(latch, "inertial", pos="0 0 0", mass="0.05", diaginertia="1e-6 1e-6 1e-6")
    # Collision bits: the latch (4) touches only the peg, never its own socket (1|2).
    _geom(latch, "latch_rod", [lr, a * 0.9], [0, 0, 0], _quat([[1, 0, 0], [0, 0, -1], [0, 1, 0]]), kind="capsule",
          rgba="0.9 0.55 0.15 1", contype="4", conaffinity="4")
    return body


def peg_xml():
    """Round pin hanging below the gripper, with a rounded tip and a groove
    all round where the latch catches when the pin is fully seated. Built
    from capsules so every edge the socket or latch can catch on is
    rounded, as on a real connector pin. In the eef frame +z points down
    out of the gripper; s below is distance up from the tip."""
    R, L = G["peg_half"], G["peg_length"]
    s_latch = G["hole_depth"] - G["latch_depth"]  # where the latch sits on the pin when seated
    s1, s2 = s_latch - G["groove_half_len"], s_latch + G["groove_half_len"]
    body = ET.Element("body", name=PEG_BODY, pos="0 0 0")
    ET.SubElement(body, "inertial", pos=_fmt([0, 0, L / 2]), mass=str(G["peg_mass"]), diaginertia="2e-5 2e-5 1e-6")
    # Peg (2) touches the socket (1|2) and the latch (4) but not the gripper fingers (1).
    kw = dict(rgba="0.2 0.55 0.85 1", contype="2", conaffinity="6", mass="0", kind="capsule")

    def capsule(name, radius, s_lo, s_hi):  # cylinder part spans s_lo..s_hi
        _geom(body, name, [radius, (s_hi - s_lo) / 2], [0, 0, L - (s_lo + s_hi) / 2], **kw)

    capsule("peg_tip", R, R, s1)
    capsule("peg_groove", R - G["groove_depth"], s1, s2)
    capsule("peg_shank", R, s2, L)
    ET.SubElement(body, "site", name="peg_tip_site", pos=_fmt([0, 0, L]), size="0.002", rgba="1 0 0 0")
    return body


class PegInsertion(Lift):
    """Lift with the cube replaced by a socket, and a peg fixed in the hand."""

    def _load_model(self):
        super(Lift, self)._load_model()
        xpos = self.robots[0].robot_model.base_xpos_offset["table"](self.table_full_size[0])
        self.robots[0].robot_model.set_base_xpos(xpos)
        arena = TableArena(table_full_size=self.table_full_size, table_friction=self.table_friction,
                           table_offset=self.table_offset)
        arena.set_origin([0, 0, 0])
        self.model = ManipulationTask(mujoco_arena=arena, mujoco_robots=[r.robot_model for r in self.robots])
        top = self.table_offset[2]
        self.model.worldbody.append(socket_xml([*config.INSERTION["socket_xy"], top]))
        eef = self.model.worldbody.find(f".//body[@name='{EEF_BODY}']")
        eef.append(peg_xml())

    def _setup_references(self):
        super(Lift, self)._setup_references()

    def _setup_observables(self):
        return super(Lift, self)._setup_observables()

    def _reset_internal(self):
        super(Lift, self)._reset_internal()

    def reward(self, action=None):
        return 0.0

    def _check_success(self):
        return False


def controller_config():
    cfg = load_composite_controller_config(robot="Panda")
    arm = cfg["body_parts"]["right"]
    c = config.INSERTION["controller"]
    arm.update(input_type="absolute", input_ref_frame="world", kp=c["kp"], kp_limits=[0, 5000],
               input_max=10, input_min=-10, output_max=10, output_min=-10)
    return cfg


def make_insertion_env():
    return robosuite.make("PegInsertion", robots="Panda", control_freq=config.ENV["control_freq"],
                          controller_configs=controller_config(), horizon=100000, ignore_done=True, has_renderer=False,
                          has_offscreen_renderer=False, use_camera_obs=False)
