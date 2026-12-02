"""
Compatibility patch: robosuite 1.5.2's binding_utils.get_joint_qpos_addr /
get_joint_qvel_addr compare a numpy.int32 joint type against a tuple of
mujoco.mjtJoint enum members using `in`. That membership check evaluates to
False even when a direct `==` comparison between the same two values is True
(observed with mujoco 3.15.0's pybind11-based enum). Casting to plain int
before the comparison fixes it without needing an older, source-built mujoco.

Import this before creating any robosuite environment.
"""
import mujoco
from robosuite.utils import binding_utils

_HINGE = int(mujoco.mjtJoint.mjJNT_HINGE)
_SLIDE = int(mujoco.mjtJoint.mjJNT_SLIDE)
_FREE = int(mujoco.mjtJoint.mjJNT_FREE)
_BALL = int(mujoco.mjtJoint.mjJNT_BALL)


def get_joint_qpos_addr(self, name):
    joint_id = self.joint_name2id(name)
    joint_type = int(self.jnt_type[joint_id])
    joint_addr = self.jnt_qposadr[joint_id]
    if joint_type == _FREE:
        ndim = 7
    elif joint_type == _BALL:
        ndim = 4
    else:
        assert joint_type in (_HINGE, _SLIDE)
        ndim = 1
    if ndim == 1:
        return joint_addr
    return (joint_addr, joint_addr + ndim)


def get_joint_qvel_addr(self, name):
    joint_id = self.joint_name2id(name)
    joint_type = int(self.jnt_type[joint_id])
    joint_addr = self.jnt_dofadr[joint_id]
    if joint_type == _FREE:
        ndim = 6
    elif joint_type == _BALL:
        ndim = 3
    else:
        assert joint_type in (_HINGE, _SLIDE)
        ndim = 1
    if ndim == 1:
        return joint_addr
    return (joint_addr, joint_addr + ndim)


binding_utils.MjModel.get_joint_qpos_addr = get_joint_qpos_addr
binding_utils.MjModel.get_joint_qvel_addr = get_joint_qvel_addr

# --- second compatibility fix -------------------------------------------
# robosuite 1.5.2's Controller.update() calls the OLD mj_fullM signature
# mj_fullM(model, dst, qM), reading the sparse mass matrix off
# `self.sim.data.qM`. mujoco 3.15 removed that attribute (it's internal to
# the C struct now) and changed mj_fullM's signature to
# mj_fullM(model, data, dst). Patch update() to use the new call.
import numpy as np
from robosuite.controllers.parts.controller import Controller as _Controller

_orig_update = _Controller.update


def _patched_update(self, force=False):
    if self.new_update or force:
        if self.lite_physics and not force:
            pass
        else:
            self.sim.forward()

        if self.ref_name is not None:
            self.update_reference_data()

        self.joint_pos = np.array(self.sim.data.qpos[self.qpos_index])
        self.joint_vel = np.array(self.sim.data.qvel[self.qvel_index])

        mass_matrix = np.ndarray(shape=(self.sim.model.nv, self.sim.model.nv), dtype=np.float64, order="C")
        mujoco.mj_fullM(self.sim.model._model, self.sim.data._data, mass_matrix)
        mass_matrix = np.reshape(mass_matrix, (len(self.sim.data.qvel), len(self.sim.data.qvel)))
        self.mass_matrix = mass_matrix[self.qvel_index, :][:, self.qvel_index]

        self.new_update = False


_Controller.update = _patched_update
