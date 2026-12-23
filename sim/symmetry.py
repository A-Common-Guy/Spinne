"""Mirror symmetries of the robot, as index permutations and sign flips of observation, action and
critic vectors. The model is symmetric under y -> -y (left/right) and x -> -x (front/back): legs are
built from the same parts, each leg is symmetric about its own vertical plane, the joint limits and the
nominal pose are symmetric (hip yaw range +-45 deg, nominal yaw 0). Verified in simulation by
check_symmetry.py.

Leg order FL, FR, RL, RR; joints per leg hip yaw, hip pitch, knee. A reflection swaps legs, flips the
sign of hip yaw (a rotation about z changes handedness) and keeps pitch and knee (positive = link
down on every leg).
Observation: gravity(3) gyro(3) joint pos(12) joint vel(12) last action(12) command vx vy wz (3) [+ sight]
Critic extra: body velocity (3), height (1).
"""
import numpy as np

LEG_PERM = {"lr": [1, 0, 3, 2], "fb": [2, 3, 0, 1], "rot": [3, 2, 1, 0]}
YAW_SIGN = {"lr": -1.0, "fb": -1.0, "rot": 1.0}
GRAV = {"lr": (1, -1, 1), "fb": (-1, 1, 1), "rot": (-1, -1, 1)}      # polar vector
GYRO = {"lr": (-1, 1, -1), "fb": (1, -1, -1), "rot": (-1, -1, 1)}    # axial vector
CMD = {"lr": (1, -1, -1), "fb": (-1, 1, -1), "rot": (-1, -1, 1)}     # vx, vy, wz
VEL = GRAV                                                            # body velocity: polar


def joint_map(g):
    perm = np.array([3 * l + j for l in LEG_PERM[g] for j in range(3)])
    sign = np.tile([YAW_SIGN[g], 1.0, 1.0], 4)
    return perm, sign


def obs_map(g, obs_dim=45, critic=False):
    """(perm, sign) such that mirrored = x[..., perm] * sign. Blind observations only (plus critic extras)."""
    assert obs_dim == 45, "sight inputs are not mirror-symmetric"
    jp, js = joint_map(g)
    perm = np.concatenate([[0, 1, 2], [3, 4, 5], 6 + jp, 18 + jp, 30 + jp, [42, 43, 44]])
    sign = np.concatenate([GRAV[g], GYRO[g], js, js, js, CMD[g]])
    if critic:
        perm = np.concatenate([perm, [45, 46, 47, 48]])
        sign = np.concatenate([sign, VEL[g], [1.0]])
    return perm.astype(int), sign.astype(np.float32)


def act_map(g):
    p, s = joint_map(g)
    return p.astype(int), s.astype(np.float32)


def check_involution():
    for g in LEG_PERM:
        for p, s in (obs_map(g, critic=True), act_map(g)):
            x = np.random.randn(len(p))
            y = (x[p] * s)[p] * s
            assert np.allclose(x, y), g
    return True


if __name__ == "__main__":
    print("involutions ok:", check_involution())
