#!/usr/bin/env python3
"""Spiderbot v0 CAD (CadQuery). Link lengths come from ../spiderbot_design.py.

    uv run --python 3.12 --with cadquery spiderbot_cad.py            # parts + assembly + renders
    uv run --python 3.12 --with cadquery spiderbot_cad.py --check    # also run interference checks
    uv run --python 3.12 --with cadquery spiderbot_cad.py --view     # interactive 3D window

Writes to cad/out/: one STEP + STL per printed part, spiderbot_assembly.step, PNG renders.
Units: mm. Body frame: x forward, y left, z up, origin at hip height in the body centre.
"""
import os
import math
import sys
from pathlib import Path

import cadquery as cq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from spiderbot_design import IMUS, LEGS, Design, Servo  # noqa: E402

D = Design(servo=Servo(), imu=IMUS["mpu9250"])
# try another geometry without editing the defaults: SPIDERBOT_SET="femur=0.105,hip_x=0.065"
if os.environ.get("SPIDERBOT_SET"):
    D = D.replace(**{k: float(v) for k, v in (kv.split("=") for kv in os.environ["SPIDERBOT_SET"].split(","))})
COXA, FEMUR, TIBIA = D.coxa * 1000, D.femur * 1000, D.tibia * 1000
HX, HY, FOOT_R = D.hip_x * 1000, D.hip_y * 1000, D.foot_r * 1000

# --- STS3215, measured from vendor/sts3215/STS3215_03a.step -------------------------
# servo frame: x along the case, y across, z along the shaft, origin at the case centre
SERVO_STEP = HERE / "vendor/sts3215/STS3215_03a.step"
S_XMIN, S_XMAX, S_HALF_W = -22.7, 22.7, 12.4
S_AXIS = 12.5                        # shaft position along x
S_FACE = 15.9                        # case faces at z = +-15.9
S_HORN_TOP, S_HORN_BOT = 18.7, -17.7  # outer faces of the driven / idler horn
HORN_R, HORN_BOLT = 10.0, 4.95       # horn radius, 4 x M3 on a 9.9 mm square
HOLES_TOP_X, HOLES_BOT_X, HOLE_Y = (-16.5, 4.2), (-20.3, 4.2), 10.25  # M2 case holes
CONN_X = -1.55                       # connectors, on the idler (bottom) face
# raised blocks standing proud of the case faces (x range, half width), with clearance
BLOCK_TOP = (-22.7, 4.4, 7.3)        # gearbox cover, up to the horn face height
BLOCK_BOT = (-17.7, 2.0, 9.5)        # back cover + connector pins
END_R = math.hypot(S_XMAX - S_AXIS, S_HALF_W)  # swing radius of the case end, 16.1

# --- printed part parameters --------------------------------------------------------
T = 4.0                  # bracket arm / cheek thickness
W = 10.0                 # bracket half width
R_WEB = 17.0             # inner radius of a bracket web (> END_R)
WEB = 4.0
YC = (S_HORN_TOP - S_HORN_BOT) / 2   # horn faces sit at +-YC once the servo is centred
Y_SHIFT = -(S_HORN_TOP + S_HORN_BOT) / 2
PLATE_TOP, PLATE_BOT = 5.0, 4.0
PLATE_THIN = 2.5         # top plate where the yaw bracket arm sweeps over it (horn stand-off is 2.8)
PLATE_EDGE = 3.0         # top plate overhang beyond the servo cases, so the M2 holes have a wall
GRID, GRID_R = 10.0, 2.0  # electronics mounting grid: holes for M3 heat-set inserts
SIDE_DRV, SIDE_IDL = 2.0, 1.5        # femur side plates where a cheek sweeps over them (horn stand-off 2.8 / 1.8)
SIDE_PAD = 4.0                       # ... and in the middle, outside the sweep
PAD_X = 25.0                         # pad starts this far from each axis (cheek sweep radius 23.3)
SPINE = 4.0
KNEE_MAX = 150.0
COXA_BOLTS = [(y, z) for y in (-5.5, 5.5) for z in (-6.0, 6.0)]   # M3 joining the two coxa halves
TUBE_OD, TUBE_ID = 10.0, 8.0     # carbon tibia tube
TUBE_U = D.tube_u * 1000         # tube axis offset from the knee axis
TUBE_DROP = math.sqrt(TIBIA ** 2 - TUBE_U ** 2)   # knee axis -> foot centre, along the tube
KNEE_BEND = math.degrees(math.atan2(TUBE_DROP, TUBE_U))  # fork direction vs. the knee->foot line
TUBE_TOP, TUBE_END = 7.0, -TUBE_DROP + 3.0        # tube span along its axis (fork frame z)

# --- aluminium brackets (bought), measured from vendor/brackets/*.step ---------------------
# All three: 2 mm sheet, base in the bracket's XY plane at z = 0..2, same base hole pattern
# (4 x M3 on a 7 mm radius cross + centre hole), so any two bolt base to base in 90 deg steps.
BRACKETS = HERE / "vendor/brackets"
MAIN_AXIS = 26.0          # main (U) bracket: base outer face -> horn axis
SIDE_AXIS = 19.75         # side bracket: base outer face -> servo centre line (shaft plane)
SIDE_SERVO = 8.0          # ... servo case centre sits this far from the bracket centre, along the servo
END_SEAT = 7.0            # end bracket: base outer face -> end of the servo case
BASE_BOLT = 7.0           # radius of the 4 x M3 cross on every base
# coxa = main bracket on the yaw horns + side bracket carrying the hip pitch servo, base to base
COXA_BRACKETS = MAIN_AXIS + SIDE_AXIS
HIP_DZ = (S_HORN_TOP + S_HORN_BOT) / 2 - SIDE_SERVO - S_AXIS   # pitch axis height relative to the yaw servo centre
assert abs(COXA - COXA_BRACKETS) < 0.05, f"Design.coxa must be {COXA_BRACKETS / 1000} (set by the brackets)"
assert abs(D.hip_dz * 1000 - HIP_DZ) < 0.05, f"Design.hip_dz must be {HIP_DZ / 1000}"
# femur: printed link from the pitch horns to a flange; the end bracket bolts on and holds the knee servo
TF = 5.0                  # femur cheek thickness
RELIEF = 2.0              # gap between a cheek and the servo face, beyond the horn boss
BOSS_R = 9.0              # horn boss radius (horn bolts sit on a 7 mm radius)
WF = 12.6                 # femur half height at the flange (= end bracket base)
X_FLANGE = FEMUR - (S_AXIS - S_XMIN) - END_SEAT      # flange face = end bracket base outer face
X_BLOCK = 39.5            # the cross block starts beyond the swing radius of the pitch servo case (37.3)
FLANGE = 8.0              # flange wall, takes M3 heat-set inserts
assert X_FLANGE - X_BLOCK >= FLANGE + 4, "femur too short for the bracket layout"


def box(x0, x1, y0, y1, z0, z1):
    return cq.Solid.makeBox(x1 - x0, y1 - y0, z1 - z0, cq.Vector(x0, y0, z0))


def cyl(r, p, d, h):
    return cq.Solid.makeCylinder(r, h, cq.Vector(*p), cq.Vector(*d))


def fuse(first, *rest):
    for s in rest:
        first = first.fuse(s)
    return first.clean()


def cut(body, *tools):
    for s in tools:
        body = body.cut(s)
    return body.clean()


def horn_holes(axis, c, lo, hi):
    """4 x M3 clearance + centre hole for a horn; axis 'z' at (x, y)=c or 'y' at (x, z)=c."""
    out = []
    pts = [(c[0] + sx * HORN_BOLT, c[1] + sy * HORN_BOLT, 1.6) for sx in (1, -1) for sy in (1, -1)]
    for a, b, r in pts + [(c[0], c[1], 3.5)]:
        out.append(cyl(r, (a, b, lo), (0, 0, 1), hi - lo) if axis == "z"
                   else cyl(r, (a, lo, b), (0, 1, 0), hi - lo))
    return out


def prism_xy(pts, z0, z1):
    return cq.Workplane("XY").workplane(offset=z0).polyline(pts).close().extrude(z1 - z0).val()


def prism_xz(pts, y0, y1):
    """Extrude an (x, z) outline along y."""
    return prism_xy(pts, 0, y1 - y0).rotate((0, 0, 0), (1, 0, 0), 90).moved(cq.Location((0, y1, 0)))


def tongue(x_end, c=6.0):
    """Outline of an arm/cheek: from x_end to 10 mm past the axis, free end chamfered at 45 deg
    (chamfers, not a round end, so the part stays printable standing on its profile)."""
    s = 1 if x_end > 0 else -1
    return [(x_end, -W), (x_end, W), (-s * (HORN_R - c), W), (-s * HORN_R, W - c),
            (-s * HORN_R, c - W), (-s * (HORN_R - c), -W)]


def fork(x_end):
    """Two cheeks gripping both horns of a servo whose shaft is along y at x=0."""
    return [prism_xz(tongue(x_end), *sorted((s * YC, s * (YC + T)))) for s in (1, -1)]


def frame(origin, x_dir, z_dir):
    """Location of a part whose own x and z axes point along x_dir and z_dir."""
    return cq.Plane(origin=origin, xDir=x_dir, normal=z_dir).location


def femur_link():
    """Printed femur. Origin on the hip pitch axis, x towards the knee, shafts along y.
    Two cheeks grip both horns of the hip pitch servo and run into a box whose end face is a
    flange for the end bracket. The outline is the same at every height: print it lying on
    its side (z up), no supports."""
    r, w0, c = HORN_R, 9.5, 5.5
    x1 = 16 + (WF - w0)
    outline = [(X_FLANGE, -WF), (X_FLANGE, WF), (x1, WF), (16, w0), (-(r - c), w0), (-r, w0 - c),
               (-r, c - w0), (-(r - c), -w0), (16, -w0), (x1, -WF)]
    yo = YC + TF + RELIEF
    parts = [prism_xz(outline, YC, yo), prism_xz(outline, -yo, -YC),
             box(X_BLOCK, X_FLANGE, -yo, yo, -WF, WF)]
    tools = horn_holes("y", (0, 0), -(yo + 1), yo + 1)
    tools.append(box(X_BLOCK + 4, X_FLANGE - FLANGE, -YC, YC, -WF + 2.5, WF + 1))   # pocket, floor kept
    # Away from the horn the cheeks stand off the servo (raised covers, connector block, bracket
    # tabs, screw heads). What is left on the horn is a boss: round, with a 45 deg point towards
    # the print bed so it needs no support.
    k = BOSS_R * math.sqrt(0.5)
    boss = [(BOSS_R * math.cos(math.radians(a)), BOSS_R * math.sin(math.radians(a))) for a in range(-45, 226, 15)]
    boss.append((0, -2 * k))
    for sgn in (1, -1):
        y0, y1 = sorted((sgn * (YC - 1), sgn * (YC + RELIEF)))
        tools.append(box(-HORN_R - 1, X_BLOCK, y0, y1, -WF - 1, WF + 1).cut(prism_xz(boss, y0 - 1, y1 + 1)))
    for dy, dz in ((0, BASE_BOLT), (0, -BASE_BOLT), (BASE_BOLT, 0), (-BASE_BOLT, 0)):  # M3 heat-set inserts
        tools.append(cyl(2.0, (X_FLANGE - 7, Y_SHIFT + dy, dz), (1, 0, 0), 8))
    return cut(fuse(*parts), *tools)


# bracket and servo placements -------------------------------------------------------------
# in the coxa frame (origin on the yaw axis at the yaw servo centre height, x radially out)
Z_MID = (S_HORN_TOP + S_HORN_BOT) / 2
MAIN_IN_COXA = frame((MAIN_AXIS, 0, Z_MID), (0, -1, 0), (-1, 0, 0))
SIDE_IN_COXA = frame((MAIN_AXIS, 0, Z_MID), (0, 0, 1), (1, 0, 0))
PITCH_SERVO_IN_COXA = frame((COXA, 0, HIP_DZ + S_AXIS), (0, 0, -1), (0, 1, 0))   # shaft down, driven horn on +y
FEMUR_IN_COXA = cq.Location((COXA, -Y_SHIFT, HIP_DZ))
# in the femur frame
END_IN_FEMUR = frame((X_FLANGE, Y_SHIFT, 0), (0, 0, -1), (1, 0, 0))


BEND = cq.Location((0, 0, 0), (0, 1, 0), -KNEE_BEND)
# The three tibia parts are modelled in the "fork frame" (x from the knee axis through the
# web, z along the tube, pointing away from the foot) and then rotated by BEND into the
# tibia frame, whose x axis runs from the knee axis to the foot centre.


def knee_bracket():
    """Grips both horns of the knee servo and clamps the carbon tube, which runs beside
    the knee, not through it, so the knee can fold. A constant profile along the tube
    axis: print it with the closed (+z) face on the bed."""
    x_web = R_WEB + WEB
    zb = -W - 10                                           # the tube socket is 10 mm longer than the fork
    parts = fork(R_WEB) + [
        box(R_WEB, x_web, -(YC + T), YC + T, -W, W),
        cyl(TUBE_OD / 2 + 3.5, (TUBE_U, 0, zb), (0, 0, 1), W - zb),
        box(TUBE_U + 6, TUBE_U + 15, -4.5, 4.5, zb, W),    # pinch-bolt ears
    ]
    tools = horn_holes("y", (0, 0), -(YC + T + 1), YC + T + 1) + [
        cyl(TUBE_OD / 2 + 0.1, (TUBE_U, 0, zb - 1), (0, 0, 1), TUBE_TOP - zb + 1),
        box(TUBE_U, TUBE_U + 16, -0.75, 0.75, zb - 1, zb + 16),   # clamp slit
        cyl(1.6, (TUBE_U + 11, -6, zb + 6), (0, 1, 0), 12),       # M3 pinch bolt
    ]
    return cut(fuse(*parts), *tools).moved(BEND)


def tibia_tube():
    outer = cyl(TUBE_OD / 2, (TUBE_U, 0, TUBE_END), (0, 0, 1), TUBE_TOP - TUBE_END)
    return outer.cut(cyl(TUBE_ID / 2, (TUBE_U, 0, TUBE_END - 1), (0, 0, 1), TUBE_TOP - TUBE_END + 2)).moved(BEND)


def foot():
    """Push-on tip (TPU) for the tube end."""
    ball = cq.Workplane("XY").sphere(FOOT_R).val().moved(cq.Location((TUBE_U, 0, -TUBE_DROP)))
    sleeve = cyl(TUBE_OD / 2 + 2.5, (TUBE_U, 0, -TUBE_DROP), (0, 0, 1), 16)
    bore = cyl(TUBE_OD / 2 + 0.1, (TUBE_U, 0, TUBE_END), (0, 0, 1), 30)
    return cut(fuse(ball, sleeve), bore).moved(BEND)


def yaw_servo_x(sx):
    """World x of the yaw servo origin: shaft at the hip, case pointing inwards."""
    return sx * (HX - S_AXIS)


def chassis_top():
    """Top plate, printed top face down. 5 mm thick with pockets for the servos' raised covers;
    only the corner under each yaw bracket arm is thinned to 2.5 mm. A 10 mm grid of holes for
    M3 heat-set inserts takes whatever electronics get mounted, without reprinting the plate."""
    xh, yh = HX - 4, HY + S_HALF_W + PLATE_EDGE
    z0, zt, z1 = S_FACE, S_FACE + PLATE_THIN, S_FACE + PLATE_TOP
    plate = box(-xh, xh, -yh, yh, z0, z1)
    cable = (12, 8)
    tools = [box(-cable[0], cable[0], -cable[1], cable[1], 0, 30)]       # cable pass-through
    keep_out = []                                                        # (x0, x1, y0, y1) the grid must avoid
    m2 = []
    for sx, sy in LEGS.values():
        hx, hy = sx * HX, sy * HY

        def span(a, b, c, d):   # box corners given relative to the hip, mirrored for this leg
            (x0, x1), (y0, y1) = sorted((hx + sx * a, hx + sx * b)), sorted((hy + sy * c, hy + sy * d))
            return x0, x1, y0, y1
        # thin zone: the bracket arm (21 mm wide, from 4 mm behind the yaw axis) swings over this corner
        tools.append(cyl(12.0, (hx, hy, zt), (0, 0, 1), 30))
        corner = span(-11.2, 30, 0, 30)
        tools.append(box(*corner, zt, 30))
        tools.append(cyl(HORN_R + 0.6, (hx, hy, 0), (0, 0, 1), 30))      # horn
        keep_out += [corner, span(-14, 30, -14, 30)]
        for xs in HOLES_TOP_X:                                           # M2 screws into the servo case
            for dy in (HOLE_Y, -HOLE_Y):
                x, y = yaw_servo_x(sx) + sx * xs, hy + dy
                m2.append((x, y))
                tools.append(cyl(1.1, (x, y, 0), (0, 0, 1), 30))
                thin = xs > 0 and sy * dy > 0                            # the one hole under the arm sweep
                if thin:
                    tools.append(cq.Solid.makeCone(1.1, 2.1, 1.0, cq.Vector(x, y, zt - 1.0), cq.Vector(0, 0, 1)))
                else:    # counterbore: the screw still clamps 2.5 mm, so the servo's own screws fit
                    tools.append(cyl(2.3, (x, y, zt), (0, 0, 1), 30))
        # raised gearbox cover: a pocket under the thick plate, open where the plate is thin
        b0, b1 = S_AXIS - BLOCK_TOP[1], S_AXIS - BLOCK_TOP[0]            # distance inboard of the yaw axis
        tools.append(box(*span(-b1, -b0, -BLOCK_TOP[2], BLOCK_TOP[2]), 0, z0 + 3.2))
        tools.append(box(*span(-11.2, -b0, -BLOCK_TOP[2], BLOCK_TOP[2]), 0, 30))
        keep_out.append(span(-b1 - 2.5, -b0, -BLOCK_TOP[2] - 2.5, BLOCK_TOP[2] + 2.5))
    keep_out.append((-cable[0] - 2.5, cable[0] + 2.5, -cable[1] - 2.5, cable[1] + 2.5))
    n = 0
    for i in range(-int(xh // GRID), int(xh // GRID) + 1):
        for j in range(-int(yh // GRID), int(yh // GRID) + 1):
            x, y = i * GRID, j * GRID
            if (abs(x) > xh - 4 or abs(y) > yh - 4 or any(a <= x <= b and c <= y <= d for a, b, c, d in keep_out)
                    or any(math.hypot(x - u, y - v) < 5.0 for u, v in m2)):
                continue
            tools.append(cyl(GRID_R, (x, y, 0), (0, 0, 1), 30))
            n += 1
    chassis_top.grid_holes = n
    return cut(plate, *tools)


def chassis_bottom():
    xh = HX - 12   # stops short of the hips: the coxa lower arm sweeps there
    plate = box(-xh, xh, -(HY + S_HALF_W), HY + S_HALF_W, -S_FACE - PLATE_BOT, -S_FACE)
    tools = []
    for sx, sy in LEGS.values():
        for dy in (HOLE_Y, -HOLE_Y):
            tools.append(cyl(1.1, (yaw_servo_x(sx) + sx * HOLES_BOT_X[0], sy * HY + dy, -30), (0, 0, 1), 30))
        x0, x1 = sorted((yaw_servo_x(sx) + sx * BLOCK_BOT[0], sx * (xh + 1)))
        y0, y1 = sorted((sy * (HY - BLOCK_BOT[2]), sy * (HY + S_HALF_W + 1)))
        tools.append(box(x0, x1, y0, y1, -30, 0))   # back cover + connectors: corner left open
    for x in (-20, 20):                                       # battery strap slots
        tools.append(box(x - 6, x + 6, -21.5, -19, -30, 0))
        tools.append(box(x - 6, x + 6, 19, 21.5, -30, 0))
    return cut(plate, *tools)


def cover():
    """Electronics cover on the top plate (ESP32/Teensy, servo bus board, IMU)."""
    c = (cq.Workplane("XY").box(64, 54, 22, centered=(True, True, False))
         .edges("|Z").fillet(10).faces(">Z").edges().fillet(5).faces("<Z").shell(-1.6))
    return c.val().moved(cq.Location((0, 0, S_FACE + PLATE_TOP)))


# --- sight sensor (VL53L7CX breakout) mount, bolts to two grid holes at the front ----------
BOARD = (18.0, 13.0, 1.6)          # breakout width, height, PCB thickness: SET THIS to the board you buy
SENSOR_PITCH = 45.0                # degrees below horizontal, as drawn in the assembly
SENSOR_RANGE = (20.0, 70.0)        # adjustment range of the clamp slot
PIVOT = (50.0, 0.0, S_FACE + PLATE_TOP + 13.0)   # tilt axis, along y
SENSOR_BOLTS = [(40.0, -10.0), (40.0, 10.0)]     # grid holes used
CR_SIDE, CR_END, CR_T = 8.0, 5.0, 6.0   # cradle: material beside / above+below the board, thickness
CLAMP_R, BOARD_UP, EAR, BEZEL = 8.0, 4.0, 3.0, 1.6   # clamp screw radius, board centre above the pivot


def sensor_base():
    """Base on the top plate with two ears. The cradle pivots on two M3 screws and is locked by
    two more running in arc slots, so the sensor pitch can be set anywhere in SENSOR_RANGE."""
    zb, (px, _, pz) = S_FACE + PLATE_TOP, PIVOT
    yo = BOARD[0] / 2 + CR_SIDE + 0.25
    solids = [box(34, px + 11, -(yo + EAR), yo + EAR, zb, zb + 3)]
    outline = [(px - 6, zb), (px + 11, zb), (px + 11, pz + 8), (px + 5, pz + 12.5), (px - 2, pz + 12.5), (px - 6, pz + 6)]
    for s in (1, -1):
        solids.append(prism_xz(outline, *sorted((s * yo, s * (yo + EAR)))))
    tools = [cyl(1.6, (px, -40, pz), (0, 1, 0), 80)]
    for i in range(int(SENSOR_RANGE[0]), int(SENSOR_RANGE[1]) + 1, 2):
        a = math.radians(i)
        tools.append(cyl(1.6, (px + CLAMP_R * math.sin(a), -40, pz + CLAMP_R * math.cos(a)), (0, 1, 0), 80))
    tools += [cyl(1.7, (x, y, 0), (0, 0, 1), 60) for x, y in SENSOR_BOLTS]
    return cut(fuse(*solids), *tools)


def _cradle_box(z0, z1):
    bw, bh, _ = BOARD
    return box(-bw / 2 - CR_SIDE, bw / 2 + CR_SIDE, BOARD_UP - bh / 2 - CR_END, BOARD_UP + bh / 2 + CR_END, z0, z1)


def sensor_cradle():
    """Tray for the breakout, in its own frame: x across, y up the board, z = viewing direction,
    origin on the tilt axis. The board rests on a ledge at its two short edges; the back is open
    for header pins or wires. Prints back face down."""
    bw, bh, bt = BOARD
    tools = [box(-bw / 2 - 0.2, bw / 2 + 0.2, BOARD_UP - bh / 2 - 0.2, BOARD_UP + bh / 2 + 0.2, CR_T / 2 - bt, 10),
             box(-bw / 2 + 1.5, bw / 2 - 1.5, BOARD_UP - bh / 2 - 0.2, BOARD_UP + bh / 2 + 0.2, -10, 10)]
    for s in (1, -1):
        for y in (0, CLAMP_R):                                   # M3 self-tapping, from each ear
            tools.append(cyl(1.25, (s * (bw / 2 + CR_SIDE), y, 0), (-s, 0, 0), 7.5))
        tools.append(cyl(0.85, (0, BOARD_UP + s * (bh / 2 + 2.5), -10), (0, 0, 1), 20))   # M2 for the bezel
    return cut(_cradle_box(-CR_T / 2, CR_T / 2), *tools)


def sensor_bezel():
    """Frame that holds the board in the cradle by its edges (1.5 mm overlap), two M2 screws."""
    bw, bh, _ = BOARD
    tools = [box(-bw / 2 + 1.5, bw / 2 - 1.5, BOARD_UP - bh / 2 + 1.5, BOARD_UP + bh / 2 - 1.5, -10, 10)]
    tools += [cyl(1.1, (0, BOARD_UP + s * (bh / 2 + 2.5), -10), (0, 0, 1), 20) for s in (1, -1)]
    return cut(_cradle_box(CR_T / 2, CR_T / 2 + BEZEL), *tools)


def sensor_frame(pitch=None):
    a = math.radians(SENSOR_PITCH if pitch is None else pitch)
    return frame(PIVOT, (0, 1, 0), (math.cos(a), 0, -math.sin(a)))


# --- assembly -----------------------------------------------------------------------
def rot(axis, deg):
    return cq.Location((0, 0, 0), axis, deg)


SERVO_IN_FEMUR_B = cq.Location((FEMUR - S_AXIS, Y_SHIFT, 0)) * rot((1, 0, 0), -90)


def leg_frames(sx, sy, q):
    """Coxa, femur, tibia frames in the body frame for joint angles q = (yaw, pitch, knee) in degrees."""
    coxa = cq.Location((sx * HX, sy * HY, 0)) * rot((0, 0, 1), math.degrees(math.atan2(sy, sx)) + q[0])
    femur = coxa * FEMUR_IN_COXA * rot((0, 1, 0), q[1])
    tib = femur * cq.Location((FEMUR, 0, 0)) * rot((0, 1, 0), q[2])
    return coxa, femur, tib


def placed(parts, servo, pose):
    """All solids of the robot as (name, shape, location, kind)."""
    out = [("chassis_top", parts["chassis_top"], cq.Location(), "print"),
           ("chassis_bottom", parts["chassis_bottom"], cq.Location(), "print"),
           ("cover", parts["cover"], cq.Location(), "cover"),
           ("battery", box(-36, 36, -17.5, 17.5, -14, 10), cq.Location(), "battery"),
           ("sensor_base", parts["sensor_base"], cq.Location(), "print2"),
           ("sensor_cradle", parts["sensor_cradle"], sensor_frame(), "print"),
           ("sensor_bezel", parts["sensor_bezel"], sensor_frame(), "print2")]
    for name, (sx, sy) in LEGS.items():
        yaw_loc = cq.Location((yaw_servo_x(sx), sy * HY, 0)) * rot((0, 0, 1), 0 if sx > 0 else 180)
        coxa, femur, tib = leg_frames(sx, sy, pose[name] if isinstance(pose, dict) else pose)
        out += [(f"{name}_servo_yaw", servo, yaw_loc, "servo"),
                (f"{name}_main_bracket", parts["main_bracket"], coxa * MAIN_IN_COXA, "metal"),
                (f"{name}_side_bracket", parts["side_bracket"], coxa * SIDE_IN_COXA, "metal"),
                (f"{name}_servo_pitch", servo, coxa * PITCH_SERVO_IN_COXA, "servo"),
                (f"{name}_femur", parts["femur_link"], femur, "print"),
                (f"{name}_end_bracket", parts["end_bracket"], femur * END_IN_FEMUR, "metal"),
                (f"{name}_servo_knee", servo, femur * SERVO_IN_FEMUR_B, "servo"),
                (f"{name}_knee_bracket", parts["knee_bracket"], tib, "print2"),
                (f"{name}_tibia_tube", parts["tibia_tube"], tib, "carbon"),
                (f"{name}_foot", parts["foot"], tib, "print2")]
    return out


COLORS = {"print": cq.Color(0.95, 0.45, 0.08), "print2": cq.Color(0.12, 0.12, 0.13),
          "cover": cq.Color(0.12, 0.12, 0.13), "servo": cq.Color(0.25, 0.26, 0.28),
          "battery": cq.Color(0.1, 0.3, 0.8), "metal": cq.Color(0.55, 0.57, 0.6), "carbon": cq.Color(0.03, 0.03, 0.03)}


def assembly(items):
    a = cq.Assembly(name="spiderbot_v0")
    for name, shape, loc, kind in items:
        a.add(shape, name=name, loc=loc, color=COLORS[kind])
    return a


def check(parts, servo):
    """Interference volume between every pair of solids, over the joint range."""
    poses = {"stand": (0, math.degrees(D.stand_pitch), math.degrees(D.stand_knee))}
    for yaw in (-45, 0, 45):
        for pitch in (-90, 60):
            for knee in (0, KNEE_MAX):
                if pitch == 60 and knee == KNEE_MAX:
                    continue  # leg fully tucked: the foot ends up inside the hip, a pose limit not a part clash
                poses[f"yaw{yaw} pitch{pitch} knee{knee}"] = (yaw, pitch, knee)
    worst = 0.0
    for pname, pose in poses.items():
        items = [(n, s.moved(l)) for n, s, l, _ in placed(parts, servo, pose)]
        # one leg against everything is enough: the four legs are symmetric
        mine = [it for it in items if it[0].startswith("FL_")]
        rest = [it for it in items if not it[0].startswith("FL_")]
        pairs = [(a, b) for i, a in enumerate(mine) for b in mine[i + 1:]] + [(a, b) for a in mine for b in rest]
        hits = []
        for (na, sa), (nb, sb) in pairs:
            ba, bb = sa.BoundingBox(), sb.BoundingBox()
            if (ba.xmin > bb.xmax or bb.xmin > ba.xmax or ba.ymin > bb.ymax or bb.ymin > ba.ymax
                    or ba.zmin > bb.zmax or bb.zmin > ba.zmax):
                continue
            v = sa.intersect(sb).Volume()
            if v > 0.5:
                hits.append(f"{na} x {nb}: {v:.1f} mm^3")
                worst = max(worst, v)
        print(f"  {pname:28s} {'OK' if not hits else '; '.join(hits)}")
    return worst


def render(asm, path, roll, elevation, azimuth=0):
    from cadquery.vis import show
    show(asm, width=1400, height=1000, screenshot=str(path), interact=False,
         zoom=1.3, elevation=elevation, roll=roll, azimuth=azimuth)


if __name__ == "__main__":
    out = HERE / "out"
    out.mkdir(exist_ok=True)
    parts = {"femur_link": femur_link(), "knee_bracket": knee_bracket(), "tibia_tube": tibia_tube(), "foot": foot(),
             "chassis_top": chassis_top(), "chassis_bottom": chassis_bottom(), "cover": cover(),
             "sensor_base": sensor_base(), "sensor_cradle": sensor_cradle(), "sensor_bezel": sensor_bezel()}
    bought = {f"{n}_bracket": cq.importers.importStep(str(BRACKETS / f"STS3215_{n.capitalize()}_bracket.step")).val()
              for n in ("main", "side", "end")}
    for name, shape in parts.items():
        assert shape.isValid(), name
        shape.exportStep(str(out / f"{name}.step"))
        shape.exportStl(str(out / f"{name}.stl"), 0.05, 0.2)
        bb = shape.BoundingBox()
        print(f"{name:15s} {bb.xlen:6.1f} x {bb.ylen:5.1f} x {bb.zlen:5.1f} mm  {shape.Volume() / 1000:5.1f} cm^3")
    print(f"top plate: {chassis_top.grid_holes} grid holes on a {GRID:.0f} mm pitch for M3 heat-set inserts")
    print(f"carbon tube: {TUBE_OD:.0f}/{TUBE_ID:.0f} mm, cut length {TUBE_TOP - TUBE_END:.0f} mm, x4")
    for pitch in (*SENSOR_RANGE, SENSOR_PITCH):      # the cradle must clear the base over the whole slot
        for n in ("sensor_cradle", "sensor_bezel"):
            v = parts[n].moved(sensor_frame(pitch)).intersect(parts["sensor_base"]).Volume()
            assert v < 0.01, f"{n} hits the base at pitch {pitch}: {v:.2f} mm^3"
    a = math.radians(SENSOR_PITCH)
    sx_, sz_ = (PIVOT[0] + BOARD_UP * math.sin(a) + CR_T / 2 * math.cos(a),
                PIVOT[2] + BOARD_UP * math.cos(a) - CR_T / 2 * math.sin(a))
    print(f"sight sensor: board {BOARD[0]:.0f} x {BOARD[1]:.0f} mm, pitch {SENSOR_PITCH:.0f} deg down "
          f"(adjustable {SENSOR_RANGE[0]:.0f}-{SENSOR_RANGE[1]:.0f}), sensor face at x {sx_:.1f}, z {sz_:.1f} mm in the body frame")
    parts.update(bought)
    print(f"coxa {COXA:.2f} mm (brackets), hip pitch axis {HIP_DZ:+.1f} mm from the yaw servo centre, "
          f"femur flange at {X_FLANGE:.1f} mm")
    servo = cq.importers.importStep(str(SERVO_STEP)).val()
    stand = (0, math.degrees(D.stand_pitch), math.degrees(D.stand_knee))
    asm = assembly(placed(parts, servo, stand))
    asm.export(str(out / "spiderbot_assembly.step"))
    print(f"wrote {out}/spiderbot_assembly.step")
    if "--check" in sys.argv:
        print("interference check (front-left leg against everything):")
        print(f"  worst overlap {check(parts, servo):.1f} mm^3")
    if "--view" in sys.argv:   # interactive 3D window: drag to rotate, scroll to zoom, q to quit
        from cadquery.vis import show
        show(asm, width=1400, height=1000)
        sys.exit()
    if "--no-render" not in sys.argv:
        for name, *v in (("iso", -35, -60, 0), ("top", 0, 0, 0), ("side", 0, -90, 0)):
            render(asm, out / f"render_{name}.png", *v)
        print(f"wrote {out}/render_*.png")
