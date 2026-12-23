#!/usr/bin/env python3
"""Spiderbot: single source of truth for geometry, mass and the MuJoCo model.

    python3 spiderbot_design.py            # print the budget, write spiderbot.xml
    .venv/bin/python spiderbot_design.py --sim   # also settle it in simulation

Frames: x forward, y left, z up. Leg order FL, FR, RL, RR; joints per leg:
hip yaw, hip pitch, knee. Positive pitch/knee rotates the link downwards.
All lengths in metres, masses in kg. The CAD (cad/spiderbot_cad.py) and the
training code (sim/) both read their numbers from here.
"""
import dataclasses
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

G = 9.81
KGCM = 0.0980665  # N*m per kg*cm
DEG = math.pi / 180

# Joint limits, from the CAD interference check
YAW_RANGE = (-45 * DEG, 45 * DEG)
PITCH_RANGE = (-90 * DEG, 60 * DEG)
KNEE_RANGE = (0.0, 150 * DEG)


@dataclass
class Servo:
    """Feetech STS3215, 12 V (C047). Dimensions measured from the STEP in cad/vendor.

    Model: the firmware is a P controller on position (register P = 32, no I/D, acceleration
    profile off) driving a DC motor, so
        motor torque = clip(clip(kp * error, +-pwm_torque) - kv * velocity, +-stall)
    i.e. the duty cycle saturates first (so torque falls off with speed), then the gearbox limit.
    kp, kv, friction and armature come from the Rhoban BAM identification of the 12 V servo
    (bam/params/feetech_sts3215_12V), converted with its to_mujoco formula. BAM extrapolates
    a stall torque of 6.6 N*m from light-load data; the limit used here is the datasheet
    stall (30 kg*cm at 2.7 A), which is what the gearbox actually delivers.
    The firmware also slews its target at max_speed. Not modelled: ~0.5 deg backlash,
    load-dependent gear friction."""
    name: str = "sts3215-12v"
    length: float = 0.0454
    width: float = 0.0248
    height: float = 0.0318          # case only, along the output shaft
    axis_from_end: float = 0.0102
    mass: float = 0.055
    stall: float = 30 * KGCM        # N*m, datasheet
    pwm_torque: float = 6.4         # N*m at full duty with the rotor stopped, from BAM (kt * V / R * 0.97)
    rated: float = 10 * KGCM        # N*m, datasheet "rated torque": the sustained-load budget
    max_speed: float = 4.9          # rad/s, firmware target slew limit (~no-load speed, 45 rpm)
    kp: float = 17.7                # N*m/rad at firmware P = 16 (scales linearly: 35.4 at P = 32).
                                    # P = 32 at 12 V made every small target change saturate the motor.
    kv: float = 1.22                # N*m*s/rad, back-EMF
    damping: float = 0.04           # N*m*s/rad, viscous friction
    frictionloss: float = 0.14      # N*m, dry friction
    armature: float = 0.028         # reflected rotor inertia, kg*m^2


SERVOS = {
    "sts3215": Servo(),
    # STS3250: reseller figures only (50 kg*cm stall, 16 rated, 75 rpm, 74.5 g, same envelope).
    # Gains scaled from the 3215 by stall torque and speed; nobody has identified this servo.
    "sts3250": Servo(name="sts3250", mass=0.0745, stall=50 * KGCM, rated=16 * KGCM, max_speed=7.8,
                     pwm_torque=10.7, kp=29.5, kv=1.28, frictionloss=0.2, armature=0.03),
}


@dataclass
class Imu:  # noise = datasheet noise density x sqrt(100 Hz bandwidth), rms per sample
    name: str
    gyro_noise: float    # rad/s
    accel_noise: float   # m/s^2


IMUS = {
    "mpu9250": Imu("mpu9250", 0.010 * 10 * DEG, 300e-6 * 10 * G),
    "mpu6050": Imu("mpu6050", 0.005 * 10 * DEG, 400e-6 * 10 * G),
}

# Lower bounds set by the servo size (see the asserts in cad/spiderbot_cad.py)
MIN = {"hip_x": 0.045, "hip_y": 0.035, "coxa": 0.042, "femur": 0.072, "tibia": 0.060}
MIN_FEMUR_BRACKETS = 0.094   # pitch servo swing (39.5) + 12 mm box + end bracket and knee servo (42.2)


@dataclass
class Design:
    servo: Servo = field(default_factory=Servo)
    imu: Imu = field(default_factory=lambda: IMUS["mpu9250"])
    imu_pos: tuple = (0.0, 0.0, 0.010)
    hip_x: float = 0.065       # hip yaw axis position on the body
    hip_y: float = 0.035
    coxa: float = 0.04575      # yaw axis -> hip pitch axis: main bracket (26) + side bracket (19.75)
    hip_dz: float = -0.020     # hip pitch axis height relative to the yaw servo centre (side bracket, shaft down)
    femur: float = 0.105       # hip pitch axis -> knee axis (two servos in line)
    tibia: float = 0.100       # knee axis -> foot centre
    tube_u: float = 0.027      # carbon tube axis offset from the knee axis
    foot_r: float = 0.008
    body_h: float = 0.037
    stand_pitch: float = -20 * DEG   # nominal pose: the policy acts around it
    stand_knee: float = 110 * DEG
    # "brackets": metal coxa (bought main + side bracket) carrying the hip pitch servo, printed femur
    #             link with an end bracket holding the knee servo.
    # "printed":  the first layout, kept so that old training runs still load: printed coxa forks,
    #             both leg servos inside a printed femur frame, hip_dz = 0.
    layout: str = "brackets"
    # masses: printed parts from CAD volumes at ~1 g/cm^3, aluminium brackets from their STEP volume, plus fasteners
    body_mass: float = 0.260   # chassis 45 g + 3S 1500 mAh 135 g + electronics, wiring, screws 80 g
    coxa_mass: float = 0.018             # printed layout: the two printed forks
    femur_frame_mass: float = 0.014      # printed layout, at the minimum femur length
    femur_frame_per_m: float = 0.15      # printed layout: extra frame per metre of femur beyond the minimum
    coxa_brackets_mass: float = 0.021    # main 9.3 g + side 7.3 g + screws
    femur_link_mass: float = 0.039       # at femur 105: printed link 30 g + end bracket 6.1 g + screws
    femur_link_per_m: float = 0.25       # two 5 x 25 mm cheeks
    knee_bracket_mass: float = 0.016
    tube_per_m: float = 0.045            # 10/8 mm carbon tube
    foot_mass: float = 0.003

    def replace(self, **kw):
        return dataclasses.replace(self, **kw)

    def check(self):
        for k, lo in MIN.items():
            assert getattr(self, k) >= lo - 1e-9, f"{k}={getattr(self, k)} below minimum {lo}"
        assert self.tibia > self.tube_u
        assert self.layout in ("brackets", "printed")
        if self.layout == "brackets":
            assert self.femur >= MIN_FEMUR_BRACKETS - 1e-9, f"femur={self.femur} too short for the bracket layout"

    @property
    def femur_mass(self):
        """Everything that moves with the femur, servos included."""
        if self.layout == "printed":
            return 2 * self.servo.mass + self.femur_frame_mass + self.femur_frame_per_m * (self.femur - MIN["femur"])
        return self.servo.mass + self.femur_link_mass + self.femur_link_per_m * (self.femur - 0.105)

    @property
    def coxa_total_mass(self):
        """Everything that moves with the coxa, the hip pitch servo included in the bracket layout."""
        return self.coxa_mass if self.layout == "printed" else self.coxa_brackets_mass + self.servo.mass

    @property
    def tibia_mass(self):
        return self.knee_bracket_mass + self.tube_per_m * self.tibia + self.foot_mass

    @property
    def total_mass(self):
        return self.body_mass + 4 * (self.servo.mass + self.coxa_total_mass + self.femur_mass + self.tibia_mass)

    @property
    def body_size(self):
        return (2 * (self.hip_x - 0.004), 2 * (self.hip_y + self.servo.width / 2), self.body_h)

    def stand_geometry(self):
        """Foot position relative to the hip yaw axis in the nominal pose: (reach, drop)."""
        tib = self.stand_pitch + self.stand_knee
        reach = self.coxa + self.femur * math.cos(self.stand_pitch) + self.tibia * math.cos(tib)
        drop = self.femur * math.sin(self.stand_pitch) + self.tibia * math.sin(tib)
        return reach, drop

    @property
    def hip_height(self):
        """Hip pitch axis height above the ground in the nominal pose."""
        return self.stand_geometry()[1] + self.foot_r

    @property
    def stand_height(self):
        """Body centre (yaw servo centre) height above the ground in the nominal pose."""
        return self.hip_height - self.hip_dz

    def default_qpos(self):
        return [0.0, self.stand_pitch, self.stand_knee] * 4


LEGS = {"FL": (1, 1), "FR": (1, -1), "RL": (-1, 1), "RR": (-1, -1)}
JOINTS = ("hip_yaw", "hip_pitch", "knee")


def report(d: Design):
    reach, drop = d.stand_geometry()
    diag = reach * math.sqrt(0.5)
    fx, fy = 2 * (d.hip_x + diag), 2 * (d.hip_y + diag)
    arm = reach - d.coxa  # horizontal distance foot -> hip pitch axis
    b = d.body_size
    print(f"total mass        {d.total_mass * 1000:6.0f} g  (servos {12 * d.servo.mass * 1000:.0f} g)")
    print(f"body              {b[0] * 1000:.0f} x {b[1] * 1000:.0f} x {b[2] * 1000:.0f} mm")
    print(f"links             coxa {d.coxa * 1000:.0f} / femur {d.femur * 1000:.0f} / tibia {d.tibia * 1000:.0f} mm")
    print(f"standing          footprint {fx * 1000:.0f} x {fy * 1000:.0f} mm, hip pitch axis {d.hip_height * 1000:.0f} mm, "
          f"body centre {d.stand_height * 1000:.0f} mm, belly {(d.stand_height - d.body_h / 2 - 0.004) * 1000:.0f} mm above ground")
    print(f"max leg reach     {(d.coxa + d.femur + d.tibia) * 1000:.0f} mm from yaw axis")
    print("hip pitch torque (static, standing pose):")
    for name, n, dyn in (("creep, 3 legs down", 3, 1.0), ("trot, 2 legs down", 2, 1.0),
                         ("trot with 2x dynamic peak", 2, 2.0)):
        tau = d.total_mass * G / n * arm * dyn
        print(f"  {name:26s} {tau / KGCM:5.1f} kg*cm  = {100 * tau / d.servo.stall:3.0f}% of stall")


def mjcf(d: Design, hfield=None) -> str:
    """MuJoCo model. hfield=None gives a flat floor; otherwise a dict with nrow, ncol,
    size_x, size_y (full extents, m), zrange and zmin for a height field whose corner
    sits at the world origin (the data is filled in after loading)."""
    d.check()
    s = d.servo
    bx, by, bz = (v / 2 for v in d.body_size)
    off = s.length / 2 - s.axis_from_end
    yaw_box = f"{s.length / 2:.4f} {s.width / 2:.4f} {s.height / 2:.4f}"
    # tibia frame: x from the knee axis to the foot; the tube runs beside the knee
    drop = math.sqrt(d.tibia ** 2 - d.tube_u ** 2)
    beta = math.atan2(drop, d.tube_u)
    cb, sb = math.cos(beta), math.sin(beta)
    tube_top = (d.tube_u * cb - 0.007 * sb, d.tube_u * sb + 0.007 * cb)
    bracket = (0.6 * d.tube_u * cb, 0.6 * d.tube_u * sb)
    servo_box = f"{s.width / 2:.4f} {s.height / 2:.4f} {s.length / 2:.4f}"   # standing on end, shaft along y
    if d.layout == "printed":
        coxa_geoms = f'        <geom class="mass" type="box" size="{d.coxa / 2:.4f} 0.01 0.02" pos="{d.coxa / 2:.4f} 0 0" mass="{d.coxa_mass}"/>'
        femur_geoms = (f'          <geom class="collide" type="box" size="{d.femur / 2 + s.axis_from_end:.4f} {s.height / 2 + 0.002:.4f} {s.width / 2:.4f}" '
                       f'pos="{d.femur / 2:.4f} 0 0" mass="{d.femur_mass:.4f}"/>')
    else:
        # coxa: the two brackets meet 26 mm from the yaw axis; the pitch servo stands on end, shaft at the bottom
        coxa_geoms = (f'        <geom class="mass" type="box" size="0.013 0.02 0.02" pos="0.022 0 0" mass="{d.coxa_brackets_mass}"/>\n'
                      f'        <geom class="collide" type="box" size="{servo_box}" pos="{d.coxa} 0 {d.hip_dz + off:.4f}" mass="{s.mass}"/>')
        # femur: printed link from the hip to the end bracket, then the knee servo with its shaft at the knee
        x_flange = d.femur - (s.length - s.axis_from_end) - 0.007
        link = d.femur_mass - s.mass
        femur_geoms = (f'          <geom class="collide" type="box" size="{x_flange / 2 + 0.005:.4f} 0.025 0.0126" pos="{x_flange / 2 - 0.005:.4f} 0 0" mass="{link:.4f}"/>\n'
                       f'          <geom class="collide" type="box" size="{s.length / 2:.4f} {s.height / 2:.4f} {s.width / 2:.4f}" pos="{d.femur - off:.4f} 0 0" mass="{s.mass}"/>')
    legs, acts, emf, sens = [], [], [], []
    for name, (sx, sy) in LEGS.items():
        yaw = math.atan2(sy, sx)
        legs.append(f"""
      <geom class="mass" type="box" size="{yaw_box}" pos="{sx * (d.hip_x - off):.4f} {sy * d.hip_y:.4f} 0" mass="{s.mass}"/>
      <body name="{name}_coxa" pos="{sx * d.hip_x:.4f} {sy * d.hip_y:.4f} 0" euler="0 0 {yaw:.5f}">
        <joint name="{name}_hip_yaw" axis="0 0 1" range="{YAW_RANGE[0]:.4f} {YAW_RANGE[1]:.4f}"/>
{coxa_geoms}
        <body name="{name}_femur" pos="{d.coxa} 0 {d.hip_dz}">
          <joint name="{name}_hip_pitch" axis="0 1 0" range="{PITCH_RANGE[0]:.4f} {PITCH_RANGE[1]:.4f}"/>
{femur_geoms}
          <body name="{name}_tibia" pos="{d.femur} 0 0">
            <joint name="{name}_knee" axis="0 1 0" range="{KNEE_RANGE[0]:.4f} {KNEE_RANGE[1]:.4f}"/>
            <geom class="mass" type="sphere" size="0.012" pos="{bracket[0]:.4f} 0 {bracket[1]:.4f}" mass="{d.knee_bracket_mass}"/>
            <geom class="collide" type="capsule" size="0.005" fromto="{tube_top[0]:.4f} 0 {tube_top[1]:.4f} {d.tibia} 0 0" mass="{d.tube_per_m * d.tibia:.4f}" rgba="0.05 0.05 0.05 1"/>
            <geom name="{name}_foot" class="collide" type="sphere" pos="{d.tibia} 0 0" size="{d.foot_r}" mass="{d.foot_mass}" rgba="0.1 0.1 0.1 1"/>
            <site name="{name}_foot" pos="{d.tibia} 0 0" size="{d.foot_r + 0.003}"/>
          </body>
        </body>
      </body>""")
        for j in JOINTS:
            acts.append(f'    <position name="{name}_{j}" joint="{name}_{j}"/>')
            emf.append(f'    <velocity class="emf" name="{name}_{j}_emf" joint="{name}_{j}"/>')
        sens.append(f'    <touch name="{name}_touch" site="{name}_foot"/>')
    for name in LEGS:
        for j in JOINTS:
            sens.append(f'    <jointactuatorfrc name="{name}_{j}_frc" joint="{name}_{j}"/>')
    for name in LEGS:
        sens.append(f'    <framepos name="{name}_footpos" objtype="site" objname="{name}_foot"/>')
    z0 = d.stand_height + 0.002
    q = " ".join(f"{v:.4f}" for v in d.default_qpos())
    if hfield is None:
        asset = ""
        ground = '<geom name="floor" class="terrain" type="plane" size="3 3 0.1"/>'
    else:
        h = hfield
        asset = (f'  <asset>\n    <hfield name="terrain" nrow="{h["nrow"]}" ncol="{h["ncol"]}" '
                 f'size="{h["size_x"] / 2:.4f} {h["size_y"] / 2:.4f} {h["zrange"]:.4f} 0.05"/>\n  </asset>\n')
        ground = (f'<geom name="floor" class="terrain" type="hfield" hfield="terrain" '
                  f'pos="{h["size_x"] / 2:.4f} {h["size_y"] / 2:.4f} {h["zmin"]:.4f}"/>')
    return f"""<mujoco model="spiderbot">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.004" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <default>
    <joint damping="{s.damping}" armature="{s.armature}" frictionloss="{s.frictionloss}" actuatorfrcrange="-{s.stall:.3f} {s.stall:.3f}"/>
    <position kp="{s.kp}" forcerange="-{s.pwm_torque} {s.pwm_torque}" inheritrange="1"/>
    <geom friction="0.8 0.005 0.0001" rgba="0.9 0.45 0.1 1"/>
    <default class="emf"><velocity kv="{s.kv}" ctrlrange="-1 1" forcelimited="false"/></default>
    <default class="mass"><geom contype="0" conaffinity="0" rgba="0.2 0.2 0.2 1"/></default>
    <default class="collide"><geom contype="0" conaffinity="1"/></default>
    <default class="terrain"><geom contype="1" conaffinity="0" rgba="0.55 0.55 0.5 1"/></default>
  </default>
{asset}  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" directional="true"/>
    {ground}
    <body name="base" pos="0 0 {z0:.4f}">
      <freejoint/>
      <geom name="chassis" class="collide" type="box" size="{bx:.4f} {by:.4f} {bz:.4f}" mass="{d.body_mass}"/>
      <site name="imu" pos="{d.imu_pos[0]} {d.imu_pos[1]} {d.imu_pos[2]}" size="0.004" rgba="0 0.6 1 1"/>{"".join(legs)}
    </body>
  </worldbody>
  <actuator>
{chr(10).join(acts)}
{chr(10).join(emf)}
  </actuator>
  <sensor>
{chr(10).join(sens)}
    <gyro name="imu_gyro" site="imu"/>
    <accelerometer name="imu_accel" site="imu"/>
  </sensor>
  <keyframe>
    <key name="stand" qpos="0 0 {z0:.4f} 1 0 0 0 {q}" ctrl="{q}{" 0" * 12}"/>
  </keyframe>
</mujoco>
"""


def simulate(path: Path, d: Design):
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, data, 0)
    for _ in range(int(2.0 / m.opt.timestep)):
        mujoco.mj_step(m, data)
    frc = [abs(f) for f in data.qfrc_actuator[6:]]
    up_z = data.xmat[m.body("base").id][8]
    acc = data.sensor("imu_accel").data
    print(f"\nsim: model mass {sum(m.body_mass) * 1000:.0f} g, settled hip height "
          f"{data.qpos[2] * 1000:.0f} mm, tilt {math.degrees(math.acos(min(1, up_z))):.1f} deg, "
          f"accel [{acc[0]:.2f} {acc[1]:.2f} {acc[2]:.2f}]")
    for k, j in enumerate(JOINTS):
        tau = max(frc[k::3])
        print(f"  {j:10s} holding torque {tau / KGCM:5.1f} kg*cm = {100 * tau / d.servo.stall:3.0f}% of stall")


if __name__ == "__main__":
    imu = next((a.split("=")[1] for a in sys.argv if a.startswith("--imu=")), "mpu9250")
    design = Design(imu=IMUS[imu])
    report(design)
    out = Path(__file__).with_name("spiderbot.xml")
    out.write_text(mjcf(design))
    print(f"wrote {out}")
    if "--sim" in sys.argv:
        simulate(out, design)
