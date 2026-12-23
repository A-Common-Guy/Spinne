# Spinne

A small four-legged spider robot built around twelve Feetech STS3215 bus servos, meant to
walk with a learned policy running on a microcontroller.

![assembly](cad/out/render_iso.png)

**Status:** parts are being printed. Nothing has walked outside the simulator yet.

## The robot

|  |  |
|---|---|
| Legs | 4, three joints each (hip yaw, hip pitch, knee) |
| Servos | 12 × STS3215, 12 V |
| Size | 334 × 274 mm standing, belly about 70 mm off the ground |
| Mass | about 1.25 kg |
| Links | coxa 46 mm, femur 105 mm, tibia 100 mm |
| Brain | ESP32-S3 or Teensy 4.1, 50 Hz control loop |
| Sensors | MPU9250 IMU, servo feedback, VL53L7CX depth sensor (planned) |
| Battery | 3S LiPo |

The coxa is made from off-the-shelf aluminium servo brackets. The femur, knee fork, body
plates and sensor mount are printed. The tibias are 10/8 mm carbon tube cut to 100 mm, with
TPU feet. The top plate has a 10 mm grid of M3 insert holes, so electronics can move around
without reprinting it.

| Top | Side |
|---|---|
| ![top](cad/out/render_top.png) | ![side](cad/out/render_side.png) |

## Layout

```
spiderbot_design.py   geometry, masses and the MuJoCo model; everything else reads from here
cad/                  CadQuery script, vendor STEP files, generated parts in cad/out/
sim/                  terrain, training, benchmark, viewer
sim/runs/             results of each training run (no weights)
```

Link lengths live in `spiderbot_design.py` only. Change them there and both the CAD and the
simulation follow.

## CAD

```
cd cad
uv run --python 3.12 --with cadquery spiderbot_cad.py --check
```

Writes a STEP and STL per printed part, the full assembly and the renders above, then checks
the parts for collisions over the joint range. Use `--view` for an interactive window.

## Simulation

MuJoCo on the CPU, PPO in PyTorch. Needs `mujoco`, `torch`, `numpy` and, for videos,
`imageio` with `imageio-ffmpeg`.

```
cd sim
python train.py --name myrun --steps 100e6     # train, then benchmark
python play.py myrun                           # drive it with the keyboard
python video.py myrun                          # render a clip
python codesign.py --table                     # compare runs
```

Training covers rough ground, slopes, stairs and blocks at eight difficulty levels. The
servo model (gains, torque limit, friction, speed limit) follows identified STS3215
parameters, and each run trains across randomised copies of the robot.

`play.py` keys: arrows for speed and turning, `,` `.` to sidestep, Enter to stop,
PageUp/PageDown for difficulty, Home/End for terrain type, Delete to reset.

The geometry came out of a sweep over femur, tibia and body proportions, each trained and
scored on the same terrain set. A longer femur and a longer body helped; a longer tibia
did not.

## Open points

- Reverse and sidestepping are not learned reliably yet.
- The depth sensor does not improve climbing so far; placement and policy memory are being
  worked on.
- Gear backlash and leg self-collision are not modelled.

## Credits

The servo and bracket models in `cad/vendor/` are third-party files, included for
convenience. They remain under their authors' terms.
