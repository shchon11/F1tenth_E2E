<p align="center">
  <img src="docs/media/readme/hero_fleet.webp" width="100%" alt="1536 cars driving the IFAC 2026 course at once">
</p>

<h1 align="center">TENTH</h1>

<p align="center">
  <b>A racing simulator and learning environment for 1/10-scale autonomous cars.</b><br>
  Drive it like a game. Train in it like a lab.
</p>

<p align="center">
  <b>English</b> · <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <a href="#the-simulator">Simulator</a> ·
  <a href="#the-driving-stack">Driving stack</a> ·
  <a href="#learning-environment-and-data">Learning</a> ·
  <a href="#quick-start">Quick start</a>
</p>

<p align="center">
  <img alt="Linux" src="https://img.shields.io/badge/Linux-x86__64-2b2f36">
  <img alt="Godot 4.7" src="https://img.shields.io/badge/Godot-4.7-2b2f36">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-2b2f36">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-GPU-2b2f36">
</p>

---

TENTH is a simulator for [RoboRacer](https://roboracer.ai) (formerly F1TENTH) autonomous racing, and the reinforcement-learning environment built on the same physics.

Pick a course, a car and a driver, and race. Driving, building a car and editing a course are all done in the app.
The same simulation core runs **1536 cars at once** on a GPU, which is how the driving policies in this repository are trained.

> Above: 1536 cars driving the IFAC 2026 course at once, as the app draws them. Each pale shape is one car.

<br>

## Highlights

- **Race the way the events are run.** Qualifying with boxes that are placed and then removed, and head-to-head finals with opposite-side starts.
- **13 real competition courses**, from ICRA 2022 to IFAC 2026. Edit them, generate new ones, or import one from a recording of your own car.
- **A garage with real parts.** 25 2D LiDARs, 18 IMUs and 17 3D LiDARs to fit, with a live 3D point cloud.
- **Three ways to execute a plan**, from an ideal car to a real controller under full vehicle dynamics.
- **Training you can watch.** Every car of a running job, its progress and its exam scores, on this PC or a remote server.
- **An end-to-end driver.** LiDAR in, a one-second trajectory and speed profile out.

<br>

## The simulator

<p align="center">
  <img src="docs/media/readme/main_menu.jpg" width="100%" alt="TENTH main menu: Drive, Garage, Courses, Training, Records">
</p>

Five screens: **Drive**, **Garage**, **Courses**, **Training**, **Records**.
The app is a Godot 4 front end. A Python simulation server runs the physics, the sensors and the drivers on the GPU.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/readme/system_dark.svg">
    <img src="docs/media/readme/system_light.svg" width="100%" alt="TENTH app, simulation server, library and training runs">
  </picture>
</p>

> The interface is currently in Korean.

<br>

### Drive

<p align="center">
  <img src="docs/media/readme/race_1v1.webp" width="100%" alt="Head-to-head race: a learned policy closing on the opponent">
</p>

Two session formats, both taken from how the events are actually run.

- **Qualifying.** One car on the course. Boxes are placed, then removed part-way through. The score is the longest run of clean laps, then the best lap.
- **Head-to-head.** Two cars start on opposite sides of the course. Each is timed from its own line, to a target lap count or a time limit.

A session shows its preparation stages while it loads, then starts on a 3-2-1 count. It ends in a result screen with a lap table and is saved as a replay.

<table>
  <tr>
    <td width="50%"><img src="docs/media/readme/drive_setup_1v1.jpg" alt="Race setup"><br><sub>Setup: course, driver, car, execution, format, opponent, boxes.</sub></td>
    <td width="50%"><img src="docs/media/readme/drive_prep.jpg" alt="Preparing a session"><br><sub>Preparing. The stage in progress is shown while the session loads.</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/media/readme/drive_count.jpg" alt="The 3-2-1 start"><br><sub>3-2-1, then go. Here, qualifying with boxes on the course.</sub></td>
    <td width="50%"><img src="docs/media/readme/drive_result_1v1.jpg" alt="Head-to-head result"><br><sub>Result of a five-lap final.</sub></td>
  </tr>
</table>

<br>

### Courses

<p align="center">
  <img src="docs/media/readme/course_gallery.png" width="100%" alt="The 13 competition courses">
</p>

All 13 courses come from maps of real events.

<table>
  <tr>
    <td width="50%"><img src="docs/media/readme/courses_list.jpg" alt="Course list"><br><sub><b>Browse.</b> Pick a course and press Drive.</sub></td>
    <td width="50%"><img src="docs/media/readme/course_edit.jpg" alt="Course editor"><br><sub><b>Edit.</b> Hoses, boxes, start line and direction, then a test drive.</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/media/readme/course_generate.jpg" alt="Course generator"><br><sub><b>Generate.</b> Size, length, width and hairpins in; a new course out.</sub></td>
    <td width="50%"><img src="docs/media/readme/course_import.jpg" alt="Import from a recording"><br><sub><b>Import.</b> A recording from a real car becomes a course, with the car's measured limits.</sub></td>
  </tr>
</table>

<br>

### Garage

<p align="center">
  <img src="docs/media/readme/lidar3d_cloud.webp" width="100%" alt="A 32-channel 3D LiDAR point cloud while driving">
</p>

Build the car you actually have: chassis, tyres, drive, steering, sensors and computer.
The default is a Traxxas Slash 4x4 with a Hokuyo UST-10LX.

The sensor catalogue holds **25 2D LiDARs, 18 IMUs and 17 3D LiDARs**. Each value shows where it came from: a datasheet or an assumption.
What you fit is what the driver sees, including field of view, range, rate and noise.

<table>
  <tr>
    <td width="33%"><img src="docs/media/readme/garage.jpg" alt="Garage"><br><sub>The garage.</sub></td>
    <td width="33%"><img src="docs/media/readme/garage_lidar2d.jpg" alt="Choosing a 2D LiDAR"><br><sub>A 360° 2D LiDAR and its coverage.</sub></td>
    <td width="33%"><img src="docs/media/readme/garage_lidar3d.jpg" alt="Choosing a 3D LiDAR"><br><sub>A 3D LiDAR with its vertical field of view.</sub></td>
  </tr>
</table>

<br>

### Execution modes

<p align="center">
  <img src="docs/media/readme/exec_modes.jpg" width="72%" alt="The setup screen; execution is the fourth row">
</p>

A driver outputs a plan. How that plan becomes motion is your choice.

| Mode | What happens to the plan |
|---|---|
| **Ideal** | The car follows it exactly. |
| **Vehicle response** | Steering and speed lag and saturate like the real actuators. |
| **Real follower** | A real tracking controller drives it under full vehicle dynamics. |

<br>

### Training

<p align="center">
  <img src="docs/media/readme/train_live_follow.jpg" width="100%" alt="A training job running on a remote server, following one of its cars">
</p>

The Training screen reads running and finished jobs, on this PC or on a remote server.

- **Live view** of every car in the job, from above or following one car.
- **Progress** of each job: laps per minute, speed, best lap and time remaining.
- **Exam scores** for each checkpoint under the event's rules, next to a reference driver.
- **Compare** jobs on the same scores.
- **Checkpoint to driver.** Register a checkpoint and race it in Drive.

Where your jobs live, a local folder or a remote server, is set in `~/.config/tenth/training.yaml`. The format is in `library/training.example.yaml`.

For a new job the app builds the command. Starting it from the app is planned.

<p align="center">
  <img src="docs/media/readme/train_scores.jpg" width="72%" alt="Exam scores of a job's checkpoints against a reference driver, above a live view of its cars">
</p>

<br>

### Drivers

<p align="center">
  <img src="docs/media/readme/real_vs_sim.png" width="100%" alt="A real race-day recording next to the same stack driving in TENTH">
</p>

| Driver | What it is |
|---|---|
| **Learned policy** | The end-to-end driver described below. |
| **Follow-the-Gap** | The classic reactive baseline. |
| **HYU_WS** | A complete on-car race stack, ported to run as a driver. |

HYU_WS is the stack that raced on the real car. The figure shows its race-day recording on the IFAC 2026 course, next to the same stack in TENTH with the boxes in the same places.

<br>

## The driving stack

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/readme/e2e_dark.svg">
    <img src="docs/media/readme/e2e_light.svg" width="100%" alt="LiDAR and IMU into the policy, a one-second plan out, then controller and car">
  </picture>
</p>

The policy reads the last few LiDAR scans and the IMU. It needs no map, no localisation and no camera.

Its output is a **plan**, not a steering command: ten points covering the next second, each with a speed.
A controller tracks that plan. The policy re-plans every 0.1 s.

A small recurrent memory lets it remember what it has just driven past.

<br>

## Learning environment and data

<p align="center">
  <img src="docs/media/readme/train_follow.webp" width="100%" alt="1536 cars sharing one course, drawn as pale shapes around the car being followed">
</p>

- **Batched on the GPU.** Physics, LiDAR and contacts for 1536 cars are simulated together in PyTorch.
- **Physics from the real car.** Speed response and LiDAR noise and dropouts are fitted to recordings from race days. Steering response is identified from recordings of the real car.
- **Trained by reinforcement learning**, from scratch, on one course or on many.
- **Examined like a race.** Each checkpoint drives qualifying sessions with boxes placed and removed, and is scored on consecutive clean laps and best lap.

<br>

## Quick start

**Requirements**

- Linux x86_64
- Python 3.10 or newer
- An NVIDIA GPU is recommended. On CPU the simulator runs at about 0.4× real time.
- `git`, `curl` and `unzip`
- Godot is not needed in advance. The build script downloads Godot 4.7.2 and checks its hash.

**Install the app**, from a checkout of this repository:

```bash
./setup.sh                           # virtualenv, PyTorch and the simulator package
packaging/tenth/build.sh             # builds game/build/dist/TENTH/ from the committed HEAD

mkdir -p ~/Applications
cp -r game/build/dist/TENTH ~/Applications/
~/Applications/TENTH/install.sh --python "$PWD/.venv/bin/python" --gpu 0
```

The first build downloads Godot and its export templates, about 1.3 GB.

**Run**

```bash
~/Applications/TENTH/tenth-launch          # or the TENTH icon in the application menu
~/Applications/TENTH/tenth-launch check    # start the server only, print what it uses, exit
```

Settings live in `~/.config/tenth/config.yaml`.

**Run from the checkout**, without installing:

```bash
.venv/bin/python game/tools/tenth.py run
```

**On a fresh checkout**

- **Follow-the-Gap drives right away.** All 13 course maps are in the repository.
- **Learned drivers need their checkpoint files**, which are not stored here. Without one, the setup screen says the checkpoint is missing.
- **Boxes.** Where a course has no saved box layouts on this PC, boxes are placed at random and the setup screen says so.

<br>

## Repository layout

```
game/          the TENTH app (Godot 4): screens and 3D view
f1sim/         simulation core, server, learning environment and training (Python, PyTorch)
library/       courses, cars, sensor parts, drivers and rules (YAML)
packaging/     build and install scripts for the app
f1sim_ros/     ROS 2 bridge for the simulator
docs/          documentation
```

<br>

## About

TENTH is built by a team that races in RoboRacer events, to prepare its cars before they reach the track.
