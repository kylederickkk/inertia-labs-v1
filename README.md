# Inertia Labs: Perception-to-Action Robotics Pipeline

This project implements a complete perception -> decision -> action loop in simulation using PyBullet.

## What It Does

The robot:
1. Detects a high-signal colored object from camera frames.
2. Converts detection into directional behavior (left/right/forward steering).
3. Runs a state machine (`DETECT`, `APPROACH`, `ALIGN`, `INTERACT`, `STOP`).
4. Interacts with the object by pushing it after alignment.
5. Shows debug overlays (bbox, centroid, state, action, offsets) in real time.

## Project Structure

- `main.py`: Entrypoint for the demo.
- `control.py`: State machine and control logic.
- `detection.py`: Color segmentation and detection helpers.
- `requirements.txt`: Python dependencies.
- `index.html`: Simple project webpage for presentation.

## Setup

```powershell
cd "C:\Users\prasa\Desktop\Projects\Inertia Labs"
python -m venv inertia-labs
.\inertia-labs\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

```powershell
& "c:/Users/prasa/Desktop/Projects/Inertia Labs/inertia-labs/Scripts/python.exe" "c:/Users/prasa/Desktop/Projects/Inertia Labs/main.py"
```

## Notes

- The simulation now handles PyBullet disconnections safely and exits without crashing.
- `ffmpeg` is optional but required if you want MP4 logging from PyBullet.
  - Install `ffmpeg` and add it to `PATH` to generate `robot_vision_demo.mp4` reliably.

## Demo Checklist

- Ensure the object is visibly colored (green/red cube is preconfigured).
- Run the simulation and record your screen if MP4 logging is unavailable.
- Capture a short clip showing state transitions and interaction.
