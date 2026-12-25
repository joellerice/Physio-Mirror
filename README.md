# Gary's Physio Mirror

My school capstone project compares webcam poses with a reference physical therapy exercise video using MediaPipe and OpenCV. It displays joint angle comparisons and feedback. The scores are a programming demonstration, not medical advice or a clinical assessment.

The reference video is not included in this repository. Before running the app, supply a video you have permission to use, name it `PT_SidewaysLie.mp4`, and put it beside `requirements.txt`. A separate demo video will accompany my portfolio whose reference video is from my Physical Therapy clinic.

Use 64-bit Python 3.11. Open PowerShell in this folder, then run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe Frontend\main.py
```

After setup, open PowerShell in the project folder and run:

```powershell
.\.venv\Scripts\python.exe Frontend\main.py
```

The `.venv` folder and Python caches are excluded from GitHub. The setup commands install the dependencies on your own computer.

Keep `PT_SidewaysLie.mp4` in this folder beside `requirements.txt`. Backend and video paths are resolved relative to the source files, so the project can be moved without changing them. The standalone `pose_landmarker_full.task` is not used by the current implementation.

When moving to another computer, recreate `.venv` instead of copying it. In VS Code select this project's `.venv\Scripts\python.exe` interpreter. The webcam uses camera index 0 in `Frontend/main.py`; change it if another camera is needed. Press Space to start and Escape on the comparison screen to exit.
