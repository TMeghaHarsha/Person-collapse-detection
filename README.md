# Person Fall Detection

Run the already-trained fall detector on a video. **You do not need to train the models.** The required weights are included in `code/models/`.

## 1. Download and add a video

Download this project as a ZIP and extract it. Put your video in the extracted `person_fall_detection/input_videos/` folder; for example: `input_videos/my_video.mp4`.

## 2. Install dependencies once

Open PowerShell in the extracted `person_fall_detection/` project folder. Use 64-bit Python 3.11:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r code/requirements.txt
```

For an NVIDIA GPU, use this PyTorch install command instead of the CPU command above:

```powershell
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

## 3. Run it

Keep PowerShell in the project folder. Replace `my_video.mp4` with the exact filename you put in `input_videos/`. Run this single line:

```powershell
python code/infer.py --source ../input_videos/my_video.mp4 --config config.yaml --output-dir ../runs/my_video --device cpu --no-display
```

For GPU inference, change `--device cpu` to `--device cuda:0`. The command uses the trained pose model `code/models/yolo11n-pose.pt` and trained motion classifier `code/models/gru_motion_best.pt` through the paths in `code/config.yaml`. Relative paths are resolved from `code/`, so `../input_videos/` and `../runs/` refer to the folders beside it.

## 4. Find the results

The run creates `runs/my_video/` with:

- `predictions.jsonl` — frame-by-frame fall predictions.
- `alarms.jsonl` — alarms raised by the temporal filter.
- `run_summary.json` — completion status, frame counts, runtime, and errors.

`past_runs/` contains results from three earlier example videos. Those examples include 49 alarms on a non-fall fire/smoke clip, so false positives still need substantial work; this is a research prototype, not a dependable real-world alarm system.

## Folders

- `code/` — inference code, config, dependencies, and trained weights.
- `input_videos/` — copy your video here.
- `runs/` — output from your new runs.
- `past_runs/` — saved earlier results.

Check [Ultralytics' license guidance](https://www.ultralytics.com/license) before publishing or redistributing the project.
