# AGENTS.md

## State
- 專案所使用的程式語言為 Python。
- 使用 conda 管理 Python 套件，Conda 環境名稱為 `iem_python`。
- Repo contains Python teaching notebooks and scripts. There is no shared dependency manifest, linter, type checker, or test runner configured; inspect the target project before assuming one.
- Do not assume a framework or test runner. Check what was added before running commands.

## 語言
- 所有的回應都使用繁體中文。

## Working agreements
- Prefer `read` / `edit` tools for file ops over `shell` equivalents; reserve `shell` for actual execution.
- Commands run on Windows via PowerShell. Quote paths with spaces.
- Verify every change by executing it when feasible; do not claim unverified behavior.
- Only create files that are necessary; prefer editing existing files.
- Keep this file updated as the stack lands: record exact setup, run, lint, typecheck, and test commands plus any required ordering.

## Streamlit 人體骨架範例
- App: `mediapipe example/body_detect.py` (Streamlit + MediaPipe Tasks Pose Landmarker).
- Setup in PowerShell: `conda activate iem_python`, then if packages are missing run `python -m pip install streamlit mediapipe opencv-python pillow`.
- Run from the repository root after activating the environment: `streamlit run "mediapipe example/body_detect.py"`.
- First run requires internet access to download `pose_landmarker_lite.task` beside the app; subsequent runs reuse it.
- Syntax check: `python -m py_compile "mediapipe example/body_detect.py"`.
- Lint, typecheck, and automated tests: not configured for this repository; do not assume commands or a test runner.
