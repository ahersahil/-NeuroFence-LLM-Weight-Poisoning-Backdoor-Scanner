"""One-command launcher for NeuroFence CLI demos and desktop UI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _launch_gui(*, model_path: str | None = None, npz_path: str | None = None) -> int:
    """Launch the PyQt6 dark forensic desktop application."""
    from PyQt6.QtWidgets import QApplication

    from app.main_window import NeuroFenceMainWindow

    qt_app = QApplication(sys.argv)
    window = NeuroFenceMainWindow()
    if model_path:
        window.intake_view.load_model_path(model_path, run_sandbox_probe=False)
        window.fuzzer_view.set_model_path(model_path)
    if npz_path:
        window.load_baseline_npz(npz_path)
    window.show()
    return qt_app.exec()


def main() -> int:
    """Parse CLI arguments and launch the requested NeuroFence mode."""
    parser = argparse.ArgumentParser(description="NeuroFence offline LLM forensic workbench")
    parser.add_argument(
        "--demo-week1",
        action="store_true",
        help="Run the Week 1 offline sandbox + hooks verification demo.",
    )
    parser.add_argument(
        "--demo-week2",
        action="store_true",
        help="Run the Week 2 streaming fuzzer + Welford .npz baseline + UI audit demo.",
    )
    parser.add_argument(
        "--demo-week3",
        action="store_true",
        help="Run the Week 3 harmless Pineapple backdoor injection + anomaly detection demo.",
    )
    parser.add_argument(
        "--demo-week4",
        action="store_true",
        help="Run the Week 4 end-to-end forensic scan, PDF report, and UI workflow demo.",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Launch the PyQt6 desktop UI (default when no demo flag is passed).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional path to a local .safetensors model directory or file.",
    )
    parser.add_argument(
        "--baseline",
        type=str,
        default=None,
        help="Optional path to an existing baseline .npz archive to open in the UI.",
    )
    args = parser.parse_args()

    if args.demo_week1:
        from demos.demo_week1 import run_demo

        return run_demo(model_path=args.model)

    if args.demo_week2:
        from demos.demo_week2 import run_demo

        return run_demo(model_path=args.model)

    if args.demo_week3:
        from demos.demo_week3 import run_demo

        return run_demo()

    if args.demo_week4:
        from demos.demo_week4 import run_demo

        return run_demo()

    return _launch_gui(model_path=args.model, npz_path=args.baseline)


if __name__ == "__main__":
    raise SystemExit(main())
