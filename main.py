"""Persian ASR Desktop - entry point."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _bundle_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    return ROOT


def main() -> int:
    process_root = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else ROOT
    # Make sure bundled ffmpeg (tools/ffmpeg) is discoverable.
    for base in (process_root, _bundle_root()):
        bundled_ffmpeg = base / "tools" / "ffmpeg"
        if bundled_ffmpeg.exists():
            os.environ["PATH"] = str(bundled_ffmpeg) + os.pathsep + os.environ.get("PATH", "")
            break

    # Packaged build: the same executable runs the isolated worker process.
    if "--worker" in sys.argv:
        from app.core.worker import main as worker_main

        sys.argv = ["worker"] + [a for a in sys.argv[1:] if a != "--worker"]
        return worker_main()

    from app.core.logbus import get_logger, setup_logging

    setup_logging()
    log = get_logger("main")

    try:
        from PySide6.QtWidgets import QApplication
    except Exception as exc:  # noqa: BLE001
        print("PySide6 نصب نیست. ابتدا requirements/base.txt را نصب کنید:", exc, file=sys.stderr)
        return 1

    from app.gui.main_window import MainWindow
    from app.gui.theme import apply_app_style

    app = QApplication(sys.argv)
    app.setApplicationName("PersianASR")
    app.setOrganizationName("PersianASR")
    apply_app_style(app)

    log.info("application starting")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
