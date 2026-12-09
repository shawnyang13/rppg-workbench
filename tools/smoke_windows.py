"""Exercise the real Qt/MediaPipe/video path without requiring a webcam."""
import argparse
import json
import faulthandler
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from heartbeat.app import MainWindow


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("--seconds", type=int, default=22)
    parser.add_argument("--model", default="off")
    parser.add_argument("--research", action="store_true")
    parser.add_argument("--traditional", choices=['POS', 'CHROM'], default='POS')
    args = parser.parse_args()
    output = Path("artifacts")
    output.mkdir(exist_ok=True)
    faulthandler.dump_traceback_later(args.seconds + 30, repeat=False)
    app = QApplication([])
    window = MainWindow()
    window.source.setCurrentIndex(1)
    window.video_path = str(Path(args.video).resolve())
    window.neural_model.setCurrentText("关闭" if args.model == "off" else args.model)
    window.traditional.setCurrentText(args.traditional)
    window.research.setChecked(args.research)
    window.export_path = str(output / "smoke.csv")
    window.show()
    errors, results, statuses, neural_statuses = [], [], [], []
    window.start()
    window.worker.failed.connect(errors.append)
    window.worker.estimates_ready.connect(lambda r: results.append({k: {"bpm": v.bpm, "quality": v.quality, "reason": v.reason} for k, v in r.items()}) if r else None)
    window.worker.status.connect(statuses.append)
    window.worker.neural_status.connect(neural_statuses.append)
    window.worker.finished.connect(app.quit)

    def capture():
        window.grab().save(str(output / "windows-preview.png"))

    QTimer.singleShot(args.seconds * 1000 - 500, capture)
    QTimer.singleShot(args.seconds * 1000, window.stop)
    app.exec()
    faulthandler.cancel_dump_traceback_later()
    capture()
    summary = {"errors": errors, "windows": len(results), "last_results": results[-1] if results else None,
               "last_status": statuses[-1] if statuses else None,
               "neural_status": neural_statuses[-1] if neural_statuses else None,
               "neural_windows": sum('NN' in r for r in results)}
    (output / "smoke-result.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    if errors or (args.model != "off" and not summary["neural_windows"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
