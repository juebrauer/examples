"""Startpunkt: python main.py --help"""
import argparse
import os
import sys

from config import VlmConfig


def main():
    parser = argparse.ArgumentParser(description="Kamera-Demo mit LiquidAI/LFM3-VL-2B")
    parser.add_argument("--model-path", help="Lokaler HF-Modellordner, z. B. aus Notebook 087")
    parser.add_argument("--revision", default="main", help="Hugging-Face-Commit oder Branch")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda:0"], default="auto")
    args = parser.parse_args()

    # Nur eine Qt-Installation für Plattformplugins verwenden, auch mit fremdem OpenCV.
    os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
    from PySide6.QtWidgets import QApplication
    from ui import MainWindow

    app = QApplication(sys.argv[:1])
    app.setApplicationName("LFM3-VL Kamera-Demo")
    window = MainWindow(VlmConfig(
        model_path=args.model_path, revision=args.revision, device=args.device,
    ))
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
