"""Start: python main.py"""

import sys

import torch
from PySide6.QtWidgets import QApplication

from ui import DemoWindow


def main():
    # Kleine CNNs sind mit wenigen CPU-Threads oft schneller als mit sehr vielen.
    torch.set_num_threads(4)
    app = QApplication(sys.argv)
    window = DemoWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
