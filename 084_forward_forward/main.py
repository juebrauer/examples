"""Start: python main.py"""

import os
import sys

# Kleine Matrizen: ein BLAS-Thread hält die interaktive Demo reaktionsschnell.
# Vor dem ersten NumPy-Import setzen; nur dieser Starter setzt die Umgebung.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from PySide6.QtWidgets import QApplication

from ui import DemoWindow


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = DemoWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
