# Kamera-Demo mit LiquidAI/LFM3-VL-2B

PySide6 zeigt links einen OpenCV-Kamerastream und rechts Aufgabe und VLM-Antwort.
Ein zusätzlicher Bildausschnitt zeigt das tatsächlich analysierte Einzelbild.
Kamera, Modellladen und Inferenz laufen in separaten Threads.

## Starten

Empfohlen: Python 3.12. Im Ordner `088_vlm_app`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

Windows: virtuelle Umgebung mit `.venv\Scripts\activate` aktivieren.
Bei NVIDIA muss die Torch-/Torchvision-Installation zur CUDA-Unterstützung passen.
Die Anwendung verwendet CUDA automatisch, andernfalls CPU mit Float32.
Mit `python main.py --device cpu` lässt sich CPU-Verarbeitung explizit wählen.

1. Kamera in der ComboBox auswählen und **Kamera starten** anklicken.
2. **VLM laden / herunterladen** anklicken. Der erste Download benötigt Internet,
   mehrere GB Plattenplatz und etwas Geduld; Fortschritt erscheint auch im Terminal.
3. Aufgabe bearbeiten, Standard: `Describe the image`.
4. Den gewünschten **Modus** in der ComboBox wählen:
   - **1 · Manuell (per Knopfdruck)**: Standard beim Start. Jeder Klick auf
     **Jetzt analysieren** analysiert genau das zu diesem Zeitpunkt aktuelle Bild.
   - **2 · Fortlaufend (ohne Pause)**: Sobald Kamera und Modell bereit sind, startet
     die erste Analyse. Direkt nach jeder fertigen Antwort wird das dann aktuelle
     Kamerabild mit der aktuellen Aufgabe für die nächste Analyse übernommen.

Es gibt keine zusätzliche Zeitpause und keine Warteschlange alter Bilder. Es läuft
immer nur eine Analyse gleichzeitig. Ist nach einer sehr schnellen Analyse noch
kein neuer Kameraframe vorhanden, wartet die App auf den nächsten Frame.
Der Knopf **Jetzt analysieren** ist nur im manuellen Modus verfügbar.
Beim Wechsel von fortlaufend zu manuell darf die laufende Analyse fertig werden;
danach starten weitere Analysen erst wieder per Knopfdruck.

Die Antwort nennt Aufnahmezeit, Kamera und die verwendete Aufgabe. Änderungen an der
Aufgabe gelten für die nächste Anfrage. Bei Analysefehlern wechselt die App zurück
in den manuellen Modus. Beim Schließen wird die Generierung kooperativ abgebrochen.

## Vorhandenen Download aus Notebook 087 verwenden

Den dort in `download_info.json` gespeicherten `local_path` einsetzen:

```bash
python main.py --model-path "/absoluter/pfad/zum/snapshots/commit-ordner"
```

Dann greift der Modellloader nur auf lokale Dateien zu. Der Ordner muss vollständig
sein, einschließlich Gewichten, Prozessor-, Tokenizer- und Python-Dateien. Die App
lädt sonst in `088_vlm_app/.cache/huggingface`. `--revision COMMIT_ID` pinnt den
Online-Download; die tatsächlich aufgelöste Commit-ID erscheint nach dem Laden.
Kamerabilder und Aufgaben werden lokal verarbeitet und von der App nicht gespeichert
oder an eine Inferenz-API gesendet.

## Aufbau

| Datei | Aufgabe |
| --- | --- |
| `main.py` | Start, CLI-Optionen, QApplication |
| `ui.py` | Widgets, Bildanzeige, zeitlicher Ablauf, Benutzeraktionen |
| `camera.py` | Gerätesuche und OpenCV-Aufnahme, ein threadsicherer Framepuffer |
| `vlm.py` | Synchrones VLM-Backend ohne Qt, Bildvorbereitung und Generierung |
| `workers.py` | Qt-Worker als Adapter zwischen Oberfläche und VLM-Backend |
| `config.py` | Gemeinsame Konfiguration |

Die GUI fragt den neuesten Kameraframe mit etwa 30 Hz ab. Die Kamera sendet nicht
für jeden Frame ein Qt-Signal, damit bei langsamer Verarbeitung kein Frame-Rückstau
im GUI-Eventloop entsteht. Das VLM bekommt ein eigenes PIL-RGB-Bild. Nur das
VLM-Eingabebild wird auf maximal 640 Pixel Kantenlänge verkleinert. Thinking ist für
die kurze Demo deaktiviert, die Ausgabe ist auf 256 neue Tokens begrenzt. Diese
Werte stehen in `config.py` bzw. `vlm.py`.

Zum Beenden bleibt die Oberfläche aktiv, bis alle Worker fertig sind; Threads werden
nicht gewaltsam beendet. Ein laufender Download, das initiale Laden oder ein
blockierender Kamera-Treiberaufruf kann das Schließen verzögern. Der Abbruch der
Generierung wird zwischen Modellschritten geprüft.

## Ressourcen und Kameras

Rund 3,84 GB für 16-Bit-Gewichte, zusätzlicher Speicher für Bildtokens, Aktivierungen
und KV-Cache. Als Planungsgröße für dieses Beispiel etwa 6–8 GB freier VRAM; auf CPU
liegen die Gewichte in Float32 bereits bei etwa 7,68 GB, daher eher 12–16 GB freien
RAM einplanen. Das sind Schätzungen, keine garantierten Mindestwerte. Weniger Tokens
oder kleinere Bilder können Laufzeit und Zusatzspeicher reduzieren. Bei sehr wenig
Speicher wäre eine quantisierte GGUF-Laufzeit eine separate Alternative; diese Demo
verwendet exakt das Transformers-Modell `LiquidAI/LFM3-VL-2B` aus Notebook 087.

Unter Linux listet die App `/dev/video*` samt Gerätenamen auf. Manche Kameras
stellen zusätzliche Metadaten-Geräte bereit, die kein Bild liefern; dann einen
anderen Eintrag wählen. Nach An-/Abstecken die Kamera stoppen und **Kameras suchen**
verwenden. Unter Windows/macOS werden OpenCV-Indizes 0 bis 5 im Hintergrund geprüft;
die Suche kann kurz dauern und eine Kameraberechtigung auslösen. Der Suchbereich
steht in `CameraScan.run`. Kamerawechsel während des Streams stoppt den bisherigen
Stream und startet den gewählten. Ein fehlgeschlagenes Öffnen wird angezeigt.

`opencv-python-headless` ist absichtlich gewählt: Qt übernimmt die Anzeige, OpenCV
benötigt keine eigene GUI und keine konkurrierenden Qt-Plattformplugins. In einer
frischen Umgebung nur diese eine OpenCV-Variante installieren. Bei Qt-Startproblemen
unter Linux können je nach Desktop XCB-/Wayland-Systembibliotheken fehlen. Bei
Kamera-Problemen Zugriffsrechte, Betriebssystemberechtigung und andere Anwendungen,
die die Kamera belegen, prüfen.

Der Checkpoint benötigt `trust_remote_code=True`, führt also dessen Python-Code aus.
Lizenz und Code: [Modellrepository](https://huggingface.co/LiquidAI/LFM3-VL-2B).
Die Implementierung orientiert sich am [offiziellen Quickstart](https://docs.liquid.ai/lfm/models/lfm3-vl-2b)
und der [Thinking-Steuerung](https://docs.liquid.ai/lfm/key-concepts/thinking),
Stand 08.12.2026. VLM-Antworten können unzutreffend sein.

## Tests ohne Modell und Hardware

```bash
python -m pip install pytest
QT_QPA_PLATFORM=offscreen python -m pytest -q tests
```

Die Tests verwenden eine simulierte OpenCV-Kamera und ein kleines Fake-VLM, um
RGB-Übergabe, GUI-Antwort, beide Modi ohne parallele Aufträge, Fehlerbehandlung und
Beenden während einer Analyse zu prüfen. Sie laden keine Modellgewichte herunter.
Ein Test mit echter Kamera und echter Modellinferenz ist zusätzlich auf dem
Zielrechner erforderlich.

Bei der Erstellung geprüft: neun bestandene Integrationstests mit echten Qt-Threads
(PySide6 6.12.1, OpenCV 4.14.0), Python-Syntax, CLI-Hilfe und visuelle Prüfung des
Offscreen-Fensters. Echte Kamerahardware und die vollständige LFM3-Modellinferenz
wurden hier nicht ausgeführt.
