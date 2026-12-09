import numpy as np
from PySide6.QtWidgets import QApplication

from heartbeat.app import MainWindow
from heartbeat.signal import Estimate
from heartbeat.camera import CameraDevice


def test_two_panel_selection_and_camera_names(monkeypatch):
    device = CameraDevice('Test named camera', 7, 700, 'unique-camera-path')
    monkeypatch.setattr('heartbeat.app.list_cameras', lambda backend: [device])
    application = QApplication.instance() or QApplication([])
    window = MainWindow()
    try:
        assert window.traditional.currentText() == 'POS'
        assert window.neural_model.currentText() == 'RhythmMamba.pure'
        assert len(window.values) == len(window.curves) == 2
        assert window.camera.currentText() == 'Test named camera'
        assert window.camera.currentData() == device
        results = {method: Estimate(bpm=bpm, wave=np.ones(50)) for method, bpm in [('POS', 72), ('CHROM', 90), ('NN', 80)]}
        window.update_results(results)
        assert '72.0 BPM' in window.values['TRAD'].text()
        assert '80.0 BPM' in window.values['NN'].text()
        window.traditional.setCurrentText('CHROM')
        window.update_results(results)
        assert '90.0 BPM' in window.values['TRAD'].text()
        assert len(window.wave_plot.plotItem.legend.items) == 2
        window.set_running(True)
        assert not window.traditional.isEnabled() and not window.refresh_button.isEnabled()
    finally:
        window.close()
        application.processEvents()
