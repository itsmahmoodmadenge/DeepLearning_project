"""Energy / carbon tracking helpers built on CodeCarbon."""
import logging
import time

import keras
from codecarbon import OfflineEmissionsTracker

from config import COUNTRY_ISO, MEASURE_POWER_SECS, RESULTS_DIR

logging.getLogger("codecarbon").setLevel(logging.ERROR)


def make_tracker(project_name):
    """Offline tracker: no network calls, carbon intensity from the configured country."""
    return OfflineEmissionsTracker(
        project_name=project_name,
        country_iso_code=COUNTRY_ISO,
        measure_power_secs=MEASURE_POWER_SECS,
        output_dir=str(RESULTS_DIR),
        output_file="codecarbon_raw.csv",
        save_to_file=True,
        log_level="error",
    )


def emissions_to_dict(data):
    """Flatten a CodeCarbon EmissionsData object into plain numbers."""
    return {
        "duration_s": data.duration,
        "energy_kwh": data.energy_consumed,
        "cpu_energy_kwh": data.cpu_energy,
        "ram_energy_kwh": data.ram_energy,
        "gpu_energy_kwh": data.gpu_energy,
        "emissions_kg": data.emissions,
        "cpu_power_w": data.cpu_power,
        "ram_power_w": data.ram_power,
    }


class EpochEnergyCallback(keras.callbacks.Callback):
    """Measures energy and CO2 of every epoch with CodeCarbon tasks."""

    def __init__(self, tracker, run_name):
        super().__init__()
        self.tracker = tracker
        self.run_name = run_name
        self.rows = []

    def on_epoch_begin(self, epoch, logs=None):
        self._t0 = time.perf_counter()
        self.tracker.start_task(f"{self.run_name}_epoch{epoch + 1}")

    def on_epoch_end(self, epoch, logs=None):
        data = self.tracker.stop_task()
        row = {"run": self.run_name, "epoch": epoch + 1,
               "wall_s": time.perf_counter() - self._t0, **emissions_to_dict(data)}
        row.update({k: float(v) for k, v in (logs or {}).items()})
        self.rows.append(row)
        print(f"  epoch {epoch + 1}: val_acc={row.get('val_accuracy', 0):.4f} "
              f"energy={row['energy_kwh'] * 1000:.3f} Wh  CO2={row['emissions_kg'] * 1000:.3f} g")
