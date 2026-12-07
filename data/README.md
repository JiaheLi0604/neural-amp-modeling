# Data

This project uses the public dataset released by the authors of the original paper:

https://github.com/Alec-Wright/Automated-GuitarAmpModelling (folder `Data/`)

It contains recordings of two devices, each split into `train/`, `val/` and `test/`:

| File | Content |
|---|---|
| `ht1-input.wav`, `ht1-target.wav` | Clean DI guitar/bass and the Blackstar HT-1 amplifier output (high-gain channel) |
| `muff-input.wav`, `muff-target.wav` | Clean DI guitar/bass and the Electro-Harmonix Big Muff Pi output |

All files are 44.1 kHz, 16-bit, mono. Per device: about 340 s for training, 51 s for validation and 60 s for testing.

**You do not need to download anything by hand:** `code/01_lstm_baseline.ipynb` clones the repository above and reads `Data/` automatically in its first cell.

To get the files yourself:

```
git clone --depth 1 https://github.com/Alec-Wright/Automated-GuitarAmpModelling.git
```

The audio is not copied into this repository, to keep it small and to credit the original authors.
