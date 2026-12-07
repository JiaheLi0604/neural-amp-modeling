# Neural Amp Modeling: Re-implementing Real-Time Black-Box Modelling with RNNs

STAT UN3108 Applied Deep Learning and AI, Columbia University, Fall 2026. Final project by Jiahe Li.

## 1. Introduction

This repository re-implements the paper **"Real-Time Black-Box Modelling with Recurrent Neural Networks"** by Alec Wright, Eero-Pekka Damskägg and Vesa Välimäki (DAFx-19, 2019).

The paper trains a small, single-layer LSTM to imitate real guitar equipment directly from recordings ("black-box" modelling): the clean guitar signal goes in, and the network predicts the device's output one audio sample at a time. Its main contribution is showing that this tiny recurrent network is accurate and cheap enough to run in real time as an audio plugin.

## 2. Live demo

A short blind listening test is included in `results/demo_audio/`: the same 8 seconds of guitar through the real Blackstar HT-1 amplifier (`ClipA_real_amp.wav`) and through our LSTM 96 model (`ClipB_LSTM.wav`). The `_cab` versions apply the same speaker-cabinet filter to both clips, since the dataset is recorded before the speaker. No setup is needed: play the files in any audio player.

## 3. Chosen result

We reproduce the paper's **Table 1** (Blackstar HT-1 tube amplifier) and **Table 2** (Electro-Harmonix Big Muff Pi fuzz pedal): the test error-to-signal ratio (ESR) of single-layer LSTMs of different hidden sizes. These tables carry the paper's central claim, that a small LSTM can model nonlinear audio devices accurately while staying fast enough for real time.

We also add one experiment of our own: an **ablation of the pre-emphasis filter** used in the paper's loss function.

## 4. GitHub contents

```
code/      01_lstm_baseline.ipynb: the full pipeline (data, model, training, evaluation, figures, ablation)
data/      README.md explaining how the dataset is obtained (downloaded automatically by the notebook)
results/   results_lstm.json / .csv     test ESR, parameters and speed for every model
           ablation_preemphasis.json    pre-emphasis ablation results
           figures/                     all plots used in the presentation
           models/                      trained model weights (PyTorch state_dicts)
           demo_audio/                  listening-test clips
poster/    presentation slides (PDF)
report/    two-page project report (PDF)
```

## 5. Re-implementation details

- **Model:** one LSTM layer (hidden size 32, 48, 64 or 96) followed by a linear layer, with a residual connection that adds the input sample to the output, so the network learns only the change the device makes. Written from scratch in PyTorch.
- **Data:** the authors' public recordings of the HT-1 (high-gain channel) and the Big Muff, 44.1 kHz mono: about 5.7 min for training, 51 s for validation and 60 s for testing per device (guitar and bass).
- **Loss and metric:** ESR, the energy of the error divided by the energy of the target, computed after a first-order pre-emphasis filter H(z) = 1 − 0.95z⁻¹, plus a DC term (0.75 · ESR + 0.25 · DC).
- **Training:** truncated backpropagation through time on 0.5 s segments (200-sample warm-up, a weight update every 1,000 samples), Adam with learning rate 0.005, batch size 50, learning-rate reduction on plateau, 150 epochs; the checkpoint with the lowest validation ESR is kept.
- **Differences from the paper:** far fewer training epochs (free Colab GPU), a single random seed and no hyperparameter search.

## 6. Reproduction steps

1. Open `code/01_lstm_baseline.ipynb` in Google Colab and select a GPU runtime (`Runtime → Change runtime type → T4 GPU`).
2. Run all cells. The notebook clones the dataset, trains every model, and writes results and figures to `MyDrive/neural-amp-modeling/results` (finished models are skipped if the run is interrupted and restarted).

Dependencies: Python 3, PyTorch, NumPy, SciPy, Matplotlib (all preinstalled on Colab). Compute: one T4 GPU, about 40–60 minutes for all ten models. Running locally without a GPU is possible but much slower.

## 7. Results and insights

| Test ESR (pre-emphasis) | HT-1 ours | HT-1 paper | Big Muff ours | Big Muff paper |
|---|---|---|---|---|
| LSTM 32 | 12.3% | – | 29.9% | 10% |
| LSTM 48 | 18.7% | – | 38.2% | 6.1% |
| LSTM 64 | 9.6% | 1.8% | 29.3% | 4.1% |
| LSTM 96 | 8.1% | 1.1% | 27.0% | – |

![Test ESR vs LSTM hidden size](results/figures/esr_vs_hidden.png)

- **Trend reproduced:** the fuzz pedal is about 3× harder to model than the tube amplifier, and larger LSTMs are generally more accurate.
- **Real time confirmed:** every model runs 5–13× faster than real time on a single CPU core.
- **Not reproduced exactly:** our ESR is 3–7× the paper's, and LSTM 48 is an outlier. Likely causes are much shorter training and a single random seed.
- **Error analysis:** the test file is bass for the first 30 s and guitar for the last 30 s. Errors concentrate in the bass section (Big Muff: 31–104% per 5 s window, against 4–30% on guitar), which also explains why test error is higher than validation error.
- **Pre-emphasis ablation (our extension):** without pre-emphasis, the HT-1 model's high-frequency (>3 kHz) error doubles from 5.0% to 10.0%, while its plain ESR improves from 4.6% to 3.0%. Pre-emphasis trades a little low-frequency accuracy for the high frequencies that human hearing is most sensitive to. On the Big Muff the difference is small (24.1% → 25.6%).

![Pre-emphasis ablation](results/figures/ablation_preemphasis.png)

## 8. Conclusion

A single-layer LSTM learns guitar amplifier distortion from a few minutes of audio and runs comfortably in real time. Harder, more nonlinear devices such as a fuzz pedal remain much more difficult, and low-frequency bass is the hardest input. The loss function shapes what the model learns: pre-emphasis directs it toward the frequencies that matter to listeners. Future work: longer training over several seeds, conditioning on the gain knob, recording our own multi-effects pedal (NUX MG-300) with a reamp cable, and a formal listening test.

## 9. References

1. A. Wright, E.-P. Damskägg and V. Välimäki, "Real-time black-box modelling with recurrent neural networks," in *Proc. 22nd Int. Conf. Digital Audio Effects (DAFx-19)*, Birmingham, UK, 2019.
2. A. Wright, E.-P. Damskägg, L. Juvela and V. Välimäki, "Real-time guitar amplifier emulation with deep learning," *Applied Sciences*, vol. 10, no. 3, p. 766, 2020.
3. Dataset and reference implementation: https://github.com/Alec-Wright/Automated-GuitarAmpModelling
4. PyTorch, NumPy, SciPy, Matplotlib, Google Colab.

## 10. Acknowledgements

Completed as the final project for STAT UN3108 Applied Deep Learning and AI at Columbia University. Thanks to the paper's authors for releasing their dataset and code. Coding was assisted by Claude (Anthropic).
