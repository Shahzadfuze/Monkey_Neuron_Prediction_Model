# Monkey_Neuron_Prediction_Model

Final project for Graduate Probability. Using about 300 neurons recorded from a monkey's motor cortex, it compares three decoders that predict cursor **position, velocity and acceleration**:

| Decoder | Idea |
|---|---|
| Linear regression | Spikes in the current 16 ms bin → kinematics |
| Wiener filter | Regression on the last *L* = 10 bins (160 ms) of spikes |
| Kalman filter | A linear-Gaussian state-space model: physics predicts, spikes correct |

The results are checked against the published reference numbers from Makin et al. (2018).

## Results (session `indy_20160407_02`, test r²)

| Decoder | posx | posy | velx | vely |
|---|---|---|---|---|
| Regression | 0.071 | 0.103 | 0.199 | 0.246 |
| Wiener (L = 10) | 0.260 | 0.370 | 0.454 | 0.575 |
| **Kalman** | **0.670** | **0.731** | 0.474 | 0.525 |
| UKF (reference only) | 0.736 | 0.804 | 0.633 | 0.696 |

![Decoder comparison against the reference](docs/figures/decoder_comparison.png)

The Kalman filter wins on position because neurons mainly encode *velocity*, and its state-transition model integrates velocity into position. A synthetic test with velocity-only neurons confirms this. See [docs/WRITEUP.md](docs/WRITEUP.md) for the full explanation, the 10 stress tests and the known pitfalls.

![Predicted vs. true kinematics](docs/figures/predicted_vs_true.png)

*Predicted vs. true cursor kinematics on 15 s of test data. Regression (blue) is jittery, Wiener (green) is smoother, and Kalman (orange) tracks position best.*

## Repository layout

```
├── notebooks/
│   ├── 01_data_exploration.ipynb   # loading the .mat files, tuning analysis, first decoders
│   └── 02_decoders.ipynb           # main project: regression, Wiener, Kalman, stress tests
├── data/
│   ├── refh_results.csv            # reference r² values (Makin et al. 2018)
│   └── *.mat                       # raw recordings: download separately (see below)
├── docs/
│   ├── WRITEUP.md                  # detailed writeup of methods and findings
│   └── figures/                    # plots exported from the notebooks
├── requirements.txt
└── LICENSE
```

## Getting the data

The recordings come from the public dataset by O'Doherty, Cardoso, Makin & Sabes, *Nonhuman Primate Reaching with Multichannel Sensorimotor Cortex Electrophysiology* (Zenodo, [doi:10.5281/zenodo.583331](https://doi.org/10.5281/zenodo.583331)). They are too large for GitHub. Download these two sessions and put them in `data/`:

- `indy_20160407_02.mat` (~420 MB)
- `indy_20161027_03.mat` (~130 MB)

## Running

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab notebooks/02_decoders.ipynb
```

Note: the Wiener-filter lag sweep builds large design matrices (about 1.3 GB at L = 10 and 3.9 GB at L = 30), so expect it to be the slowest cell.


## Future Improvements 

- I would like to come back and add a ridge regression and find a good enough alpha to see if I can get it as good enough as the linear Kalman Filter
- Do a unscented Kalman Filter 

## References

- O'Doherty, J. E., Cardoso, M. M. B., Makin, J. G., & Sabes, P. N. (2020). Nonhuman primate reaching with multichannel sensorimotor cortex electrophysiology. Zenodo. doi:10.5281/zenodo.583331
- Makin, J. G., O'Doherty, J. E., Cardoso, M. M. B., & Sabes, P. N. (2018). Superior arm-movement decoding from cortex with a new, unsupervised-learning algorithm. *Journal of Neural Engineering*, 15(2).
- Wu, W., et al. (2003). Neural decoding of cursor motion using a Kalman filter. *NeurIPS*.

## License

Code is released under the [MIT License](LICENSE). The recordings in `data/` belong to their original authors; see the dataset for its terms.


