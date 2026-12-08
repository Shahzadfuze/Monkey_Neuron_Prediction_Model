# Writeup: decoding cursor movement from neurons

This explains what the code in `notebooks/02_decoders.ipynb` does and why, what the stress tests showed, and where the code can go wrong.

---

## 1. The problem

A monkey moves a cursor while about 300 neurons in its motor cortex are recorded. For each neuron we only know **when it fired** (spike times). We want to predict the cursor's **position, velocity and acceleration** from that activity.

Two facts shape everything below:
- **Spikes are random.** A neuron that "likes" rightward movement only becomes *more likely* to fire. In one 16 ms bin the average neuron fires only **0.14 times**: 88% of bins are empty and only about 1% hold 2 or more spikes. A single bin is a very noisy snapshot.
- **Neurons encode velocity more than position.** The exploration notebook (`notebooks/01_data_exploration.ipynb`) found this: 130 neurons were velocity-tuned against 33 position-tuned. A neuron says "moving right", not "the cursor is at x = 50".

---

## 2. Turning spikes into a table

1. **Binning:** cut time into 16 ms bins and count each neuron's spikes per bin. This gives `X` with shape (51,111 bins × 315 neurons).
2. **Targets:** interpolate the cursor position to each bin's centre. Velocity is the derivative of position, and acceleration is the derivative of velocity. This gives `Y` with shape (51,111 × 6).
3. **Bins start at `t[0]` = 65 s**, when the recording starts. Starting at 0 instead would create ~4,000 bins with no real cursor data.
4. **Train/test split:** fit on the first **320 seconds** (20,000 bins) and score on the remaining 31,111.
   - How we know it's seconds: in `data/refh_results.csv`, `num_training_samples` is 320 for *every* bin width, while the test count halves each time the bin doubles.
5. **Score:** r² = 1 − (prediction error / variance of the truth).
   - 1 is perfect.
   - 0 is no better than always guessing the average.
   - **Negative is worse than guessing the average.**

![Spike raster and cursor position](figures/raster_and_cursor.png)

*Figure 1. Ten seconds of binned spikes from all 315 neurons (top) and the cursor position (bottom). Bursts of population activity line up with cursor movements.*

---

## 3. The three decoders

![Predicted vs. true kinematics](figures/predicted_vs_true.png)

*Figure 2. 15 s of the test set: true kinematics (black) against regression (blue), Wiener (green) and Kalman (orange).*

### Linear regression: "what does this one bin of spikes say?"
`pos[t] = b0 + Σ bᵢ · spikesᵢ[t]`

It fits one weight per neuron and uses only the current 16 ms bin. That's too little evidence, so predictions are very jittery (the blue line in Figure 2). Position r² is about 0.1.

### Wiener filter: "what do the last 160 ms of spikes say?"
It's the same regression, except each neuron contributes its last L = 10 bins, giving 315 × 10 = 3,150 features.

- Averaging over more bins reduces the noise.
- The window also captures the delay between neural activity and movement.

Position r² goes up about 3.6× (posx 0.071 → 0.260, posy 0.103 → 0.370), and it is the best decoder for `vely`. It is still fundamentally a lookup from recent spikes to output, with no memory of where the cursor was.

**Why L = 10.** The notebook sweeps L = 1 to 30 and prints train and test r²:
- Position peaks at L = 20 (posx 0.281), barely above L = 10.
- Velocity peaks at L = 10 and gets worse at L = 20.
- Every signal is worse at L = 30 (posx 0.194).
- It overfits at every L: at L = 20, posx is 0.753 on training data but 0.281 on test data.

L = 10 is the best compromise, with half the weights of L = 20.

### Kalman filter: "physics guesses, neurons correct"
It keeps a running estimate of the hidden **state** `[px, py, vx, vy, ax, ay]` and uses two models:

| Model | Equation | Plain English | Fitted from |
|---|---|---|---|
| **Physics** | `x[t] = F·x[t-1] + noise(Q)` | "New position = old position + velocity × dt" | Kinematics only |
| **Neurons** | `spikes[t] = H·x[t] + noise(R)` | "Each neuron fires more when moving in its preferred direction" | Kinematics + spikes |

The notation follows the class notes and kalmanfilter.net: **Q** is the physics (process) noise and **R** the neural (measurement) noise. Wu 2003 calls these W and Q, which is easy to mix up.

Each bin it:
1. **Predicts** with physics: where the cursor should be now, and how uncertain that guess is (P grows).
2. **Corrects** with the spikes: compares the spikes it actually saw with the spikes it expected (`H · prediction`). It nudges the state by **K × that difference**.
   - **K, the Kalman gain,** is the confidence knob.
   - If the neural model is noisy (R large), K is small and the filter trusts physics.
   - If physics is uncertain, K is larger and the filter trusts the neurons.

**Why it wins on position (0.67 / 0.73):** the neurons mostly tell it about *velocity*, and matrix F **integrates velocity into position**. You can see this in the fitted F: its top rows read "posx ≈ posx + 0.016 × velx". 0.016 s is exactly one bin, so the filter has learned basic physics from the data. Regression and Wiener never get that physics. Stress test T4 below proves it.

**Implementation note:** the notebook uses the textbook update with the numerically stable *Joseph form* for P. It solves a 315×315 system every bin, which takes a few seconds over the test set. An equivalent *information form* only inverts 6×6 matrices; test T3 confirms the two agree to 1e-11. The gain settles to a steady value within about 50 bins (< 1 s).

![Kalman gain over the first test bins](figures/kalman_gain.png)

*Figure 3. Norm of the Kalman gain over the first 300 test bins.*

---

## 4. Results (session `indy_20160407_02`, test r²)

| Decoder | posx | posy | velx | vely |
|---|---|---|---|---|
| Regression (ours / reference) | 0.071 / 0.073 | 0.103 / 0.105 | 0.199 / 0.199 | 0.246 / 0.246 |
| Wiener, L = 10 | 0.260 | 0.370 | 0.454 | 0.575 |
| Kalman (ours / reference) | 0.670 / 0.659 | 0.731 / 0.724 | 0.474 / 0.472 | 0.525 / 0.523 |
| UKF (reference only) | 0.736 | 0.804 | 0.633 | 0.696 |

![Decoder comparison against the reference](figures/decoder_comparison.png)

*Figure 4. Test r² for each decoder; hatched bars are the reference values from `data/refh_results.csv`.*

On session 2 (`indy_20161027_03`), **posx is negative** for every linear decoder, in both our results and the reference's (regression −0.35 vs. −0.33; Kalman −0.14 vs. −0.35).

**The cause is a recording artifact.** For the first 24 s of the session the cursor is parked off the workspace at (−181, −41) mm, not reaching. All of it falls inside the training window, so the decoders learn "near-silent activity = far left", a place the cursor never visits again.

Dropping those 24 s from training only (test set unchanged):

| Session 2, test r² | posx | posy |
|---|---|---|
| Regression, as given / cleaned | −0.35 / **+0.05** | 0.04 / 0.10 |
| Kalman, as given / cleaned | −0.14 / **+0.39** | 0.25 / **0.44** |

Velocity barely changes. Drift or a narrower test range might look like the explanation, but the narrower range is itself a side effect of the same artifact: without the parked 24 s, the training SD is 33 mm, the same as the test period.

---

## 5. Stress tests and what they showed

| # | Test | Result | Meaning |
|---|---|---|---|
| T1 | Our `r2` against sklearn's `r2_score` | Identical | Metric is correct |
| T2 | Does the Wiener lag matrix only look backwards? | Row t = [x(t), x(t−1), x(t−2)] ✔ | No future leakage |
| T3 | Kalman information form against the textbook form | Max difference 9e-12 | The shortcut is exact |
| T4 | **Synthetic neurons tuned only to velocity** (known answer) | Regression/Wiener posx ≈ **0.0**, Kalman posx **0.70** (posy 0.70); velocity 0.60–0.85 for all | Kalman's physics recovers position from velocity-only neurons. This is the core reason it wins. |
| T5 | Shuffle the test spikes / shift spikes by 80 s | r² drops to ≤ 0 everywhere | Scores come from real spike–movement alignment, not a bug or leak |
| T6 | Bin widths 32 / 64 / 128 ms against the reference | Regression and Kalman all within ~0.01–0.04 | The split and pipeline are right in general, not only at 16 ms |
| T7 | Training on 30 → 480 s | Kalman is already 0.59 with **30 s**. Wiener **overfits** below ~160 s (−0.23 at 80 s). | Kalman needs little data (few parameters); Wiener has 3,150 weights and needs lots |
| T8 | Ridge regularisation on Wiener | posy 0.370 → 0.426 at α = 1000 | Plain Wiener overfits a little; ridge is an easy win |
| T9 | Silent neuron / duplicated neuron | **Crashed** / neural-noise matrix near-singular (cond 5e16) | **Fixed**, see pitfall 1 |
| T10 | Kalman accuracy over the test period | posy r² by quarter: 0.73, 0.80, 0.78, **0.57** | Performance decays as the brain/recording drifts |

---

## 6. Pitfalls and limitations

1. **Singular neural-noise matrix R (fixed).** If a neuron never fires during training, or two neurons are near-copies, R can't be inverted. Before the fix this crashed the Kalman filter on short training windows and on session 2.
   - **Fix (in the notebook):** add a tiny constant to R's diagonal.
   - It changed results by ≤ 0.006 and makes those cases run normally.
   - We still also drop neurons that are silent during training.
2. **Non-stationarity.** Neurons drift over a session. A model fitted on the first 5 minutes slowly goes stale, which is why r² drops late in the test set (T10). Every decoder here assumes the relationship never changes.
3. **Wiener overfitting.** 3,150 weights from 20,000 samples. Train r² is always far above test r² (0.59 vs. 0.26 for posx at L = 10). With less training data or a longer L it gets worse on test data: at L = 30, posx falls to 0.194. Ridge regression helps (T8).
4. **Kalman assumes everything is linear and Gaussian.** Spike counts are really small non-negative integers (Poisson-like), and tuning isn't truly linear. That is what the UKF in the paper fixes, and why it scores higher.
5. **Kalman start-up.** The filter starts at the average state, so the first ~1 s of the test set is unreliable. It barely matters over 31,111 bins.
6. **Velocity and acceleration are computed, not measured.** They are numerical derivatives of position, which amplify noise, especially for acceleration. That partly explains why acceleration r² is near 0 for everything.
7. **Neuron count differs from the reference** (315 vs. 291). We don't know exactly which units they excluded. The numbers still match, so it doesn't seem to matter.
8. **Memory/speed.** The Wiener lag matrix is 51,111 × 315·L values: about 1.3 GB at L = 10 and 3.9 GB at L = 30 (float64). The L-sweep cell is the slowest part of the notebook. Larger L or smaller bins will get slow or run out of memory.
9. **Data artifacts.** Session 2 starts with 24 s of a parked cursor inside the training window, which alone makes posx negative (see section 4). Plot the raw kinematics before training.

---

## 7. Key questions in brief

- **Why does Kalman beat Wiener on position but not on velocity?** Neurons encode velocity, so a window of spikes is enough for velocity. Position needs that velocity accumulated over time, which only the Kalman physics model does.
- **Why is regression so bad?** In a 16 ms bin the average neuron fires 0.14 times (88% of bins are empty), so one bin is almost no evidence, and regression has no memory.
- **What's "KF_observed"?** Kalman trained with the true kinematics visible, which is what this project does, and the numbers match it. The CSV's other variants (`KF_static`, `KF_dynamic`, `rEFH`) are described in Makin et al. (2018) and are not reproduced here.
- **Why was session 2 negative?** The first 24 s are a parked cursor at x ≈ −181 mm inside the training window. Removing them takes Kalman posx from −0.14 to +0.39.
- **What are the next steps?** Ridge for Wiener, refitting periodically to handle drift, screening for artifacts, and a Poisson or unscented Kalman filter (the UKF reaches about 0.80).
