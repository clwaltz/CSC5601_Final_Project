# CSC 5601 Final Project: Group Distributionally Robust Optimization (Group DRO)

**Paper Investigated:** Sagawa, S., Koh, P. W., Hashimoto, T. B., & Liang, P. (2020). *Distributionally Robust Neural Networks for Group Shifts: On the Importance of Regularization for Worst-Case Generalization.* ICLR 2020 (arXiv:1911.08731v2).

## Repository Contents
- `group_dro_csc5601.ipynb` — Complete runnable notebook covering dataset construction, `SmallCNN`, `GroupDROLoss` (Algorithm 1 & Eq. 5), ERM/Upweighting/Group DRO experiments, hyperparameter sensitivity sweeps, and held-out test evaluation.
- `requirements.txt` — Python package dependencies.
- `final_test_results.csv` — Exported held-out test metrics for all evaluated models.
- `exp1_learning_curves.png` — Experiment 1 learning curves (standard vs. strong L2 regularization).
- `exp2_hyperparameter_sensitivity.png` — Experiment 2 validation sensitivity sweeps over L2 weight decay (`lambda`) and group adjustment (`C`).
- `final_test_comparison_and_q_dynamics.png` — Held-out test accuracy comparison and dynamic group weight `q(t)` trajectories.
- `CSC5601_GroupDRO_Presentation.pptx` — Final presentation slides (with backup slides).

## Dataset Source & Access
- **Source:** Public MNIST Handwritten Digits dataset (LeCun et al., 1998), automatically downloaded via `torchvision.datasets.MNIST(root="./data", download=True)` on the first run. No manual download or API keys are required.
- **Construction (Colored MNIST):** Binary classification (`y=0` for digits `0–4`, `y=1` for digits `5–9`) with a synthetic spurious color attribute (`a=0` Red, `a=1` Green), forming `m = 4` groups.
  - **Training set (`n = 6,000`):** Subsampled from official MNIST train with 97% color-label correlation (~2,910 per majority group, ~90 per minority group).
  - **Validation set (`n = 2,000`):** Disjoint subset of official MNIST train with 50/50 balanced groups for low-variance worst-group model selection (mirroring the Waterbirds setup in Appendix C.1 of Sagawa et al., 2020).
  - **Test set (`n = 10,000`):** Official MNIST test set with 50/50 balanced groups, held out strictly until final evaluation.
- **Leakage Prevention:** Channel-wise mean and standard deviation are computed exclusively on the training set and applied to validation and test splits.

## Setup & Reproduction Instructions
```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate       # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch and run all cells in the notebook
jupyter notebook group_dro_csc5601.ipynb
```

### Reproducibility & Runtime Notes
- **Random Seed:** Fixed globally (`SEED = 42`) across Python `random`, `numpy`, and `torch` (with deterministic cuDNN flags).
- **Training Budget:** Experiment 1 trains for `25` epochs to demonstrate both vanishing-loss memorization (`wd=1e-4`) and fast plateauing under strong L2 (`wd=0.1`). For local CPU tractability, Experiment 2 (17 grid-search runs across `lambda` and `C`) and final early-stopped models use `5` epochs, justified by Experiment 1 curves showing convergence by epoch 4–5 under strong L2 regularization.
- **Adapted Code Attribution:** The `GroupDROLoss` online exponentiated gradient ascent update and group-adjusted objective are implemented from scratch in PyTorch following Algorithm 1 (Section 5) and Equation 5 (Section 3.3) of Sagawa et al. (2020) and conceptually aligned with the authors' reference repository (`github.com/kohpangwei/group_DRO`).
