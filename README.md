# CEOTT: Constrained Equal-Opportunity Threshold Tuning

**A post-processing method for reducing group bias in a health-screening classifier.**

A single 0.5 decision threshold can treat groups very differently, even when the model separates classes about equally well for each of them. In this project, a logistic regression baseline caught 84.8% of positive cases among male patients but only 68.0% among female patients. CEOTT leaves the model unchanged and learns one threshold per group:

> Maximise balanced accuracy, subject to: fairness gap ≤ δ

Full report: [CEOTT_Report.pdf](CEOTT_Report.pdf)

## How it works

```mermaid
flowchart LR
    A["Train (50%)<br/>Fit logistic regression"] --> B["Calibration (20%)<br/>Search 80 × 80 threshold pairs"]
    B --> C["Validation (15%)<br/>Choose the maximum gap δ"]
    C --> D["Test (15%)<br/>Apply the two thresholds"]
```

1. Score the calibration records with the trained model.
2. Try every pair of female and male thresholds from 0.10 to 0.89 (6,400 pairs).
3. Reject any pair whose fairness gap is larger than δ.
4. Keep the remaining pair with the highest balanced accuracy.

The fairness gap can be any of three measures:

| Objective | Gap between groups |
|---|---|
| Demographic parity (DP) | Selection rate |
| Equal opportunity (EoP) | True positive rate |
| Equalized odds (EoD) | The larger of the true positive rate and false positive rate gaps |

`Sex` is not a model feature. It is used to learn the two thresholds and to choose which one applies to each record.

## Results

Test-set means over three random seeds, with δ = 0.05. Lower gaps are better.

| Method | Balanced accuracy | Recall | DP gap | EoP gap | EoD gap |
|---|---|---|---|---|---|
| Baseline logistic regression | 0.834 | 0.782 | 0.153 | 0.168 | 0.168 |
| **CEOTT** | **0.847** | **0.809** | **0.013** | 0.021 | **0.029** |
| Hardt et al. (equalized odds) | 0.837 | 0.778 | 0.021 | **0.015** | 0.035 |
| Kamiran & Calders (reweighting) | 0.834 | 0.782 | 0.146 | 0.162 | 0.162 |

- **Who benefits:** the true positive rate for female patients rose from 0.680 to 0.801, while the rate for male patients fell from 0.848 to 0.816.
- **The trade-off:** the false positive rate for female patients also rose, from 0.094 to 0.163.
- **The constraint was not active at δ = 0.05:** the most accurate threshold pair already met all three fairness limits, so the DP, EoP and EoD versions gave identical results. The gains here come from using separate thresholds per group. The constraint only changed the outcome for EoD at δ = 0.02.

## Dataset

The [Health Equity Benchmark (HEB)](https://www.kaggle.com/datasets/bogbuokiri/health-equity-benchmark) by B. Ogbuokiri is a synthetic dataset of 16,000 patient records, published under CC BY 4.0. The task is to predict possible heart failure, and the sensitive attribute is `Sex`.

## Reproducing the results

1. Download the HEB dataset from Kaggle.
2. Install the main libraries: `pip install scikit-learn fairlearn pandas matplotlib`
3. Run the project code with seeds 88, 89 and 90.

| Setting | Value |
|---|---|
| Split | 50 / 20 / 15 / 15, stratified by Sex × Outcome |
| Base model | `LogisticRegression(max_iter=1000)` |
| Scaling | `StandardScaler`, fit on training data only |
| `max_gap` (δ) | 0.05, chosen on validation data from 0.02, 0.05 and 0.10 |
| `min_bal_acc` | 0.60 |

## Limitations

- The data is synthetic. The results say nothing about real patients and must not be used for clinical decisions.
- Three seeds are limited evidence, and the difference between CEOTT and Hardt et al. was not tested for significance.
- The limit δ is enforced on calibration data, so the gap on new data can be larger.
- CEOTT handles one binary attribute. The search grows exponentially with the number of groups.
- Two label encoders (`Residence` and `Income_Group`) were fit before the data was split, which is a minor form of leakage.
- Using a different threshold for each sex raises legal and ethical questions that would need review before any real use.

## References

- M. Hardt, E. Price and N. Srebro, "Equality of opportunity in supervised learning," NeurIPS, 2016.
- F. Kamiran and T. Calders, "Data preprocessing techniques for classification without discrimination," Knowledge and Information Systems, 2012.
- S. Bird et al., "Fairlearn: A toolkit for assessing and improving fairness in AI," Microsoft Research, 2020.

## Citation

```bibtex
@misc{patel2026ceott,
  author = {Patel, Vraj Alpeshbhai},
  title  = {Bias Mitigation on the Health Equity Benchmark Dataset Using Constrained Equal-Opportunity Threshold Tuning},
  year   = {2026}
}
```

## Author

Vraj Alpeshbhai Patel, Brock University
