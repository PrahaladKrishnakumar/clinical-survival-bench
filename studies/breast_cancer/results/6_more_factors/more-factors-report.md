# Do more factors improve the predictions?

> **Note added later on 2026-12-28.** The article behind the cohort GSE19615 has an editorial expression of concern (December 2025). The planned run of option 5 without this cohort did not pass the main test: +0.013, 99% interval -0.011 to 0.038. Later checks, which were not planned, show that one random division of the data was the reason, not the cohort: the mean of 21 divisions is +0.030 (0.011 to 0.050). See [without_GSE19615](without_GSE19615). The text below was written before these runs and was not changed.

2026-12-28. Follow-up of the [80:20 benchmark](../3_split/split-80-20-report.md). The plan and its rules were written before the scores. No Kaggle competition data is used.

## 1. Answer

**Yes. All five options passed the main test, but only gene data gives a clear gain that also holds in new cohorts.**

| Option | Main test: change of the C-index (99% interval) | Size | Holds in a dataset that the model did not see? |
|---|---|---|---|
| 1. Eight shared factors (+ menopause, PR) | +0.005 (0.0003 to 0.010) | small | **Yes**, +0.006 (0.002 to 0.011) |
| 2. All factors, empty cells stay empty | +0.012 (0.004 to 0.021) | moderate | No, -0.003 (-0.009 to 0.005) |
| 3. Empty cells filled with estimates | +0.009 (0.003 to 0.015) | small | No, **worse**: -0.013 (-0.022 to -0.005) |
| 4. One model per dataset, then a blend | +0.013 (0.006 to 0.021) | moderate | Not tested (see section 6) |
| 5. Gene data added | +0.031 (0.012 to 0.051) | largest | **Yes**. This is the main test of option 5 |

- The gains of options 2 and 4 come mostly from METABRIC, which has the most extra factors, genes included.
- Option 5 predicts relapse better. On SCAN-B, where only death is known, the gain is not proved.

![Gain of each option](more_factors.png)

Points are mean differences. For options 1 to 4 the comparison is with six factors. For option 5 it is with the clinical factors only. Panel a: ten 80:20 splits. Panel b: the test dataset was not in the training data. The options use different patients and model sets, so compare their sizes with care.

## 2. Method

- **Patients:** the same 5,471 patients (Rotterdam 2,982, GBSG2 686, METABRIC 1,803) and the same ten 80:20 splits as before.
- **Label:** relapse or death within 3 years. **Main score:** C-index to 3 years inside each dataset.
- **Reference:** the combined model with six factors. I trained it again. It gave the same C-index as before for all 12 models and three datasets.
- **Models:** the same 12. Option 2 uses the 6 that accept empty cells. Option 5 uses Cox.
- **Rule:** an option helps only if its 99% interval is above 0, because there are five main tests. A gain below 0.01 is called small.

## 3. Option 1: eight shared factors

| Test part | Six factors | Eight factors | Difference (95% interval) |
|---|---|---|---|
| Rotterdam | 0.705 | 0.706 | +0.001 (-0.001 to 0.004) |
| GBSG2 | 0.692 | 0.698 | +0.006 (-0.002 to 0.014) |
| METABRIC | 0.681 | 0.689 | +0.008 (0.001 to 0.015) |
| Mean | | | **+0.005 (0.001 to 0.009)** |

All 12 models have a higher mean score. The result only just passes the 99% rule. This option needs no estimates and no new data.

## 4. Option 2: all factors, empty cells stay empty

| Test part | Six factors | All factors | Difference (95% interval) |
|---|---|---|---|
| Rotterdam | 0.706 | 0.709 | +0.003 (-0.002 to 0.008) |
| GBSG2 | 0.691 | 0.701 | +0.010 (-0.001 to 0.022) |
| METABRIC | 0.684 | 0.708 | **+0.024 (0.009 to 0.040)** |
| Mean | | | **+0.012 (0.006 to 0.019)** |

**Did the models only recognize the dataset from the empty cells?** No. Six factors plus the name of the dataset gave no gain (-0.0004, -0.002 to 0.001). All factors were better than that control by +0.013 (0.007 to 0.019).

**But the empty cells are a problem for a new hospital.** In a dataset that the model did not see, the gain went away, and the Brier score became worse for Rotterdam and METABRIC.

**Combined data gave no proved gain here:** all factors on combined data against all factors on own data only, +0.003 (-0.0004 to 0.007).

## 5. Option 3: empty cells filled with estimates

| Test part | Six factors | Filled | Difference (95% interval) |
|---|---|---|---|
| Rotterdam | 0.705 | 0.712 | **+0.007 (0.003 to 0.011)** |
| GBSG2 | 0.692 | 0.703 | +0.010 (0.0002 to 0.021) |
| METABRIC | 0.681 | 0.690 | +0.009 (-0.001 to 0.018) |
| Mean | | | **+0.009 (0.004 to 0.014)** |

**The estimates are poor.** I hid known values and estimated them:

| Factor | Hidden in | Result |
|---|---|---|
| Chemotherapy | Rotterdam | AUC 0.59; estimated 46%, true 19% |
| Chemotherapy | METABRIC | AUC 0.56; estimated 44%, true 21% |
| Size in mm | GBSG2 | correlation 0.04 |
| Size in mm | METABRIC | correlation 0.63 (0.08 inside the 20 to 50 mm group) |
| ER level | Rotterdam / GBSG2 | correlation 0.60 / 0.01 |
| PR level | Rotterdam / GBSG2 | correlation 0.53 / -0.06 |

Thus the gain comes from the measured values, not from the estimates. Against option 1, the extra gain is +0.004, and it is not proved by the 99% rule (-0.0005 to 0.008).

**Chemotherapy in GBSG2 is not unknown.** According to PubMed, the trial compared three with six cycles of CMF chemotherapy ([Schumacher 1994](https://doi.org/10.1200/JCO.1994.12.10.2086)). Its abstract describes 473 randomized patients. The dataset has 686 patients, and that the others also had CMF is my reading. The estimate gave 51% instead of 100%.

- Inside the same datasets, the true value "yes" and the estimate gave equal scores (difference +0.0004).
- In a new dataset, the estimate was harmful. For Rotterdam, the C-index went down by 0.047 with the estimate and by 0.009 with the true value.

I do not recommend this option.

## 6. Option 4: one model for each dataset, then a blend

| Test part | Six factors | Blend, equal weights | Own model only, all its factors |
|---|---|---|---|
| Rotterdam | 0.705 | 0.710 | 0.711 |
| GBSG2 | 0.692 | 0.705 | 0.695 |
| METABRIC | 0.681 | 0.704 | 0.705 |
| Mean change (95% interval) | | **+0.013 (0.008 to 0.019)** | +0.010 (0.002 to 0.019) |

- The blend helps the smallest dataset, GBSG2: +0.010 (0.002 to 0.018) against its own model. For Rotterdam and METABRIC there is no gain against the own model. The mean is +0.003 (-0.002 to 0.007), not proved.
- With a weight of 1/2 for the own model, the mean gain against six factors is +0.015 (0.009 to 0.021). This was not in the plan as a main test.
- This option needs own patients with outcomes, so there is no test on a new dataset.

## 7. Option 5: gene data

**Data.** METABRIC and seven public gene cohorts, 2,965 patients with 580 relapses or deaths in 3 years. The clinical factors are those that all eight cohorts have: age, positive nodes yes or no, size group, grade 3 and ER. Genes: 50 pathway scores and 15 genes of the 21-gene recurrence score.

**Main test: train on seven cohorts, test on the eighth.**

| Test cohort | Patients | Events | Clinical | Clinical + genes | Difference (95% interval) |
|---|---|---|---|---|---|
| METABRIC | 1,803 | 361 | 0.665 | 0.688 | **+0.023 (0.006 to 0.040)** |
| GSE4922 | 230 | 49 | 0.678 | 0.691 | +0.012 (-0.050 to 0.081) |
| GSE21653 | 238 | 44 | 0.616 | 0.707 | **+0.092 (0.047 to 0.138)** |
| GSE7390 | 196 | 38 | 0.637 | 0.694 | +0.057 (-0.022 to 0.138) |
| GSE42568 | 101 | 33 | 0.772 | 0.766 | -0.006 (-0.067 to 0.057) |
| GSE22219 | 191 | 24 | 0.735 | 0.840 | **+0.105 (0.033 to 0.189)** |
| GSE45255 | 91 | 17 | 0.723 | 0.744 | +0.021 (-0.051 to 0.092) |
| GSE19615 | 115 | 14 | 0.757 | 0.768 | +0.011 (-0.054 to 0.072) |
| Mean, weighted by events | 2,965 | 580 | 0.673 | 0.704 | **+0.031 (0.017 to 0.046)** |

**Second analyses**

| Question | Result (95% interval) |
|---|---|
| Do genes also help beside all eight clinical factors? (METABRIC, ten splits) | Yes: 0.694 to 0.722, +0.028 (0.013 to 0.043) |
| When genes are present, do the seven other cohorts help METABRIC? | No: +0.001 (-0.009 to 0.011) |
| Is one number sufficient (mean of five proliferation genes)? | It gives half of the gain: +0.016 (0.008 to 0.024) |
| All 3,798 genes as 200 components | +0.036 (0.025 to 0.047) |
| Genes only, without clinical factors | Equal to clinical: +0.003 (-0.023 to 0.029) |
| Relapse or death within 5 years | +0.026 (0.011 to 0.041) |
| SCAN-B, 2,938 patients not used in training, **death** within 3 years | Not proved: +0.013 (-0.015 to 0.042) |
| SCAN-B, death within 5 years | Not proved: -0.009 (-0.032 to 0.013) |

SCAN-B is a different question: death from any cause in 145 patients (3 years), with modern treatment. Genes only were worse than clinical factors there (-0.062). Thus this study does not show that the genes predict death.

## 8. Checks

- The reference gave the earlier scores again (differences 0.0000).
- Option 5, wrong genes: when each patient got the genes of a different patient, the mean gain in ten runs was between -0.008 and +0.002. The gain went away, as it must.
- The Cox code for option 5 gave the same coefficients as the package lifelines on simulated data.
- No patients in two gene cohorts: GSE6532 was removed because 25 of its patients are also in GSE4922. I found no pair of equal gene profiles between any two of the cohorts, METABRIC and SCAN-B included (highest correlation 0.77).
- One correction before the gene scores: the gene CD68 has no probe of its own in six cohorts, so 15 of the 16 genes are used.

## 9. Limits

- Even the best gain (+0.031) means approximately 3 more pairs of patients in 100 in the correct order. This is not sufficient for decisions about patients.
- Genes are measured in units of each cohort (mean 0, SD 1). These units use the genes of the test patients, but not their outcomes. One new patient alone cannot be scored; a group from the same laboratory is necessary.
- Two gene cohorts (GSE22219, GSE19615) record distant relapse only. Treatment is different between the cohorts and is not in the option 5 model.
- The seven cohorts are small. The results of single cohorts are uncertain.
- The Brier score improved with proof (99%) only for option 3. For options 1, 2 and 4 the predicted risks are not proved better. I did not calculate it for option 5.
- The intervals include the chance in the test patients, but only a part of the chance in the training patients.
- The second analyses have no correction for the number of tests.

## Files and data credit

The tables are in this folder. The code is in the folder above: see the [guide of the studies](../../README.md). For the sources and the credit, see [DATA.md](../../DATA.md).
