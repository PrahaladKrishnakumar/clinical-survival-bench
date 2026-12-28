# Three public breast cancer datasets combined: Rotterdam, GBSG2 and METABRIC

Date: 2026-12-27. This is an independent study. It uses no Kaggle competition data.

## Result

1. **The three datasets can be combined.** The full METABRIC version on cBioPortal has lymph nodes, tumor size, grade and time to relapse. The combined table has 5,471 patients and 3,080 events (relapse or death).
2. **A simple model moves well between the datasets.** We trained it on two datasets and tested it on the third. The C-index was 0.689 (Rotterdam), 0.682 (GBSG2) and 0.669 (METABRIC). This is equal to a model that learned inside the test dataset.
3. **The order of risk moves well, but the risk level does not always.** The model predicted too little risk for GBSG2 (44% predicted, 51% observed at 5 years) and too much for METABRIC (36% predicted, 29% observed). A new dataset needs its own baseline risk.
4. **Most risk factors have similar effects in the three datasets.** Only age showed a difference after correction (p = 0.034).
5. **More complex models did not help.** Gradient boosting and random survival forest were not better than the Cox model.

The research question: *Does a relapse model from two datasets work in the third, and do the risk factors agree?* The plan was written before any score.

## The data

| | Rotterdam | GBSG2 | METABRIC | Total |
|---|---|---|---|---|
| Patients | 2,982 | 686 | 1,803 | 5,471 |
| Relapse or death | 1,670 | 299 | 1,111 | 3,080 |
| Median follow-up (years) | 9.1 | 4.5 | 16.0 | 10.1 |
| Alive without relapse at 5 years | 57% | 49% | 70% | 61% |
| Same, node-positive patients only | 44% | 49% | 63% | 51% |
| Median age | 54 | 53 | 62 | 57 |
| Cancer in the lymph nodes | 52% | 100% | 48% | 57% |
| Tumor larger than 50 mm | 10% | 8% | 5% | 8% |
| Grade 3 | 73% | 23% | 51% | 60% |
| Estrogen receptor positive | 76% | 72% | 77% | 76% |
| Hormone therapy | 11% | 36% | 62% | 31% |

![Relapse-free survival](fig1_survival.png)

Figure 1. Relapse-free survival (Kaplan-Meier, 95% confidence bands). (a) All patients. (b) Node-positive patients only. The curves stay different in (b), so lymph nodes alone do not explain the difference between the datasets.

**How the columns were made equal**

- **Outcome:** first of relapse or death from any cause. METABRIC also records a death from breast cancer as a relapse. We added the other deaths, because the other two datasets count them.
- **Tumor size:** three groups, because Rotterdam gives only groups.
- **Grade:** grade 3 against grade 1 or 2. Rotterdam has no grade 1.
- **Estrogen receptor:** 10 fmol/mg or more in Rotterdam and GBSG2. METABRIC gives a stain result (positive or negative).
- **METABRIC selection:** 2,509 patients, then 1,979 with survival and treatment data, 1,969 without stage 4, 1,967 without angiosarcoma, 1,963 with follow-up above zero, 1,803 with all columns.

**Data problems that we found**

- **Do not use the METABRIC "NPI" column without a correction.** The Nottingham Prognostic Index adds 0.2 x tumor size in cm. In 99.8% of the patients that we could check, the column agrees with a formula in which size counts 10 times too little.
- **Grade is not measured in the same way.** 73% grade 3 in Rotterdam and 23% in GBSG2 is too large a difference to be only biology (our interpretation).
- **43 Rotterdam patients** died after their last relapse check. The main analysis stops at that check. A test that counts these deaths gave the same result.

## Test on the unseen dataset

| Test dataset | Learned from the other two (95% interval) | Learned at home | Lymph nodes only | Gradient boosting | Random survival forest | Calibration slope (95% interval) | Observed / predicted risk at 5 years |
|---|---|---|---|---|---|---|---|
| Rotterdam | 0.689 (0.676 to 0.704) | 0.688 | 0.658 | 0.689 | 0.683 | 1.03 (0.95 to 1.11) | 1.00 |
| GBSG2 | 0.682 (0.652 to 0.711) | 0.681 | 0.645 | 0.672 | 0.675 | 1.05 (0.84 to 1.25) | 1.16 |
| METABRIC | 0.669 (0.646 to 0.692) | 0.666 | 0.612 | 0.669 | 0.661 | 0.89 (0.77 to 1.01) | 0.83 |

![Test on the unseen dataset](fig3_transfer.png)

Figure 2. (a) C-index at 5 years in the test dataset, with 95% bootstrap intervals (1,000 samples). (b) Predicted and observed 5-year risk in five equal groups of patients.

The plan called transfer "good" if the C-index is at most 0.02 below the home score and the slope interval includes 1. All three datasets meet both conditions. The METABRIC slope is at the edge.

A C-index of 0.67 to 0.69 is moderate. It is not sufficient for decisions about one patient.

## Do the risk factors agree?

![Risk factors](fig2_factors.png)

Figure 3. Hazard ratios from one Cox model in each dataset, follow-up stopped at 5 years. Lines are 95% intervals. "Pooled" is a random-effects meta-analysis.

- Each doubling of (positive nodes + 1) increases the risk by 46% (95% interval 38% to 54%).
- Young and old patients have more risk than patients of 55. The effect of age 75 is not clear in GBSG2, which has few old patients.
- **Hormone therapy** goes with a lower risk (hazard ratio 0.66, 0.58 to 0.75). This is not proof of the size of the drug effect. Doctors selected the treatment in most patients. In GBSG2 only a part of the patients was randomized: the trial report gives 473 randomized patients [1], and the dataset has 686.

## Extra finding (exploratory, not in the plan)

![Estrogen receptor effect by period](fig4_er_time.png)

Figure 4. Effect of a positive estrogen receptor (ER) in three periods, adjusted for the other factors.

ER-positive patients had less risk in years 0 to 2 (hazard ratio 0.58, 0.51 to 0.67), no clear difference in years 2 to 5 (1.08, 0.92 to 1.26) and more risk in years 5 to 10 (1.63, 1.29 to 2.07). The late effect comes mainly from Rotterdam (1.90). METABRIC alone does not show it clearly (1.06, 0.72 to 1.57). Late relapse in ER-positive disease is known: Rueda et al. describe relapses up to 20 years after diagnosis [2]. Thus one fixed ER effect is not correct for long follow-up.

## Stability checks

| Check | Rotterdam | GBSG2 | METABRIC |
|---|---|---|---|
| Main analysis | 0.689 | 0.682 | 0.669 |
| Node-positive patients only | 0.677 | 0.687 | 0.671 |
| ER limit 20 fmol/mg | 0.689 | 0.679 | 0.670 |
| Late Rotterdam deaths counted | 0.690 | 0.682 | 0.670 |
| Missing METABRIC values filled in (10 imputations, 1,963 patients) | 0.690 | 0.682 | 0.672 |
| Without hormone therapy | 0.686 | 0.671 | 0.657 |
| Full follow-up, not 5 years | 0.667 | 0.669 | 0.634 |

With full follow-up, the METABRIC slope falls to 0.73 (0.63 to 0.83) and the GBSG2 slope rises to 1.27 (1.02 to 1.52). The model is for the first 5 years only.

## Limits

- The three datasets have old treatments. Rotterdam patients had surgery from 1978 to 1993. The numbers do not apply directly to patients today.
- The outcome mixes relapse and death from other causes. This is important in METABRIC, where the patients are older.
- HER2 and the genes are only in METABRIC. Chemotherapy is not a column in the GBSG2 file.
- The GBSG2 test has only 285 events in 5 years, so its intervals are wide.
- GBSG2 and Rotterdam were already used together in a known paper on external validation [3]. The new part here is the third dataset. We did only a short PubMed search for earlier work with all three, so do not claim to be the first.

## Sources and terms

- Rotterdam and GBSG2: R package `survival` (files `rotterdam`, `gbsg`), copy from the Rdatasets project on GitHub.
- METABRIC: cBioPortal, study `brca_metabric`, read on 2026-12-27. cBioPortal gives its data under the Open Database License unless a study states other terms. You must credit cBioPortal and the original papers [2, 4].
- Papers, found through PubMed: [1] Schumacher et al. 1994, [DOI](https://doi.org/10.1200/JCO.1994.12.10.2086). [2] Rueda et al. 2019, [DOI](https://doi.org/10.1038/s41586-019-1007-8). [3] Royston and Altman 2013, [DOI](https://doi.org/10.1186/1471-2288-13-33). [4] Curtis et al. 2012, [DOI](https://doi.org/10.1038/nature10983).
- The tables are in this folder. The code is `study1_transfer.py`: see the [guide of the studies](../../README.md) and [DATA.md](../../DATA.md).
