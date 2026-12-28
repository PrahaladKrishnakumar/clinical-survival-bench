# Test on other datasets

The package was made with three breast cancer cohorts. On 2026-12-28 it was tested on eight other public datasets (19,434 patients), on simulated data and on difficult input. The plan with the pass rules was written before the first score.

**Result:** version 0.2.0 did not pass. The test found seven faults, and version 0.2.1 corrects them. Version 0.2.1 passes all eight tests, with the two notes in the table below.

## The eight tests

| Test | Pass rule | Result of version 0.2.1 | Pass |
|---|---|---|---|
| 1. It runs | All designs finish, with finite scores and a report | 10 of 10 runs finished. The learning curve needs 100 or more patients (see note 1) | Yes, with note 1 |
| 2. The scores are correct | Difference from scikit-survival below 0.001 | C-index and Brier score: 1,015 of 1,015. AUC: 1,005 of 1,015 (see note 2) | Yes, with note 2 |
| 3. The Cox model is correct | Difference in C-index from an independent fit below 0.002 | 115 of 115 models. Largest difference 0.0005 (risk: 0.00005) | Yes |
| 4. It gives the same result again | Equal numbers without stored models | Largest difference 0 (veteran data, 12 models, other number of processor cores) | Yes |
| 5. It does not invent a gain | Outcomes shuffled: "better" in at most 2.5%, intervals without 0 in at most 7.5% | "Better" in 0 of 180. C-index 6.7%, AUC 6.6% (see note 3) | Yes |
| 6. The intervals are honest | 300 simulated studies: 93% to 97% of the 95% intervals contain the true value | 94.5% (93.8% to 95.5% for each score and model) | Yes |
| 7. It learns | C-index above 0.5 in each dataset | Yes in all eight. Weak in the AIDS data (0.59 at most) | Yes |
| 8. Difficult input | A correct result or a clear message | 28 of 28 cases | Yes |

Notes:

1. The plan had learning-curve sizes 50, 100 and 200. With 50 patients, some colorectal training sets have only two events, and five folds need five. The package now says this at the start. The run used 100 and 200.
2. In ten neural network results the predictions are almost the same for all patients. scikit-survival reads differences below 0.00000001 as "equal", this package does not. Against the definition of the AUC (all pairs of patients), all 1,015 values agree within 0.00000000000001.
3. The Brier score is not part of this rule. The cohorts have different levels of risk, so a model from another cohort has a truly different Brier score, also with shuffled outcomes. The plan did not say this.

One test was added after the plan: can the package also say "better"? In 60 simulated studies in which combined data was truly better, it said "better" in 24, "not proved" in 36 and "worse" in 0.

## Does combined data help in these datasets?

Mean of the models. The gain is "combined" minus each other training set. "Better" needs an interval above 0 against all of them.

| Dataset | Design | C-index of combined | Gain in C-index | Better | Worse | Not proved |
|---|---|---|---|---|---|---|
| Lung adenocarcinoma, 5 studies | cross-cohort | 0.578 to 0.744 | -0.010 to +0.196 | 0 | 0 | 5 |
| Colorectal cancer, 3 studies | cross-cohort | 0.603 to 0.618 | -0.045 to +0.028 | 0 | 1 | 2 |
| AIDS, 4 Australian states | cross-cohort | 0.530 to 0.579 | -0.007 to +0.091 | 0 | 1 | 3 |
| AIDS, 4 Australian states | 80:20 split | 0.528 to 0.590 | -0.001 to +0.038 | 1 | 0 | 3 |
| Wilms tumor, 2 trials | 80:20 split | 0.705 to 0.713 | -0.007 to +0.003 | 0 | 0 | 2 |
| Liver disease (PBC), 2 groups | 80:20 split | 0.824 to 0.869 | +0.006 to +0.028 | 0 | 0 | 2 |

This is the same picture as in the breast cancer studies: combined data is much better than a weak cohort, and about equal to the best one.

With **few own patients**, combined data helps clearly. Learning curve on the colorectal data (combined minus own, mean of the models, mean of the three studies):

| Own patients | Gain in C-index (95% interval) | Better |
|---|---|---|
| 100 | +0.060 (0.031 to 0.089) | 2 of 3 studies |
| 200 | +0.044 (0.020 to 0.070) | 2 of 3 studies |

The breast cancer studies gave +0.046 with 100 own patients. The same finding thus occurs in a second type of cancer.

Two limits of the gain with few own patients (study 7, [results](../studies/breast_cancer/results/7_after_review)):

- **In a cohort with modern treatment, other cohorts did not help.** SCAN-B, death within 5 years, 100 own patients: -0.016 in the C-index (95% interval -0.108 to 0.076). A possible reason, found after the result: age had a much larger effect on death in SCAN-B than in the older cohorts.
- **In seven real small cohorts, the gain was +0.058 (0.004 to 0.111).** This is not significant after the correction for four tests (p = 0.10) or for all 13 main tests (p = 0.20).

Datasets with one cohort (own data, 80:20 split, mean of the models): colon cancer trial 0.676, blood light chains 0.794, lung cancer of veterans 0.766.

## The faults, all corrected in 0.2.1

1. **Wrong Cox models (important).** The library `lifelines` can stop before the solution, and then gives only a general warning. The package used this result. It occurred in small training sets (221 of 863 finished fits with 25 to 100 patients), and also in the Wilms data with 3,222 patients and 400 events, because the spline columns are strongly related. There, the coefficients were about 30% of the correct ones. The package now checks each fit, and finds the solution with a second method if the check fails. If no finite solution exists, it uses a small ridge penalty and says so. After the correction, 1,035 of 1,035 small fits are correct. **The breast cancer studies did not have this fault: 0 of 561 Cox models.**
2. TabICL stopped the full run if a small training sample had no event.
3. Training sets that are too small stopped the run only after some minutes. Now the check is at the start.
4. A feature without any value in one cohort gave an unclear message, late in the run.
5. A design with one cohort gave a report without an answer. The report now compares each model with Cox.
6. The character `|` in the name of a cohort broke the tables of the report.
7. Small groups gave many warnings of scikit-learn.

## Limits that stay

- **The rule is strict.** With small gains, the answer is often "not proved", also if combined data is truly better. Look at the intervals too.
- **"Worse" is less strict than "better".** One bad comparison is sufficient. With shuffled outcomes, 18 of 180 answers were "worse" (10%), because each test cohort has three or four comparisons. Do not read one "worse" as proof.
- The intervals do not include the chance in the training patients.
- The colorectal studies do not define recurrence in the same way. In TCGA and MSK many patients have a short follow-up.
- TabICL was not used for AIDS, Wilms and blood light chains, because it is slow without a graphics processor.

## Data and scripts

Tables: `validation/results`. Scripts: `validation`. No patient data is in this repository.

- Lung and colorectal: clinical data from cBioPortal, studies `luad_tcga_pan_can_atlas_2018`, `luad_oncosg_2020`, `luad_mskcc_2020`, `lung_nci_2022`, `luad_cas_2020`, `coadread_tcga_pan_can_atlas_2018`, `coad_silu_2022` and `crc_sysucc_2022`. Give credit to cBioPortal and to each study.
- The other datasets: R packages `survival` (`nwtco`, `pbc`, `colon`, `flchain`, `veteran`) and `MASS` (`Aids2`), through Rdatasets.

To repeat: `export EXT=some_folder`, then `python prep.py`, `python study.py lung cross 4` and `python check_scores.py lung_cross` in the folder `validation`.
