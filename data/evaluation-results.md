# Wake County-wide evaluation (as generated Nov 22, 2026; see the tie-break note below) (generated 2026-11-22)

74148 street segments, 6521 ped/bike crashes (6456 matched within 40 m). Structural features only: road class, speed limit, one-way, state road, length, intersection count within 150 m, street density within 300 m.

## Temporal holdout: labels through 2021, test 2022 to 2025 (1233 segments with a new crash)

| Model | ROC-AUC all segments (95% CI) | Top 10% capture | AUC on segments with NO prior crash |
|---|---|---|---|
| Random Forest, structural only | 0.817 (0.804 to 0.828) | 49% | 0.781 |
| Logistic regression, structural only | 0.786 (0.773 to 0.798) | 41% | 0.755 |
| Random Forest + crash history | 0.854 (0.843 to 0.865) | 58% | 0.788 |
| Baseline: road-class crash rate | 0.624 (0.612 to 0.634) | 28% | 0.603 |
| Baseline: speed limit | 0.665 (0.648 to 0.679) | 22% | 0.656 |
| Baseline: past crashes on segment | 0.691 (0.674 to 0.704) | 48% | nan |
| Baseline: past crashes within 300 m (incl. segment) | 0.786 (0.775 to 0.800) | 51% | 0.689 |
- AUC difference, RF structural minus class-rate baseline: 0.181 to 0.206 (95% CI)
- AUC difference, RF structural minus past crashes baseline: 0.113 to 0.141 (95% CI)
- AUC difference, RF structural minus crashes within 300 m baseline: 0.015 to 0.049 (95% CI)
- AUC difference, RF + history minus class-rate baseline: 0.216 to 0.244 (95% CI)
- AUC difference, RF + history minus past crashes baseline: 0.151 to 0.174 (95% CI)
- AUC difference, RF + history minus crashes within 300 m baseline: 0.058 to 0.079 (95% CI)

## Temporal holdout: labels through 2022, test 2023 to 2025 (976 segments with a new crash)

| Model | ROC-AUC all segments (95% CI) | Top 10% capture | AUC on segments with NO prior crash |
|---|---|---|---|
| Random Forest, structural only | 0.813 (0.801 to 0.828) | 49% | 0.773 |
| Logistic regression, structural only | 0.782 (0.769 to 0.794) | 40% | 0.746 |
| Random Forest + crash history | 0.853 (0.840 to 0.865) | 60% | 0.778 |
| Baseline: road-class crash rate | 0.621 (0.607 to 0.634) | 28% | 0.602 |
| Baseline: speed limit | 0.655 (0.640 to 0.672) | 20% | 0.638 |
| Baseline: past crashes on segment | 0.704 (0.688 to 0.721) | 50% | nan |
| Baseline: past crashes within 300 m (incl. segment) | 0.796 (0.781 to 0.810) | 53% | 0.696 |
- AUC difference, RF structural minus class-rate baseline: 0.177 to 0.206 (95% CI)
- AUC difference, RF structural minus past crashes baseline: 0.092 to 0.125 (95% CI)
- AUC difference, RF structural minus crashes within 300 m baseline: -0.003 to 0.035 (95% CI)
- AUC difference, RF + history minus class-rate baseline: 0.216 to 0.246 (95% CI)
- AUC difference, RF + history minus past crashes baseline: 0.136 to 0.162 (95% CI)
- AUC difference, RF + history minus crashes within 300 m baseline: 0.045 to 0.068 (95% CI)

## Leave-one-municipality-out (static label: any crash ever; train on all other municipalities)

| Held-out (CORP code) | Segments | With crash | RF AUC | LR AUC | Road-class baseline AUC |
|---|---|---|---|---|---|
| RA | 23683 | 2503 | 0.729 | 0.718 | 0.539 |
| WC | 18895 | 618 | 0.696 | 0.761 | 0.643 |
| CA | 9352 | 445 | 0.758 | 0.743 | 0.529 |
| AP | 4543 | 129 | 0.751 | 0.730 | 0.578 |
| FV | 2928 | 83 | 0.828 | 0.795 | 0.667 |
| HS | 2599 | 67 | 0.755 | 0.782 | 0.538 |
| GR | 2522 | 124 | 0.807 | 0.784 | 0.588 |
| KD | 1570 | 38 | 0.792 | 0.774 | 0.632 |
| MV | 1262 | 52 | 0.791 | 0.771 | 0.529 |

CORP codes: RA Raleigh, WC unincorporated Wake, CA Cary, AP Apex, WF Wake Forest, FV Fuquay-Varina, HS Holly Springs, GR Garner, KD Knightdale, MV Morrisville, RO Rolesville.

## What this shows (plain read)
1. At county scale the structural model clearly beats the simple rules. Forecasting 2023 to 2025 crashes: RF 0.81 vs road-class rate 0.62, speed limit 0.66, past crashes on the same segment 0.70. Gains are far outside the confidence intervals.
2. The honest tough baseline is "crashes within 300 m in past years" (0.80). Structural-only RF is about equal to it (difference -0.003 to +0.035). RF + crash history beats it by 0.045 to 0.068. So the model's real value: matches the hotspot map without needing crash history, and adds to it when combined.
3. On segments with no prior crash, the RF still scores 0.77 (past-crash baselines are blind there). This is the "find danger before someone is hurt" argument.
4. Transfer: leave-one-municipality-out AUC 0.70 to 0.83 across 9 jurisdictions (e.g. Cary 0.76, Apex 0.75, Fuquay-Varina 0.83), versus 0.53 to 0.67 for road-class alone. Much better than the earlier 4-town test (0.59 to 0.71), which was hurt by imputed features.
5. Caveats: crash matching is nearest street within 40 m (99% matched); evaluation uses a random 5-fold split of segments for the temporal test, though features carry no location or label info; segments are Wake's centerline units (median 115 m), not the OSM segments the live site uses. Rolesville and Wake Forest excluded (too few crashes). Scores are rankings, not probabilities.
6. Implication: the live site's model should be rebuilt on this county-wide lean feature set. The Apex-only deployed model (0.73 temporal) is the weaker version.

## Correction added Dec 14, 2026: top-10% capture with tied scores
The "Top 10% capture" column above came from one arbitrary tie-break. Speed limit, road class and past-crash counts give many segments the same score, so the figure depends on how the tie at the cutoff is broken. Averaged over 200 random tie-breaks (labels through 2022, test 2023 to 2025):
- Road class crash rate: 22% (the table above says 28%)
- Past crashes on the segment: 47% (50% above)
- Speed limit: 20% (unchanged), past crashes within 300 m: 53% (unchanged), random forest 49% and random forest plus history 60% (no ties, unchanged)
ROC-AUC figures are unaffected.
