# Pilot C, exploratory analysis (not pre-registered)

## 1. Variance of monthly Sharpe ratios used by DSR+S V0 (median over searches)

| Arm | Searcher | Used by DSR+S V0 | Within the searcher's trials | Within the 148 screen factors |
|:--|:--|--:|--:|--:|
| planted0.50 | llm | 0.0222 | 0.0044 | 0.0054 |
| planted0.50 | top5 | 0.0061 | nan | 0.0054 |
| planted1.00 | llm | 0.0245 | 0.0056 | 0.0056 |
| planted1.00 | top5 | 0.0064 | nan | 0.0056 |
| signflip | llm | 0.0169 | 0.0025 | 0.0053 |
| signflip | top5 | 0.0057 | nan | 0.0053 |

## 2. DSR with N = trials + 148 and the screen factors' variance only (threshold 0.95)

Arm S: share admitted. Arm P: share admitted and holding the planted factor with the right sign.

| Arm | Searcher | Admitted |
|:--|:--|--:|
| planted0.50 | llm | 13/24 (35–72%) |
| planted0.50 | top5 | 4/24 (7–36%) |
| planted1.00 | llm | 36/48 (61–85%) |
| planted1.00 | top5 | 20/48 (29–56%) |
| signflip | llm | 25/48 (38–66%) |
| signflip | top5 | 6/48 (6–25%) |
