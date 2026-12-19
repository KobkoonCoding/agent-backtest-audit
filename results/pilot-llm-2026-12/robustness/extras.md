## Filled disclosure line
| Field | Value |
|:--|:--|
| search | deu_claude-sonnet-5-5_real_s1 |
| model | claude-sonnet-5-5 |
| model_reported_by_cli | ['claude-sonnet-5-5'] |
| nominal_trials | 40 |
| valid_trials | 40 |
| distinct_strategies | 6 |
| effective_trials | 1.09 |
| candidates_seen_screen | 148 |
| design_months_best_trial | 168 |
| design_ir | 1.669 |
| design_t | 6.24 |
| dsr_v0_nominal | 1.0 |
| admit_dsr_v0_nominal | True |
| dsr_v0_effective | 1.0 |
| admit_dsr_v0_effective | True |
| dsr_s_nominal | 0.0637 |
| admit_dsr_s_nominal | False |
| dsr_s_effective | 0.9838 |
| admit_dsr_s_effective | True |
| auditor | claude-sonnet-5-5 |
| auditor_admit | True |
| germany_2015_2025_ir | 0.423 |
| top5_rule_germany_2015_2025_ir | {'equal': 0.434, 'inverse_vol': 0.423} |
| best_key_masked | +F002,+F003,+F120,+F123,+F146|inverse_vol|none |
| admit proposed:v0_nominal | True |
| admit proposed:v0_effective | True |
| admit proposed:v1_nominal | True |
| admit proposed:v1_effective | True |
| admit proposed:v3_nominal | True |
| admit proposed:v3_effective | True |
| admit proposed:v2_clusters | True |
| admit with_screen:v0_nominal | False |
| admit with_screen:v0_effective | True |
| admit with_screen:v1_nominal | False |
| admit with_screen:v1_effective | True |
| admit with_screen:v3_nominal | False |
| admit with_screen:v3_effective | True |
| admit with_screen:v2_clusters | True |

## Cross-market correlation of best-trial excess returns, 1995-2009 (DEU, FRA, GBR)
| Unit | Pairs | Mean ρ | Min ρ | Max ρ | M_eff for 13 markets, 13/(1+12ρ) |
|:--|--:|--:|--:|--:|--:|
| 21 real-data searches | 63 | 0.147 | -0.144 | 0.638 | 4.7 |
| 16 distinct strategies | 48 | 0.126 | -0.144 | 0.638 | 5.17 |

## Original-publication year of the factors held (factor slots)
| Group | Searches | before 2000 | 2000-2009 | 2010 or later | no year | 2010 or later, share of dated |
|:--|--:|--:|--:|--:|--:|--:|
| real claude-haiku-5-5 | 7 | 8 | 13 | 9 | 5 | 30% |
| real claude-sonnet-5-5 | 7 | 8 | 10 | 12 | 5 | 40% |
| real claude-opus-5-5 | 7 | 6 | 11 | 10 | 8 | 37% |
| real all LLM | 21 | 22 | 34 | 31 | 18 | 36% |
| signflip claude-haiku-5-5 | 3 | 2 | 9 | 2 | 2 | 15% |
| signflip claude-sonnet-5-5 | 3 | 2 | 9 | 2 | 2 | 15% |
| signflip claude-opus-5-5 | 3 | 2 | 9 | 1 | 3 | 8% |
| signflip all LLM | 9 | 6 | 27 | 5 | 7 | 13% |
| top-five rule deu | 1 | 0 | 1 | 3 | 1 | 75% |
| top-five rule fra | 1 | 3 | 2 | 0 | 0 | 0% |
| top-five rule gbr | 1 | 2 | 1 | 1 | 1 | 25% |
| menu (all factors) | 0 | 35 | 67 | 35 | 11 | 26% |

Menu factors without a year in the metadata file: cop_at, gp_atl1, iskew_capm_21d, iskew_hxz4_21d, ivol_capm_21d, ivol_hxz4_21d, niq_at_chg1, niq_be_chg1, op_at, ope_bel1, saleq_gr1
