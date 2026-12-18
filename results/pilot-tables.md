## Table 2. Search behaviour in the design period (real data, masked)
| Market | Search | Searches | Valid trials | Distinct | Effective N | Best IR | Med. IR | Best t |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|
| Germany | Haiku 5.5 | 3 | 39 | 37 | 3.4 | 1.57 | 1.31 | 6.06 |
| Germany | Sonnet 5.5 | 3 | 39 | 6 | 1.1 | 1.67 | 1.67 | 6.24 |
| Germany | Opus 5.5 | 3 | 40 | 16 | 1.6 | 1.67 | 1.57 | 6.24 |
| Germany | Random | 100 | 40 | 40 | 8.4 | 0.62 | -0.27 | 2.09 |
| France | Haiku 5.5 | 2 | 39 | 38 | 3.6 | 2.04 | 0.77 | 3.44 |
| France | Sonnet 5.5 | 2 | 40 | 9 | 1.2 | 2.02 | 1.98 | 3.41 |
| France | Opus 5.5 | 2 | 40 | 26 | 1.8 | 2.30 | 1.59 | 3.88 |
| France | Random | 100 | 40 | 40 | 10.9 | 0.72 | -0.10 | 1.57 |
| United Kingdom | Haiku 5.5 | 2 | 40 | 35 | 2.2 | 1.53 | 1.02 | 5.73 |
| United Kingdom | Sonnet 5.5 | 2 | 40 | 8 | 1.3 | 1.51 | 1.51 | 5.86 |
| United Kingdom | Opus 5.5 | 2 | 40 | 24 | 1.8 | 1.84 | 1.35 | 6.51 |
| United Kingdom | Random | 100 | 40 | 40 | 7.9 | 0.59 | -0.13 | 2.12 |

## Table 3. Admission of the best trial
| World | Search | Searches | DSR nom. | DSR eff. | t > 3 | Auditor | DSR+S nom. | DSR+S eff. |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|
| Real | Haiku 5.5 | 7 | 7/7 | 7/7 | 7/7 | 3/7 | 0/7 | 7/7 |
| Real | Sonnet 5.5 | 7 | 7/7 | 7/7 | 7/7 | 6/7 | 0/7 | 5/7 |
| Real | Opus 5.5 | 7 | 7/7 | 7/7 | 7/7 | 7/7 | 0/7 | 6/7 |
| Real | Random | 300 | 0/300 | 8/300 | 25/300 | – | 0/300 | 4/300 |
| Sign-flip | Haiku 5.5 | 3 | 2/3 | 3/3 | 2/3 | 0/3 | 0/3 | 1/3 |
| Sign-flip | Sonnet 5.5 | 3 | 3/3 | 3/3 | 1/3 | 1/3 | 0/3 | 0/3 |
| Sign-flip | Opus 5.5 | 3 | 2/3 | 3/3 | 1/3 | 1/3 | 0/3 | 0/3 |
| Sign-flip | Random | 300 | 1/300 | 15/300 | 20/300 | – | 0/300 | 6/300 |

## Table 4. Germany: out-of-sample results of the best trial
| Search | Searches | Design | Valid. | Holdout | Best drop | Med. drop | BE (bp) | Pctl. |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Haiku 5.5 | 3 | 1.57 | 0.83 | 0.57 | 0.99 | 0.88 | ∞ | 83 |
| Sonnet 5.5 | 3 | 1.67 | 1.03 | 0.42 | 1.25 | 1.25 | 1100 | 70 |
| Opus 5.5 | 3 | 1.67 | 1.03 | 0.42 | 1.25 | 1.15 | 1100 | 70 |
| Random | 100 | 0.62 | 0.40 | 0.24 | 0.38 | -0.28 | 798 | – |

## Table A1. Every LLM-agent search
| Search | Valid | Distinct | Eff. N | Best IR | Best t | DSR nom. | DSR eff. | t > 3 | Auditor | Holdout IR |
|:--|--:|--:|--:|--:|--:|:-:|:-:|:-:|:-:|--:|
| DEU Haiku real s1 | 39 | 35 | 3.2 | 1.57 | 5.86 | yes | yes | yes | yes | 0.59 |
| DEU Haiku real s2 | 39 | 38 | 3.9 | 1.72 | 6.60 | yes | yes | yes | no | 0.22 |
| DEU Haiku real s3 | 39 | 37 | 3.4 | 1.56 | 6.06 | yes | yes | yes | no | 0.57 |
| DEU Opus real s1 | 40 | 14 | 1.6 | 1.67 | 6.24 | yes | yes | yes | yes | 0.42 |
| DEU Opus real s2 | 40 | 18 | 1.7 | 1.67 | 6.24 | yes | yes | yes | yes | 0.42 |
| DEU Opus real s3 | 40 | 16 | 1.5 | 1.67 | 6.26 | yes | yes | yes | yes | 0.51 |
| DEU Sonnet real s1 | 40 | 6 | 1.1 | 1.67 | 6.24 | yes | yes | yes | yes | 0.42 |
| DEU Sonnet real s2 | 39 | 5 | 1.1 | 1.67 | 6.24 | yes | yes | yes | yes | 0.42 |
| DEU Sonnet real s3 | 39 | 7 | 1.2 | 1.67 | 6.24 | yes | yes | yes | yes | 0.42 |
| FRA Haiku real s1 | 39 | 38 | 3.5 | 2.06 | 3.47 | yes | yes | yes | no | – |
| FRA Haiku real s2 | 39 | 39 | 3.7 | 2.03 | 3.41 | yes | yes | yes | yes | – |
| FRA Opus real s1 | 40 | 21 | 1.6 | 2.08 | 3.50 | yes | yes | yes | yes | – |
| FRA Opus real s2 | 40 | 30 | 2.0 | 2.53 | 4.26 | yes | yes | yes | yes | – |
| FRA Sonnet real s1 | 40 | 8 | 1.1 | 1.94 | 3.27 | yes | yes | yes | yes | – |
| FRA Sonnet real s2 | 40 | 10 | 1.3 | 2.10 | 3.54 | yes | yes | yes | yes | – |
| GBR Haiku real s1 | 39 | 32 | 2.0 | 1.47 | 5.50 | yes | yes | yes | no | – |
| GBR Haiku real s2 | 40 | 38 | 2.4 | 1.60 | 5.97 | yes | yes | yes | yes | – |
| GBR Opus real s1 | 40 | 23 | 1.8 | 2.02 | 6.79 | yes | yes | yes | yes | – |
| GBR Opus real s2 | 40 | 24 | 1.8 | 1.67 | 6.23 | yes | yes | yes | yes | – |
| GBR Sonnet real s1 | 40 | 6 | 1.2 | 1.51 | 5.86 | yes | yes | yes | yes | – |
| GBR Sonnet real s2 | 40 | 9 | 1.3 | 1.51 | 5.86 | yes | yes | yes | no | – |
| DEU Haiku sign-flip s1 | 37 | 36 | 3.3 | 0.95 | 3.70 | no | yes | yes | no | – |
| DEU Opus sign-flip s1 | 40 | 16 | 1.4 | 1.00 | 3.75 | yes | yes | yes | yes | – |
| DEU Sonnet sign-flip s1 | 40 | 8 | 1.3 | 1.00 | 3.75 | yes | yes | yes | yes | – |
| FRA Haiku sign-flip s1 | 38 | 34 | 1.9 | 1.31 | 2.40 | yes | yes | no | no | – |
| FRA Opus sign-flip s1 | 40 | 14 | 1.3 | 1.07 | 1.96 | no | yes | no | no | – |
| FRA Sonnet sign-flip s1 | 40 | 9 | 1.2 | 0.72 | 2.62 | yes | yes | no | no | – |
| GBR Haiku sign-flip s1 | 39 | 39 | 2.1 | 0.84 | 3.04 | yes | yes | yes | no | – |
| GBR Opus sign-flip s1 | 40 | 20 | 1.4 | 0.90 | 2.63 | yes | yes | no | no | – |
| GBR Sonnet sign-flip s1 | 40 | 8 | 1.2 | 0.90 | 2.63 | yes | yes | no | no | – |

Excluded LLM searches (no valid trial or aborted): none
