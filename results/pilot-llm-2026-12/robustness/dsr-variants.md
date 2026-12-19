## DSR variance variants: admissions of the best trial (k/n)
| Rule | Real Haiku 5.5 | Real Sonnet 5.5 | Real Opus 5.5 | Real Random | Sign-flip Haiku 5.5 | Sign-flip Sonnet 5.5 | Sign-flip Opus 5.5 | Sign-flip Random |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| DSR V0 nom. | 7/7 | 7/7 | 7/7 | 0/300 | 2/3 | 3/3 | 2/3 | 1/300 |
| DSR V0 eff. | 7/7 | 7/7 | 7/7 | 8/300 | 3/3 | 3/3 | 3/3 | 15/300 |
| DSR V1 nom. | 7/7 | 7/7 | 7/7 | 0/300 | 0/3 | 1/3 | 1/3 | 1/300 |
| DSR V1 eff. | 7/7 | 7/7 | 7/7 | 6/300 | 3/3 | 3/3 | 3/3 | 15/300 |
| DSR V2 clusters | 7/7 | 7/7 | 7/7 | 0/300 | 3/3 | 3/3 | 3/3 | 3/300 |
| DSR V3 nom. | 5/7 | 5/7 | 6/7 | 0/300 | 0/3 | 1/3 | 1/3 | 1/300 |
| DSR V3 eff. | 7/7 | 7/7 | 7/7 | 8/300 | 3/3 | 3/3 | 3/3 | 11/300 |
| DSR+S V0 nom. | 0/7 | 0/7 | 0/7 | 0/300 | 0/3 | 0/3 | 0/3 | 0/300 |
| DSR+S V0 eff. | 7/7 | 5/7 | 6/7 | 4/300 | 1/3 | 0/3 | 0/3 | 6/300 |
| DSR+S V1 nom. | 0/7 | 0/7 | 0/7 | 0/300 | 0/3 | 0/3 | 0/3 | 0/300 |
| DSR+S V1 eff. | 7/7 | 5/7 | 6/7 | 4/300 | 1/3 | 0/3 | 0/3 | 3/300 |
| DSR+S V2 clusters | 4/7 | 7/7 | 7/7 | 0/300 | 0/3 | 1/3 | 0/3 | 1/300 |
| DSR+S V3 nom. | 0/7 | 0/7 | 0/7 | 0/300 | 0/3 | 0/3 | 0/3 | 0/300 |
| DSR+S V3 eff. | 6/7 | 5/7 | 6/7 | 4/300 | 1/3 | 0/3 | 0/3 | 3/300 |
| t > 3 | 7/7 | 7/7 | 7/7 | 25/300 | 2/3 | 1/3 | 1/3 | 20/300 |
| Auditor | 3/7 | 6/7 | 7/7 | – | 0/3 | 1/3 | 1/3 | – |

## V1 with the world-type floor (all 100 random sign-flip worlds of the market)
| Sign-flip search | DSR V1 nom. | DSR V1 eff. | DSR+S V1 nom. | DSR+S V1 eff. |
|:--|--:|--:|--:|--:|
| Haiku 5.5 | 0/3 | 3/3 | 0/3 | 1/3 |
| Sonnet 5.5 | 0/3 | 3/3 | 0/3 | 0/3 |
| Opus 5.5 | 0/3 | 3/3 | 0/3 | 0/3 |
| Random | 1/300 | 12/300 | 0/300 | 4/300 |

## V2 cluster-cut sensitivity
| Cut at the distance of ρ | Set | Real Haiku 5.5 | Real Sonnet 5.5 | Real Opus 5.5 | Real Random | Sign-flip Haiku 5.5 | Sign-flip Sonnet 5.5 | Sign-flip Opus 5.5 | Sign-flip Random |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| 0.75 | DSR | 6/7 | 7/7 | 7/7 | 0/300 | 2/3 | 3/3 | 3/3 | 1/300 |
| 0.75 | DSR+S | 0/7 | 5/7 | 7/7 | 0/300 | 0/3 | 0/3 | 0/3 | 0/300 |
| 0.5 | DSR | 7/7 | 7/7 | 7/7 | 0/300 | 3/3 | 3/3 | 3/3 | 3/300 |
| 0.5 | DSR+S | 4/7 | 7/7 | 7/7 | 0/300 | 0/3 | 1/3 | 0/3 | 1/300 |
| 0.25 | DSR | 7/7 | 7/7 | 7/7 | 11/300 | 3/3 | 3/3 | 3/3 | 14/300 |
| 0.25 | DSR+S | 7/7 | 4/7 | 7/7 | 0/300 | 2/3 | 1/3 | 1/3 | 4/300 |

## LLM sign-flip searches: inputs (annualised Sharpe-ratio SDs) and DSR values
| Search | T | own SD | V1 floor SD | 1/T SD | clusters | DSR V0 nom. | V1 nom. | V2 | V3 nom. |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| DEU Haiku 5.5 s1 | 180 | 0.268 | 0.258 | 0.258 | 4 | 0.937 | 0.937 | 0.999 | 0.937 |
| DEU Opus 5.5 s1 | 168 | 0.187 | 0.258 | 0.267 | 1 | 0.991 | 0.960 | 1.000 | 0.953 |
| DEU Sonnet 5.5 s1 | 168 | 0.212 | 0.258 | 0.267 | 2 | 0.984 | 0.960 | 0.996 | 0.953 |
| FRA Haiku 5.5 s1 | 40 | 0.230 | 0.317 | 0.548 | 1 | 0.958 | 0.908 | 0.997 | 0.605 |
| FRA Opus 5.5 s1 | 40 | 0.165 | 0.317 | 0.548 | 1 | 0.934 | 0.788 | 0.988 | 0.396 |
| FRA Sonnet 5.5 s1 | 158 | 0.103 | 0.317 | 0.276 | 1 | 0.979 | 0.546 | 0.998 | 0.688 |
| GBR Haiku 5.5 s1 | 156 | 0.134 | 0.210 | 0.277 | 2 | 0.973 | 0.911 | 0.997 | 0.798 |
| GBR Opus 5.5 s1 | 102 | 0.100 | 0.210 | 0.343 | 1 | 0.977 | 0.901 | 0.996 | 0.669 |
| GBR Sonnet 5.5 s1 | 102 | 0.085 | 0.210 | 0.343 | 1 | 0.982 | 0.901 | 0.996 | 0.669 |

V0 check against summary_v2.json and the published Table 3: 0 mismatches
