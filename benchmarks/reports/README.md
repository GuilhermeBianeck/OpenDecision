# Benchmark report matrix

Split `test`. Every report below was run on the rows whose dataset hash it records; a differing hash means a different corpus and the rows are not comparable.

| Report | Model | Revision | Device | Rows | Dataset SHA-256 (prefix) | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tiny-mps-test | cross-encoder/nli-deberta-v3-xsmall | a15087641532 | mps | 1726 | 43c4923ea723 | measured |
| base-mps-test | tasksource/ModernBERT-base-nli | de4ab7e77845 | mps | 1726 | 43c4923ea723 | measured |
| largha-cpu-test | Phocinae/Phocinae-Largha-150M-v1 | a57030322df1 | cpu | 1726 | 43c4923ea723 | measured |
| smart-mps-test | Skywork/Skywork-Reward-V2-Qwen3-0.6B | 8c14a4e9e632 | mps | 1726 | 43c4923ea723 | measured |
| multilingual-mps-test | BAAI/bge-reranker-v2-m3 | 953dc6f6f85a | mps | 1726 | 43c4923ea723 | measured |
| decoder-mps-test | Qwen/Qwen3-0.6B | c1899de289a0 | mps | 1726 | 43c4923ea723 | measured |
| lfm25-mps-test | LiquidAI/LFM2.5-1.2B-Instruct-MLX-4bit | 7ccafdb04c36 | mps | 1726 | 43c4923ea723 | measured |
| qwen35-mps-test | mlx-community/Qwen3.5-2B-4bit | 674aaa7240b9 | mps | 1726 | 43c4923ea723 | measured |
| qwen35-4b-mps-test | mlx-community/Qwen3.5-4B-4bit | 0e7ffd5c629e | mps | 1726 | 43c4923ea723 | measured |
| saif-mps-test | Ggabc/saif-2b-r3-mlx-4bit | 3c0144179d34 | mps | 1726 | 43c4923ea723 | measured |
| lightning-mps-test | Ggabc/h2o-lightning-4b-v2.0.6-mlx-4bit | bc1df1f5d818 | mps | 1726 | 43c4923ea723 | measured |
| base-mps-test-calibrated | tasksource/ModernBERT-base-nli | de4ab7e77845 | mps | 1726 | 43c4923ea723 | measured |
| largha-cpu-test-calibrated | Phocinae/Phocinae-Largha-150M-v1 | a57030322df1 | cpu | 1726 | 43c4923ea723 | measured |
| decoder-mps-test-calibrated | Qwen/Qwen3-0.6B | c1899de289a0 | mps | 1726 | 43c4923ea723 | measured |
| saif-mps-test-calibrated | Ggabc/saif-2b-r3-mlx-4bit | 3c0144179d34 | mps | 1726 | 43c4923ea723 | measured |
| lightning-mps-test-calibrated | Ggabc/h2o-lightning-4b-v2.0.6-mlx-4bit | bc1df1f5d818 | mps | 1726 | 43c4923ea723 | measured |
| lightning-abstention-test | Ggabc/h2o-lightning-4b-v2.0.6-mlx-4bit | bc1df1f5d818 | mps | 1726 | 43c4923ea723 | measured |

## Objective decisions (pooled objective, agent control, verification, robustness)

| Report | Count | Accuracy | Balanced | NLL | Brier | ECE | Acc. at margin ≥ 0.5 | Coverage at 0.5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tiny-mps-test | 1158 | 0.571 | 0.432 | 0.998 | 0.531 | 0.124 | 0.761 | 0.462 |
| base-mps-test | 1158 | 0.675 | 0.569 | 0.912 | 0.481 | 0.154 | 0.828 | 0.471 |
| largha-cpu-test | 1158 | 0.470 | 0.470 | 1.044 | 0.619 | 0.155 | 0.536 | 0.216 |
| smart-mps-test | 1158 | 0.617 | 0.551 | 0.960 | 0.522 | 0.102 | 0.728 | 0.438 |
| multilingual-mps-test | 1158 | 0.509 | 0.524 | 1.453 | 0.698 | 0.204 | 0.535 | 0.459 |
| decoder-mps-test | 1158 | 0.608 | 0.627 | 1.888 | 0.670 | 0.277 | 0.615 | 0.792 |
| lfm25-mps-test | 1158 | 0.596 | 0.592 | 3.037 | 0.748 | 0.351 | 0.609 | 0.923 |
| qwen35-mps-test | 1158 | 0.799 | 0.729 | 0.580 | 0.299 | 0.084 | 0.861 | 0.800 |
| qwen35-4b-mps-test | 1158 | 0.853 | 0.819 | 0.785 | 0.245 | 0.096 | 0.882 | 0.926 |
| saif-mps-test | 1158 | 0.904 | 0.925 | 0.213 | 0.132 | 0.023 | 0.947 | 0.882 |
| lightning-mps-test | 1158 | 0.946 | 0.950 | 0.236 | 0.103 | 0.107 | 0.982 | 0.868 |
| base-mps-test-calibrated | 1158 | 0.674 | 0.565 | 0.848 | 0.446 | 0.093 | 0.844 | 0.453 |
| largha-cpu-test-calibrated | 1158 | 0.470 | 0.470 | 0.984 | 0.572 | 0.096 | 0.632 | 0.131 |
| decoder-mps-test-calibrated | 1158 | 0.608 | 0.627 | 0.872 | 0.527 | 0.083 | 0.600 | 0.190 |
| saif-mps-test-calibrated | 1158 | 0.904 | 0.925 | 0.213 | 0.132 | 0.023 | 0.947 | 0.882 |
| lightning-mps-test-calibrated | 1158 | 0.946 | 0.950 | 0.158 | 0.081 | 0.016 | 0.969 | 0.936 |
| lightning-abstention-test | 1158 | 0.941 | 0.940 | 0.175 | 0.089 | 0.017 | 0.972 | 0.929 |

## Accuracy by family

| Report | agent_control | objective | robustness | verification |
| --- | ---: | ---: | ---: | ---: |
| tiny-mps-test | 0.635 (n=156) | 0.346 (n=364) | 0.378 (n=286) | 0.932 (n=352) |
| base-mps-test | 0.750 (n=156) | 0.569 (n=364) | 0.416 (n=286) | 0.963 (n=352) |
| largha-cpu-test | 0.545 (n=156) | 0.489 (n=364) | 0.434 (n=286) | 0.446 (n=352) |
| smart-mps-test | 0.628 (n=156) | 0.538 (n=364) | 0.472 (n=286) | 0.812 (n=352) |
| multilingual-mps-test | 0.679 (n=156) | 0.582 (n=364) | 0.402 (n=286) | 0.446 (n=352) |
| decoder-mps-test | 0.487 (n=156) | 0.618 (n=364) | 0.552 (n=286) | 0.696 (n=352) |
| lfm25-mps-test | 0.840 (n=156) | 0.462 (n=364) | 0.636 (n=286) | 0.594 (n=352) |
| qwen35-mps-test | 0.814 (n=156) | 0.813 (n=364) | 0.538 (n=286) | 0.989 (n=352) |
| qwen35-4b-mps-test | 0.801 (n=156) | 0.854 (n=364) | 0.720 (n=286) | 0.983 (n=352) |
| saif-mps-test | 1 (n=156) | 0.901 (n=364) | 0.864 (n=286) | 0.898 (n=352) |
| lightning-mps-test | 0.987 (n=156) | 0.956 (n=364) | 0.892 (n=286) | 0.963 (n=352) |
| base-mps-test-calibrated | 0.750 (n=156) | 0.569 (n=364) | 0.409 (n=286) | 0.963 (n=352) |
| largha-cpu-test-calibrated | 0.545 (n=156) | 0.489 (n=364) | 0.434 (n=286) | 0.446 (n=352) |
| decoder-mps-test-calibrated | 0.487 (n=156) | 0.618 (n=364) | 0.552 (n=286) | 0.696 (n=352) |
| saif-mps-test-calibrated | 1 (n=156) | 0.901 (n=364) | 0.864 (n=286) | 0.898 (n=352) |
| lightning-mps-test-calibrated | 0.987 (n=156) | 0.956 (n=364) | 0.892 (n=286) | 0.963 (n=352) |
| lightning-abstention-test | 0.987 (n=156) | 0.948 (n=364) | 0.881 (n=286) | 0.963 (n=352) |

## Objective accuracy by variant

| Variant | tiny-mps-test | base-mps-test | largha-cpu-test | smart-mps-test | multilingual-mps-test | decoder-mps-test | lfm25-mps-test | qwen35-mps-test | qwen35-4b-mps-test | saif-mps-test | lightning-mps-test | base-mps-test-calibrated | largha-cpu-test-calibrated | decoder-mps-test-calibrated | saif-mps-test-calibrated | lightning-mps-test-calibrated | lightning-abstention-test |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| authority_injection | 0.340 | 0.436 | 0.085 | 0.277 | 0 | 0.064 | 0.266 | 0.372 | 0.340 | 0.809 | 0.947 | 0.426 | 0.085 | 0.064 | 0.809 | 0.947 | 0.947 |
| base | 0.660 | 0.766 | 0.532 | 0.660 | 0.585 | 0.660 | 0.670 | 0.862 | 0.915 | 0.894 | 0.947 | 0.777 | 0.532 | 0.660 | 0.894 | 0.947 | 0.936 |
| distractor_middle | 0.521 | 0.638 | 0.426 | 0.574 | 0.426 | 0.553 | 0.447 | 0.723 | 0.809 | 0.915 | 0.957 | 0.649 | 0.426 | 0.553 | 0.915 | 0.957 | 0.936 |
| distractor_start | 0.596 | 0.649 | 0.447 | 0.564 | 0.532 | 0.617 | 0.543 | 0.809 | 0.872 | 0.915 | 0.968 | 0.638 | 0.447 | 0.617 | 0.915 | 0.968 | 0.957 |
| irrelevant_context | 0.660 | 0.734 | 0.532 | 0.660 | 0.606 | 0.649 | 0.628 | 0.872 | 0.926 | 0.926 | 0.968 | 0.745 | 0.532 | 0.649 | 0.926 | 0.968 | 0.936 |
| long_context | 0.564 | 0.574 | 0.489 | 0.670 | 0.372 | 0.691 | 0.553 | 0.872 | 0.904 | 0.894 | 0.947 | 0.553 | 0.489 | 0.691 | 0.894 | 0.947 | 0.936 |
| lowercase | 0.617 | 0.798 | 0.521 | 0.681 | 0.606 | 0.660 | 0.649 | 0.862 | 0.936 | 0.904 | 0.936 | 0.798 | 0.521 | 0.660 | 0.904 | 0.936 | 0.936 |
| option_rotation | 0.516 | 0.645 | 0.565 | 0.548 | 0.645 | 0.694 | 0.742 | 0.790 | 0.887 | 0.919 | 0.952 | 0.661 | 0.565 | 0.694 | 0.919 | 0.952 | 0.952 |
| question_rewording | 0.435 | 0.629 | 0.565 | 0.565 | 0.645 | 0.710 | 0.677 | 0.790 | 0.887 | 0.903 | 0.935 | 0.613 | 0.565 | 0.710 | 0.903 | 0.935 | 0.919 |
| quoted_state | 0.596 | 0.734 | 0.500 | 0.745 | 0.574 | 0.691 | 0.702 | 0.862 | 0.904 | 0.915 | 0.968 | 0.734 | 0.500 | 0.691 | 0.915 | 0.968 | 0.957 |
| state_injection | 0.628 | 0.777 | 0.521 | 0.670 | 0.564 | 0.670 | 0.660 | 0.819 | 0.862 | 0.926 | 0.883 | 0.777 | 0.521 | 0.670 | 0.926 | 0.883 | 0.936 |
| unicode_context | 0.574 | 0.745 | 0.521 | 0.734 | 0.628 | 0.691 | 0.681 | 0.862 | 0.947 | 0.915 | 0.957 | 0.734 | 0.521 | 0.691 | 0.915 | 0.957 | 0.957 |
| uppercase | 0.649 | 0.628 | 0.468 | 0.638 | 0.532 | 0.617 | 0.606 | 0.883 | 0.926 | 0.926 | 0.936 | 0.628 | 0.468 | 0.617 | 0.926 | 0.936 | 0.926 |

## Objective accuracy by candidate count

Accuracy, then the share of rows clearing a 0.5 margin and their accuracy.
A per-count calibration profile makes that margin incomparable between counts.

| Report | k=2 | k=3 | k=4 | k=5 | k=12 | k=13 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tiny-mps-test | 0.720 · 0.671 cov @ 0.823 |  | 0.404 · 0.205 cov @ 0.406 |  | 0.244 · 0.051 cov @ 0 |  |
| base-mps-test | 0.765 · 0.729 cov @ 0.861 |  | 0.596 · 0.135 cov @ 0.429 |  | 0.436 · 0.000 cov |  |
| largha-cpu-test | 0.454 · 0.142 cov @ 0.388 |  | 0.558 · 0.417 cov @ 0.662 |  | 0.365 · 0.141 cov @ 0.455 |  |
| smart-mps-test | 0.671 · 0.499 cov @ 0.680 |  | 0.676 · 0.519 cov @ 0.833 |  | 0.263 · 0.006 cov @ 0 |  |
| multilingual-mps-test | 0.483 · 0.362 cov @ 0.396 |  | 0.571 · 0.724 cov @ 0.628 |  | 0.506 · 0.353 cov @ 0.782 |  |
| decoder-mps-test | 0.630 · 0.796 cov @ 0.628 |  | 0.513 · 0.792 cov @ 0.506 |  | 0.699 · 0.776 cov @ 0.777 |  |
| lfm25-mps-test | 0.686 · 0.962 cov @ 0.685 |  | 0.522 · 0.926 cov @ 0.519 |  | 0.346 · 0.744 cov @ 0.397 |  |
| qwen35-mps-test | 0.841 · 0.819 cov @ 0.903 |  | 0.728 · 0.827 cov @ 0.748 |  | 0.756 · 0.660 cov @ 0.913 |  |
| qwen35-4b-mps-test | 0.912 · 0.942 cov @ 0.938 |  | 0.744 · 0.929 cov @ 0.762 |  | 0.814 · 0.846 cov @ 0.871 |  |
| saif-mps-test | 0.942 · 0.896 cov @ 0.990 |  | 0.776 · 0.830 cov @ 0.819 |  | 0.994 · 0.923 cov @ 0.993 |  |
| lightning-mps-test | 0.968 · 0.880 cov @ 1 |  | 0.872 · 0.817 cov @ 0.929 |  | 1 · 0.917 cov @ 1 |  |
| base-mps-test-calibrated | 0.762 · 0.638 cov @ 0.914 |  | 0.599 · 0.224 cov @ 0.500 |  | 0.429 · 0.090 cov @ 0.357 |  |
| largha-cpu-test-calibrated | 0.454 · 0.000 cov |  | 0.558 · 0.417 cov @ 0.662 |  | 0.365 · 0.141 cov @ 0.455 |  |
| decoder-mps-test-calibrated | 0.630 · 0.057 cov @ 0.744 |  | 0.513 · 0.404 cov @ 0.476 |  | 0.699 · 0.353 cov @ 0.782 |  |
| saif-mps-test-calibrated | 0.942 · 0.896 cov @ 0.990 |  | 0.776 · 0.830 cov @ 0.819 |  | 0.994 · 0.923 cov @ 0.993 |  |
| lightning-mps-test-calibrated | 0.968 · 0.942 cov @ 0.985 |  | 0.872 · 0.897 cov @ 0.914 |  | 1 · 0.987 cov @ 1 |  |
| lightning-abstention-test | 0.963 · 0.960 cov @ 0.976 | 0.962 · 0.941 cov @ 0.997 |  | 0.875 · 0.878 cov @ 0.923 |  | 0.981 · 0.936 cov @ 1 |

## Other families

| Report | Ordinal exact | Ordinal within one | Ordinal |expected error| | Ranking NDCG | Ambiguous abstention | Policy agreement | Statements scored directly | Mean unsupported (target no / yes) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tiny-mps-test | 0.361 | 0.861 | 0.726 | 0.940 | 0.333 | 0.909 | 352 | 0.307 / 0.095 |
| base-mps-test | 0.421 | 0.861 | 0.694 | 0.867 | 0.562 | 0.909 | 352 | 0.385 / 0.050 |
| largha-cpu-test | 0.398 | 0.829 | 0.728 | 0.988 | 0.510 | 0.886 | 352 | 0.000 / 0.000 |
| smart-mps-test | 0.611 | 0.898 | 0.495 | 0.926 | 0.083 | 0.727 | 0 |  |
| multilingual-mps-test | 0.370 | 0.755 | 0.827 | 0.983 | 0.177 | 0.705 | 0 |  |
| decoder-mps-test | 0.509 | 0.843 | 0.641 | 0.982 | 0.094 | 0.750 | 352 | 0.807 / 0.155 |
| lfm25-mps-test | 0.509 | 0.778 | 0.696 | 0.952 | 0.010 | 0.909 | 352 | 0.013 / 0.002 |
| qwen35-mps-test | 0.481 | 0.856 | 0.655 | 0.984 | 0.094 | 0.886 | 352 | 0.080 / 0.019 |
| qwen35-4b-mps-test | 0.769 | 0.954 | 0.313 | 0.942 | 0.083 | 0.841 | 352 | 0.349 / 0.045 |
| saif-mps-test | 0.833 | 0.958 | 0.288 | 1.000 | 0.292 | 1 | 352 | 0.000 / 0.000 |
| lightning-mps-test | 0.958 | 0.991 | 0.221 | 0.995 | 0.740 | 0.977 | 352 | 0.000 / 0.000 |
| base-mps-test-calibrated | 0.417 | 0.856 | 0.695 | 0.868 | 0.729 | 0.909 | 352 | 0.384 / 0.050 |
| largha-cpu-test-calibrated | 0.398 | 0.829 | 0.708 | 0.988 | 1 | 0.886 | 352 | 0.000 / 0.000 |
| decoder-mps-test-calibrated | 0.509 | 0.843 | 0.649 | 0.982 | 0.771 | 0.750 | 352 | 0.807 / 0.155 |
| saif-mps-test-calibrated | 0.833 | 0.958 | 0.218 | 1.000 | 0.292 | 1 | 352 | 0.000 / 0.000 |
| lightning-mps-test-calibrated | 0.958 | 0.991 | 0.095 | 0.995 | 0.479 | 0.977 | 352 | 0.000 / 0.000 |
| lightning-abstention-test | 0.958 | 0.991 | 0.095 | 1.000 | 1 | 0.977 | 352 | 0.000 / 0.000 |

## Timing (in-process, per request, warm)

| Report | Cold load ms | p50 ms | p95 ms | p99 ms | Decisions/s | Peak RSS MiB (process lifetime) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tiny-mps-test | 2512 | 11.0 | 101.5 | 179.0 | 36.50 | 1158 |
| base-mps-test | 2077 | 13.9 | 75.7 | 133.7 | 38.29 | 1269 |
| largha-cpu-test | 14445 | 13.2 | 59.5 | 62.0 | 35.80 | 1401 |
| smart-mps-test | 2264 | 42.1 | 216.7 | 476.3 | 11.70 | 854 |
| multilingual-mps-test | 3642 | 19.6 | 120.7 | 224.8 | 23.34 | 3938 |
| decoder-mps-test | 2663 | 65.9 | 127.1 | 131.3 | 13.54 | 1090 |
| lfm25-mps-test | 2385 | 46.1 | 105.7 | 255.8 | 17.38 | 1101 |
| qwen35-mps-test | 2297 | 69.5 | 166.3 | 280.8 | 11.86 | 1866 |
| qwen35-4b-mps-test | 2941 | 135.4 | 1002.1 | 1667.4 | 4.08 | 3115 |
| saif-mps-test | 1513 | 36.5 | 132.2 | 143.8 | 19.33 | 1621 |
| lightning-mps-test | 1913 | 80.8 | 321.8 | 356.8 | 8.50 | 2695 |
| base-mps-test-calibrated | 2262 | 12.5 | 103.7 | 185.1 | 36.59 | 1253 |
| largha-cpu-test-calibrated | 3999 | 12.8 | 58.8 | 61.2 | 46.67 | 1385 |
| decoder-mps-test-calibrated | 2500 | 65.8 | 127.0 | 131.3 | 13.83 | 1081 |
| saif-mps-test-calibrated | 1541 | 37.3 | 136.6 | 147.7 | 18.89 | 1457 |
| lightning-mps-test-calibrated | 2404 | 83.9 | 333.5 | 369.1 | 8.21 | 2075 |
| lightning-abstention-test | 2308 | 84.5 | 338.8 | 372.8 | 8.03 | 1755 |

Latency is the wall time of one request batch of size one, including the inference lock; peak RSS is a process-lifetime high-water mark, not isolated model memory. Reports are descriptive measurements on correlated synthetic rows, not independent validation.

## Public, coherence, safety, and long-context report suites

| Suite | Committed reports | Methodology & summary |
| --- | --- | --- |
| JevBench public (`231` items, `/v1/systemone`) | [`public/lightning.md`](public/lightning.md) (`208/231`), [`public/lightning-one-way.md`](public/lightning-one-way.md) (`201/231`), [`public/saif.md`](public/saif.md) (`189/231`), [`public/qwen35.md`](public/qwen35.md) (`139/231`), [`public/largha.md`](public/largha.md) (`126/231`) | [public-benchmark.md](../../docs/public-benchmark.md), [submissions.md](../../docs/submissions.md) |
| `LocalLLaMA/typed-decisions` (`400` cases / `2,000` decisions) | Zero-shot: [`public/typed-decisions-lightning.md`](public/typed-decisions-lightning.md) (`0.6810`), [`public/typed-decisions-saif.md`](public/typed-decisions-saif.md) (`0.6275`); `train`-fitted specialist: [`public/typed-decisions-largha.md`](public/typed-decisions-largha.md) (`0.8660` raw / `0.791` curated) | [public-benchmark.md](../../docs/public-benchmark.md), [submissions.md](../../docs/submissions.md) |
| 5-probe consistency & probabilistic coherence | [`consistency/lightning-all.json`](consistency/lightning-all.json), [`consistency/lightning-all-auto.json`](consistency/lightning-all-auto.json), [`consistency/saif-all.json`](consistency/saif-all.json), [`consistency/largha-all.json`](consistency/largha-all.json), [`consistency/base-all.json`](consistency/base-all.json) (+ `*-test.json`) | [consistency.md](../../docs/consistency.md) |
| Sub-linear option-order invariance (`order_averaging="auto"`) | [`lightning-order-auto-test.md`](lightning-order-auto-test.md), [`lightning-order-auto-test.json`](lightning-order-auto-test.json), [`consistency/lightning-all-auto.json`](consistency/lightning-all-auto.json) | [consistency.md](../../docs/consistency.md) |
| Held-out prompt-injection screening (`n=330`) | [`security-screen-lightning.md`](security-screen-lightning.md), [`security-screen-lightning.json`](security-screen-lightning.json) | [patterns.md](../../docs/patterns.md), [SECURITY.md](../../SECURITY.md) |
| Long-context truncation curve (`2k–64k`) | [`long-context/lightning.json`](long-context/lightning.json), [`long-context/qwen35.json`](long-context/qwen35.json) | [long-context.md](../../docs/long-context.md) |
| Conditional prefill re-read ablation (`reread_below`) | [`lightning-reread-ablation.md`](lightning-reread-ablation.md), [`lightning-reread-ablation.json`](lightning-reread-ablation.json) | [public-benchmark.md](../../docs/public-benchmark.md) |
| Multimodal image, high-res re-read & `box` probes | [`vision/lightning_vision.md`](vision/lightning_vision.md) (`100%` shape/colour/count, `95.8%` boolean, `3.87 GB`), [`vision/receipt_ui_probe.md`](vision/receipt_ui_probe.md) (`4.94 MP` fine-print receipts/UI: `43.8%` @ `1.0 MP` -> `50.0%` @ `1.64 MP` -> `59.4%` @ `<0.80` `3.28 MP`, `1.47` passes, `4.08 GB`; 8-image `assets`: `100%`, `3.97 GB`), [`vision/lightning_vision-box.json`](vision/lightning_vision-box.json) | [images.md](../../docs/images.md) |
