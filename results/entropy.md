# GPU entropy reduction

![Median and p95 latency for synthetic FP32 tensors](latency.svg)

| Implementation | p50 (µs) | p95 (µs) |
| --- | ---: | ---: |
| PyTorch | 87.04 | 95.04 |
| Triton | 9.12 | 10.24 |

The ratio of PyTorch to Triton median latency was 9.544×. The largest absolute difference from the solver on the parity cases was 2.384e-07 bits.

The timer covers the reduction on resident tensors. Serving also requires generation, parsing and data movement. Those costs are outside this measurement.
