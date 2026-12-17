# GPT-OSS-20B | Short-answer adaptation

Training used 256 GSM8K examples. The base has 20,914,757,184 parameters. Only the 7,962,624 attention adapter parameters were trainable.

![Training loss and gradient norm averaged over four updates](training.svg)

The first four updates averaged 1.1493 loss and the last four averaged 0.5829. The adapter changed and its saved parameters matched after reload.

## Held-out answers

![Answer coverage and correctness on two evaluation sets](transfer.svg)

| Set | N | Base correct | LoRA correct | Base unparsed | LoRA unparsed | Gained | Lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GSM8K | 64 | 60 | 51 | 0 | 2 | 3 | 12 |
| AIMO3 | 10 | 0 | 0 | 10 | 8 | 0 | 0 |

Both conditions use a final-channel prefix and greedy decoding with a 256-token cap. The ten AIMO3 questions are a separate transfer check. Neither set measures leaderboard accuracy.
