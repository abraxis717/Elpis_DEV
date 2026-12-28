# Training on Ouroboros (R21)

Declared profile (`--hardware ouroboros`): 64 GiB host RAM, no swap; RTX PRO 4000 Blackwell 24 GiB (cuda:0, bf16);
RTX 2080 SUPER 8 GiB (cuda:1, no bf16); workspace `/mnt/primesauce`. Cards are never pooled: the primary alone runs
the model. `--hardware auto` uses what the process actually sees; a declared profile is only used for `--plan-only` /
`--dry-run`.

**Not qualified:** nothing has run on a GPU. Treat the estimates as upper bounds and the CUDA path as untested: start
with a short run (`--max-steps 20 --steps-scale 0.001`), watch `nvidia-smi`, then scale up.

## Memory estimates (upper bounds; 4 events per byte, 64-byte chunks)

| preset | GPU, adamw | GPU, adafactor / offload | CPU only (host) |
|---|---|---|---|
| 200m | 10.8 GiB, 8 streams | 9.2 GiB | 12.4 GiB |
| 500m | 17.5 GiB, 8 streams | 13.4 GiB | 18.5 GiB |
| 1b | 20.3 GiB, 2 streams (accumulate 4) | 20.8 GiB, 8 streams | 28.9 GiB |
| 4b | 67 GiB: does not fit | 34.5 GiB: does not fit | adafactor 51 GiB fits; adamw does not |

4B needs more hardware than this machine (about 40 GiB of accelerator memory with a compressed optimizer, more with
AdamW); CPU training of 4B fits in memory but its throughput is unqualified and likely impractical. Weights alone:
0.75 / 1.9 / 3.7 / 14.9 GiB (FP32). Each checkpoint holds weights plus optimizer state (AdamW: about 3x the weights);
keep `--keep` checkpoints on the development disk, not the system disk.

## Commands

```bash
cd Elpis_PyTorch
./train_elpis_200m.sh --hardware auto --dataset /mnt/primesauce/datasets/corpus \
    --output-dir /mnt/primesauce/Elpis_Training/200M
./train_elpis_500m.sh --dataset /mnt/primesauce/datasets/corpus --output-dir /mnt/primesauce/Elpis_Training/500M
./train_elpis_1b.sh --optimizer adafactor --dataset /mnt/primesauce/datasets/corpus \
    --output-dir /mnt/primesauce/Elpis_Training/1B
./train_elpis_4b.sh --plan-only --hardware ouroboros
```

Stage 0 (the frozen reference, about 20 minutes on one CPU core) runs automatically the first time and is stored in
`OUTPUT_DIR/native/`; reuse it with `--native`. Resume with the same command plus `--resume`.

## Secondary card

`--device cuda:1 --precision fp32` is estimated to hold 200M with 4 streams (7.5 GiB with AdamW, 5.9 GiB with
adafactor), which the harness chooses by itself (the AdamW margin is small). It is not used together with the primary.
