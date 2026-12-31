# 404 Dani engine

A tuned copy of [Strata](https://github.com/Niko1221/Strata) v0.2.45 by Niko1221 and the Strata contributors, for running
Qwen4 35B A3B on one RTX 3070 (8 GB) with the rest of the model in normal RAM. **Strata did the big work; this copy adds
a few changes and, above all, the settings that turned out fastest on this PC.** Same licence: MIT, see `LICENSE`.
The name is a nod to the [404 engine](https://github.com/junkgpulab/404-engine), whose ideas we read; none of its code is in here.

## Measured

RTX 3070 8 GB, 2x Xeon E5-2680 v4, 32 GB DDR4-2400, Windows 11, 64k context, temperature 0. Tokens per second,
means of repeated runs. The start used the Compact `.strata` file; the end uses a GGUF (GSQ-RCO-IQ2_S, 13.4 GB) of the same model.

| | Strata as installed | This setup |
|---|---|---|
| Story | 59 | 137 |
| Explanation | 62 | 164 |
| New code | 55 | 184 |
| File edit | 80 | 320 |

File edits are fast because most of the answer is copied from the prompt. Expect other numbers on other PCs.
Most of the gain comes from the file format and the settings, not from our code changes.

## Settings

Arguments: `--pool-workers 27 --spec 8 --adapt-every 1 --adapt-swaps 192 --adapt-decay 0.92 --expert-cache 5000
--vram-reserve-mib 0 --lookup-max-t 14 --lookup-sizes 10,14 --kv int8` (27 = processor cores minus one;
5000 experts and 0 MiB reserve fill the card completely, use `--vram-reserve-mib 400` if it crashes).

Environment: `STRATA_SPEC_COST=1 STRATA_RTX30_Q4=1 STRATA_RTX30_Q4_EXACT=1 STRATA_PCIE_FETCH_OVERLAP=1
STRATA_PCIE_MIN1=1 STRATA_MTP_2TIER_VOCAB=1 STRATA_SPEC_SHAPE=2 STRATA_LOOKUP_SKIP_DRAFT=12 STRATA_HC_Q8_FAST=2
STRATA_PCIE_OVERLAP_CTAS=8 STRATA_HC_SOA128=1 STRATA_ZERO_COPY_COMBINE=1`

## Our changes (all off unless switched on)

- `STRATA_SPEC_SHAPE`, `STRATA_LOOKUP_SKIP_DRAFT`: better choice of how many tokens to guess per step. In use.
- Q4S experts on a second NVIDIA card, with a fix for experts of different sizes. Works; a GTX 1050 Ti made it slower.
- `STRATA_ROUTE_MEMORY`, `STRATA_HYBRID_HITS`, `STRATA_RTX30_Q4_MTP_TREE`: exact, but no gain here. Kept for others to try.
- AVX2 versions of a few processor kernels, bit for bit the same results.

No model is included. Built with help from AI (Claude).
