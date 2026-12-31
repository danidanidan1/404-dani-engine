# 404 Dani engine

**English** | [Română](README.ro.md)

Runs **Qwen4 35B A3B**, a large AI model, on **one RTX 3070 with 8 GB**, about 2 to 4 times faster than the same
engine as we first installed it. Everything runs on your own PC: no account, no cloud, no cost per question.

It is a tuned copy of [Strata](https://github.com/Niko1221/Strata) v0.2.45 by Niko1221 and the Strata contributors.
**Strata did the big work.** What we added is mostly the right file format and the right settings, plus a few changes
in the code. The name is a nod to the [404 engine](https://github.com/junkgpulab/404-engine); we read its ideas and
used none of its code.

## How fast

Tokens per second (a token is about three quarters of a word). Means of repeated runs, 64k context, temperature 0.

| | At the start | Now | |
|---|---|---|---|
| Story | 59 | **137** | 2.3 x |
| Explanation | 62 | **164** | 2.6 x |
| New code | 55 | **184** | 3.3 x |
| Editing a file | 80 | **320** | 4 x |

PC: RTX 3070 8 GB, two Xeon E5-2680 v4 (28 cores), 32 GB DDR4-2400, Windows 11. Your numbers will be different.
"At the start" is Strata with its `Compact` file and the settings we had then; "now" is the GSQ-RCO IQ2_S file of the same model
(an uncensored variant) with everything below. So the table compares two complete setups, not two versions of the code.

What was checked besides speed: 167 answers in a row without an error, a small test with sums, facts, code and edits
(all right), and five facts found again in a chat of 44,000 tokens.

## How it works, in simple words

The model has 10,240 small parts, called experts, and needs only a few of them for each word. They do not all fit in 8 GB.

1. **The most used experts live on the graphics card**, about 4,800 of them. The engine keeps watching which ones the
   conversation needs and swaps them in.
2. **The rest stay in normal RAM.** The processor works on those, or they are copied to the card when that is faster.
3. **It guesses ahead.** A small helper in the model proposes the next words and the big model checks them all in one go.
   Right guesses are free speed; wrong ones are thrown away, so the answer stays the one the big model gives.
4. **It copies what is already there.** When you ask for a small change in a file, most of the answer is in your
   question. The engine proposes whole pieces of it. That is why editing is the fastest.

## What you need

- Windows 11, an NVIDIA card of the RTX 30 series with 8 GB (only an RTX 3070 was tested), a current driver
- 32 GB of RAM, about 45 GB of free disk space while preparing (about 27 GB afterwards), an SSD for the model
- Python 3.12 with the packages in `terminal/requirements.txt`
- To build the engine yourself: Visual Studio Build Tools (C++), the CUDA Toolkit 12.9, CMake and Ninja

There is no ready-made program and no model in this repository.

## Step by step

The paths use `C:\404`; choose your own.

**1. Get this repository**

```powershell
git clone https://github.com/danidanidan1/404-dani-engine.git C:\404\404-dani-engine
```

**2. Build the engine** in the "x64 Native Tools Command Prompt". The graphics card part takes long: let it work.

```bat
cd C:\404\404-dani-engine
cmake -G Ninja -S engine -B C:\404\build -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON -DCMAKE_CUDA_ARCHITECTURES=86-real -DSTRATA_GEOMETRY=q4_lite
cmake --build C:\404\build --target strata -j 8
```

`86-real` is the RTX 30 series. Put `strata.exe` in `C:\404\engine` together with `cublas64_12.dll`, `cublasLt64_12.dll`
and `cudart64_12.dll` from the `bin` folder of the CUDA Toolkit. (We built with 61 and 86 together, for a second older card.)

**3. Download the model** to `C:\404\download`: both parts of
`Qwen4-35B-A3B-GSQ-RCO-IQ2_S` from [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
(13.4 GB, and part 2 with a table of about 11 GB called PLE). Read the model's licence there.

**4. Prepare it** (a few minutes). This only sorts the file for the engine; the quality stays the same.

```powershell
cd C:\404\404-dani-engine\terminal
$gguf = 'C:\404\download\Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf'
python tools/qwen4_split_gguf.py --gguf $gguf --out C:\404\model\trunk40.gguf
python tools/iq_pack.py --gguf C:\404\model\trunk40.gguf --out C:\404\model\pack --compat-bf16 --direct-native
python tools/qwen4_mtp_rt.py --gguf $gguf --out C:\404\model\mtp --experts native
copy data\draft_vocab.bin C:\404\model\mtp\
```

**5. The expert profile.** `profile.bin` tells the engine which experts to put on the card first. We used the one that
[Strata](https://github.com/Niko1221/Strata) installs with its model `Compact` (in its model folder, `packs\qwen4-35b-a3b\...\profile.bin`).

**6. Your settings.** Copy `404\settings.example.json` to `404\settings.json` and put your paths in it. `ple` is part 2 of
the download.

**7. Start**

```powershell
python 404\start.py --dry-run     # checks that every file is there
python 404\start.py               # starts and opens http://127.0.0.1:8091
```

It listens only on your own PC. Close the window or press Ctrl+C to stop it.

## The settings file

| Name | What it does |
|---|---|
| `context` | How much it remembers: `64k` is a good start, up to `256k`. More costs graphics memory and speed in long chats |
| `expert_slots` | How many experts to keep on the card at most. `5000` fills 8 GB. `0` lets the engine choose: use that on other cards |
| `vram_reserve_mib` | Graphics memory left free. `0` is the fastest; **use `400` if it crashes** or your screen stutters |
| `workers` | Processor threads. `0` = all real cores minus one |
| `gpu` | Empty = the first card. With several cards, the id from `nvidia-smi -L` |

## Why these switches

`start.py` sets them for you. They change the speed, not the model.

| Switch | Meaning |
|---|---|
| `--spec 8`, `--lookup-max-t 14`, `--lookup-sizes 10,14` | Guess up to 8 words ahead, copy up to 14 from the text |
| `--adapt-every 1 --adapt-swaps 192 --adapt-decay 0.92` | Check after every step which experts are needed and swap quickly |
| `--kv int8` | The memory of the conversation takes less room, so more experts fit |
| `STRATA_SPEC_COST`, `STRATA_SPEC_SHAPE`*, `STRATA_LOOKUP_SKIP_DRAFT`* | Choose each time how far guessing ahead pays off |
| `STRATA_RTX30_Q4`, `STRATA_RTX30_Q4_EXACT` | Faster calculations that Strata leaves off on the RTX 30 series |
| `STRATA_PCIE_...`, `STRATA_ZERO_COPY_COMBINE` | Copy experts to the card while it is already calculating |
| `STRATA_MTP_2TIER_VOCAB`, `STRATA_HC_...` | A cheaper helper, and faster small parts of the model |

\* added by us

## What we changed in the code

All of it is off until switched on, in 8 commits on top of Strata `233fe3b`.

- **In use:** the two switches marked above, and faster AVX2 processor code with exactly the same results.
- **Works, but did not help here:** experts on a second, older NVIDIA card (a GTX 1050 Ti made it slower),
  `STRATA_ROUTE_MEMORY`, `STRATA_HYBRID_HITS`, `STRATA_RTX30_Q4_MTP_TREE`. We leave them in so that nobody has to try them from zero.

## Use it from other programs

The address `http://127.0.0.1:8091/v1` speaks the OpenAI format. For Claude Code set `ANTHROPIC_BASE_URL` to
`http://127.0.0.1:8091` (without `/v1`), any text as `ANTHROPIC_AUTH_TOKEN`, and the name shown at `/v1/models` as `ANTHROPIC_MODEL`.
Let such a program ask before it changes files or runs commands: a local model makes mistakes.

## If something goes wrong

| What you see | What to do |
|---|---|
| "These files are missing" | The list shows which path in `settings.json` is wrong |
| It stops while starting | Read the end of `404\run\engine.log`. Often the card is full: close games and set `vram_reserve_mib` to 400 |
| Very slow, a few tokens per second | Windows moved graphics memory to RAM. Close other programs, set `vram_reserve_mib` to 400 |
| "Port 8091 is in use" | It is already running, or change `port` |
| Slow at the first words | It reads your text first, about 1,700 tokens per second here |

## Limits, honestly

- New text does not reach 300 tokens per second on this card. About half of the model does not fit, and RAM is slow.
- Do not run it next to a game or a video render: it takes the whole card.
- Only tested on one PC. The steps for building and preparing are the ones we ran, written here with general paths.
- For the original project, help and updates go to [Strata](https://github.com/Niko1221/Strata).

## Licence

MIT, like Strata: see [LICENSE](../LICENSE) and [notices](../notices). The model has its own licence. Built with help from AI (Claude).
