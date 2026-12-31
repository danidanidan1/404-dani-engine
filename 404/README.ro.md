# Motorul 404 Dani

[English](README.md) | **Română**

Rulează **Qwen4 35B A3B**, un model AI mare, pe **o singură placă RTX 3070 cu 8 GB**, de vreo 2 până la 4 ori mai
repede decât mergea la noi la început. Totul rulează pe calculatorul tău: fără cont, fără cloud, fără să plătești pe întrebare.

E o copie reglată a proiectului [Strata](https://github.com/Niko1221/Strata) v0.2.45, făcut de Niko1221 și de cei care contribuie la Strata.
**Strata a făcut partea grea.** Noi am adăugat mai ales formatul potrivit de fișier și setările potrivite, plus câteva
schimbări în cod. Numele e un salut către [404 engine](https://github.com/junkgpulab/404-engine); i-am citit ideile, dar
nu am folosit nimic din codul lui.

## Cât de repede merge

Tokeni pe secundă (un token e cam trei sferturi dintr-un cuvânt). Medii din mai multe rulări, context 64k, temperatură 0.

| | La început | Acum | |
|---|---|---|---|
| Poveste | 59 | **137** | de 2,3 ori |
| Explicație | 62 | **164** | de 2,6 ori |
| Cod nou | 55 | **184** | de 3,3 ori |
| Editarea unui fișier | 80 | **320** | de 4 ori |

PC-ul: RTX 3070 8 GB, două Xeon E5-2680 v4 (28 de nuclee), 32 GB DDR4-2400, Windows 11. La tine cifrele vor fi altele.
„La început” înseamnă Strata cu fișierul ei `Compact` și setările de atunci; „acum” e fișierul GSQ-RCO IQ2_S al aceluiași model
(o variantă necenzurată), cu tot ce scrie mai jos. Tabelul compară deci două configurații întregi, nu două versiuni de cod.

Ce am mai verificat: 167 de răspunsuri la rând fără nicio eroare, un test mic cu calcule, întrebări, cod și editări
(totul corect) și cinci informații regăsite într-o conversație de 44.000 de tokeni.

## Cum funcționează, pe înțelesul tuturor

Modelul are 10.240 de bucăți mici, numite experți, și la fiecare cuvânt îi trebuie doar câțiva. Toți nu încap în 8 GB.

1. **Experții cei mai folosiți stau pe placa video**, cam 4.800. Motorul urmărește mereu de care are nevoie conversația
   și îi schimbă din mers.
2. **Restul stau în memoria RAM.** Se ocupă procesorul de ei sau sunt copiați pe placă, când e mai rapid așa.
3. **Ghicește înainte.** O parte mică a modelului propune cuvintele următoare, iar modelul mare le verifică pe toate
   odată. Ce a ghicit bine e viteză câștigată, ce a ghicit greșit se aruncă, deci răspunsul rămâne al modelului mare.
4. **Copiază ce există deja.** Când ceri o schimbare mică într-un fișier, aproape tot răspunsul e deja în întrebarea ta.
   Motorul propune bucăți întregi din el. De aceea editarea e cea mai rapidă.

## De ce ai nevoie

- Windows 11, o placă NVIDIA din seria RTX 30 cu 8 GB (am testat doar RTX 3070) și un driver recent
- 32 GB RAM, cam 45 GB liberi pe disc cât pregătești modelul (cam 27 GB după aceea) și un SSD pentru model
- Python 3.12 cu pachetele din `terminal/requirements.txt`
- Ca să compilezi motorul: Visual Studio Build Tools (C++), CUDA Toolkit 12.9, CMake și Ninja

Aici nu găsești un program gata făcut și nici modelul.

## Pas cu pas

Căile de mai jos folosesc `C:\404`; poți alege altele.

**1. Descarcă proiectul**

```powershell
git clone https://github.com/danidanidan1/404-dani-engine.git C:\404\404-dani-engine
```

**2. Compilează motorul** din „x64 Native Tools Command Prompt”. Partea pentru placa video durează mult: las-o să lucreze.

```bat
cd C:\404\404-dani-engine
cmake -G Ninja -S engine -B C:\404\build -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON -DCMAKE_CUDA_ARCHITECTURES=86-real -DSTRATA_GEOMETRY=q4_lite
cmake --build C:\404\build --target strata -j 8
```

`86-real` înseamnă seria RTX 30. Pune `strata.exe` în `C:\404\engine`, împreună cu `cublas64_12.dll`, `cublasLt64_12.dll`
și `cudart64_12.dll` din folderul `bin` al CUDA Toolkit. (Noi am compilat pentru 61 și 86 împreună, pentru o a doua placă, mai veche.)

**3. Descarcă modelul** în `C:\404\download`: ambele părți din `Qwen4-35B-A3B-GSQ-RCO-IQ2_S`, de la
[ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (13,4 GB, plus partea 2, un tabel de vreo 11 GB
numit PLE). Citește acolo licența modelului.

**4. Pregătește-l** (câteva minute). Doar aranjează fișierul pentru motor; calitatea rămâne aceeași.

```powershell
cd C:\404\404-dani-engine\terminal
$gguf = 'C:\404\download\Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf'
python tools/qwen4_split_gguf.py --gguf $gguf --out C:\404\model\trunk40.gguf
python tools/iq_pack.py --gguf C:\404\model\trunk40.gguf --out C:\404\model\pack --compat-bf16 --direct-native
python tools/qwen4_mtp_rt.py --gguf $gguf --out C:\404\model\mtp --experts native
copy data\draft_vocab.bin C:\404\model\mtp\
```

**5. Profilul experților.** `profile.bin` îi spune motorului ce experți să pună primii pe placă. Noi l-am folosit pe cel
instalat de [Strata](https://github.com/Niko1221/Strata) cu modelul `Compact` (în folderul lui de modele, `packs\qwen4-35b-a3b\...\profile.bin`).

**6. Setările tale.** Copiază `404\settings.example.json` ca `404\settings.json` și pune acolo căile tale. `ple` e partea 2
a descărcării.

**7. Pornește-l**

```powershell
python 404\start.py --dry-run     # verifică dacă toate fișierele sunt la locul lor
python 404\start.py               # pornește și deschide http://127.0.0.1:8091
```

Îl poți folosi doar de pe calculatorul tău. Îl oprești închizând fereastra sau cu Ctrl+C.

## Fișierul de setări

| Nume | Ce face |
|---|---|
| `context` | Cât ține minte: `64k` e bun de început, maximum `256k`. Mai mult înseamnă mai multă memorie video și mai puțină viteză în conversații lungi |
| `expert_slots` | Câți experți ține cel mult pe placă. `5000` umple 8 GB. Cu `0` alege motorul: așa pui pe alte plăci |
| `vram_reserve_mib` | Câtă memorie video rămâne liberă. `0` e cel mai rapid; **pune `400` dacă se blochează** sau dacă sacadează ecranul |
| `workers` | Fire de procesor. `0` = toate nucleele reale minus unul |
| `gpu` | Gol = prima placă. Dacă ai mai multe, pune codul din `nvidia-smi -L` |

## La ce folosesc comutatoarele

Le pune `start.py` în locul tău. Schimbă viteza, nu modelul.

| Comutator | Ce înseamnă |
|---|---|
| `--spec 8`, `--lookup-max-t 14`, `--lookup-sizes 10,14` | Ghicește până la 8 cuvinte înainte, copiază până la 14 din text |
| `--adapt-every 1 --adapt-swaps 192 --adapt-decay 0.92` | După fiecare pas verifică ce experți trebuie și îi schimbă repede |
| `--kv int8` | Memoria conversației ocupă mai puțin, deci încap mai mulți experți |
| `STRATA_SPEC_COST`, `STRATA_SPEC_SHAPE`*, `STRATA_LOOKUP_SKIP_DRAFT`* | Alege de fiecare dată cât merită să ghicească înainte |
| `STRATA_RTX30_Q4`, `STRATA_RTX30_Q4_EXACT` | Calcule mai rapide, pe care Strata le lasă oprite pe seria RTX 30 |
| `STRATA_PCIE_...`, `STRATA_ZERO_COPY_COMBINE` | Copiază experți pe placă în timp ce aceasta calculează deja |
| `STRATA_MTP_2TIER_VOCAB`, `STRATA_HC_...` | Un ajutor mai ușor și câteva părți mici ale modelului, făcute mai rapide |

\* adăugate de noi

## Ce am schimbat în cod

Totul e oprit până îl pornești, în 8 commituri peste Strata `233fe3b`.

- **Folosim:** cele două comutatoare marcate mai sus și cod AVX2 mai rapid pentru procesor, cu exact aceleași rezultate.
- **Merge, dar la noi n-a ajutat:** experți pe o a doua placă NVIDIA, mai veche (cu GTX 1050 Ti a mers mai încet),
  `STRATA_ROUTE_MEMORY`, `STRATA_HYBRID_HITS`, `STRATA_RTX30_Q4_MTP_TREE`. Le lăsăm aici, ca să nu le ia nimeni de la zero.

## Folosește-l din alte programe

Adresa `http://127.0.0.1:8091/v1` folosește formatul OpenAI. Pentru Claude Code pune `ANTHROPIC_BASE_URL` pe
`http://127.0.0.1:8091` (fără `/v1`), orice text la `ANTHROPIC_AUTH_TOKEN`, iar la `ANTHROPIC_MODEL` numele de la `/v1/models`.
Lasă programul să-ți ceară voie înainte să schimbe fișiere sau să ruleze comenzi: un model local mai și greșește.

## Dacă ceva nu merge

| Ce vezi | Ce faci |
|---|---|
| „These files are missing” | Lista îți arată ce cale din `settings.json` e greșită |
| Se oprește la pornire | Citește sfârșitul fișierului `404\run\engine.log`. De multe ori placa e plină: închide jocurile și pune `vram_reserve_mib` pe 400 |
| Foarte încet, câțiva tokeni pe secundă | Windows a mutat memoria video în RAM. Închide alte programe și pune `vram_reserve_mib` pe 400 |
| „Port 8091 is in use” | Rulează deja, sau schimbă `port` |
| Primele cuvinte vin greu | Întâi îți citește textul, la noi cu vreo 1.700 de tokeni pe secundă |

## Limitele, sincer

- La text nou nu ajunge la 300 de tokeni pe secundă pe placa asta. Cam jumătate din model nu încape, iar memoria RAM e lentă.
- Nu-l ține pornit lângă un joc sau o randare: ocupă toată placa.
- E testat pe un singur calculator. Pașii de compilare și pregătire sunt cei rulați de noi, scriși aici cu căi generale.
- Pentru proiectul original, ajutor și actualizări mergi la [Strata](https://github.com/Niko1221/Strata).

## Licență

MIT, ca Strata: vezi [LICENSE](../LICENSE) și [notices](../notices). Modelul are licența lui. Făcut cu ajutor de la AI (Claude).
