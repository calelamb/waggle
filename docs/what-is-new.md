# What is new about Waggle, and what isn't

*Searched on 22 December 2026: about 50 web searches and 30 GitHub searches for the Pico lab's ideas, and a second pass for Waggle 0.1's own claims.*

**Not finding something is not a proof.** Search found little for most of our words, papers behind paywalls were not read, and products don't publish how they work. The honest sentence is "we know of no other framework that does this", with this page behind it.

How well a source was read: **[R]** abstract or README read. **[S]** only the search engine's summary. **[N]** read for the Pico lab's earlier notes.

## 0. What Waggle 0.1 claims

Every part of Waggle exists somewhere else. What we have not found is all of them in one small framework, and four of them done this way.

| Part | Who did it before | What Waggle adds |
|---|---|---|
| Quantization-aware training to int8, int4, ternary | Everyone: PyTorch, TensorFlow Lite, Brevitas, and many papers | Nothing new. A small, readable version |
| An integer interpreter in Python that predicts the device byte for byte | [ez80ai](https://github.com/tornadus/ez80ai) on this calculator [R], [tinyml](https://github.com/viknesh-ai/tinyml) [R] | Tested against the emulated eZ80 on tens of thousands of random programs (`tests/test_ez80.py`) |
| Knowing the machine before you train | [MCUNet](https://arxiv.org/abs/2007.10319) [S]; [ECLIPSE](https://github.com/ishaan2006/ECLIPSE) predicts run time on this calculator [R] | Cycle costs per operation measured in the emulator, a report per model |
| Training in whole numbers on a microcontroller | [Tin-Tin](https://arxiv.org/abs/2504.09405) (2025) [S], [TI's integer on-device training](https://software-dl.ti.com/C2000/esd/mcu_ai/user_guide/integer_ondevice_training/overview.html) (NITI-based) [S], [PocketNN](https://arxiv.org/abs/2201.02863) [S], [On-Device Training Under 256KB](https://arxiv.org/abs/2206.15472) [S], [fully quantized training on Cortex-M](https://arxiv.org/abs/2407.10734) [S]. On this calculator: [SignalML-CE](https://github.com/lunarcit0/SignalML-TI84CE) trains there [R] | Last LINEAR layers only, with a **Python twin that predicts every learning step on the device byte for byte**, so a year of learning on the device can be replayed on a laptop. We found no other framework that promises this (believed) |
| A bound on weights so that sums can't overflow | [A2Q](https://arxiv.org/abs/2308.13504) and [A2Q+](https://arxiv.org/abs/2401.10432) constrain the L1 norm while training [S] | The **device itself** proves the bound from the file at load, for any input, and **keeps it true through every learning step** (a step that would break it is not taken). We found no other runtime that does this (believed) |

| Proving what a quantized network does on every input in a set | Bit-precise verification of quantized networks is research: SMT over bit vectors ([Giacobbe et al. 2020](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7480702/)) [S], [Henzinger, Lechner and Žikelić 2021](https://arxiv.org/abs/2012.08185), who show float verifiers are unsound here and the problem PSPACE-hard [S], integer linear programming ([Huang et al. 2023](https://arxiv.org/abs/2312.12679)) [S] | A verifier of the **runtime's own** integer semantics (tied to the 24-bit device by section 10), shipped in the toolchain that makes the file, with a **certificate a 30-line checker replays**. We found no deployment toolchain for tiny hardware that does this (believed) |
| Learning receipts and a guard | Not searched beyond the integer-training work above | A CRC chain over what was learned, checkable against a log; a guard that keeps a batch only if kept examples don't get worse. Built and tested; the guard as specified is too strict to be useful yet (LAB.md, W-011, W-018) |
| Searching for the best model under a budget | [MCUNet](https://arxiv.org/abs/2007.10319) [S], [MicroNAS](https://arxiv.org/abs/2310.18384) [S], mixed-precision searches for MCUs [S] | Nothing new in the search. The table uses the twin's exact accuracy and measured cycles, no stand-ins |
| Measuring a new chip | Per-operation latency tables measured on the target: [MicroNAS](https://arxiv.org/abs/2310.18384), [ChamNet](https://arxiv.org/abs/1812.08934) [S] | The same run checks every sample's output against the twin, so a chip whose runtime differs gets a bug report instead of a cost model (believed new) |

The claims are the rows marked "believed". None is "measured": a search can't measure absence.

## 1. The four points of the first design are not new

| Point | Who has it |
|---|---|
| The same bytes in Python and on the machine | [ez80ai](https://github.com/tornadus/ez80ai) tests it on this very calculator [R], [elya-nes](https://github.com/Scottcjn/elya-nes) on a Nintendo [R], [tinyml](https://github.com/viknesh-ai/tinyml) for many chips [R] |
| It knows the machine before you train | [MCUNet](https://arxiv.org/abs/2007.10319) [S], [TinyNS](https://github.com/nesl/neurosymbolic-tinyml) [R]. [ECLIPSE](https://github.com/ishaan2006/ECLIPSE) predicts run time on this calculator, in the emulator, to 1.11% [R] |
| No heap, no floating point | [Z80-μLM](https://github.com/HarryR/z80ai) has whole numbers only [R]. The rest is good practice in this field |
| Small enough to read in an evening | A virtue, not an invention |

They are good reasons to use Waggle. They are not what makes it special.

## 2. Verdicts

| | Idea | Verdict | Sure |
|---|---|---|---|
| A | Programs with learned decisions, evidence kept by the machine | **Exists in part.** Every half exists. The whole, on a tiny machine, as the unit of an ML framework: nothing found | 0.75 |
| B | Event-driven whole-number networks | **Exists in part.** The parts are well known, this mixture as software for a tiny processor was not found | 0.7 |
| C | The machine's own ROM as layers | **Exists in part.** Outside functions as fixed layers exist, a calculator's ROM as such was not found | 0.65 |
| D | Training against measured cycles and bytes | **Exists** | 0.95 |
| E | Exact credit by snapshots | **Exists** | 0.9 |
| F | Learning from GOOD and BAD in tiny tables | **Exists** | 0.9 |
| G | A certificate in the model file | **Exists in part.** For programs yes, for each property alone yes, for a model file with all three: nothing found | 0.65 |
| H | *Added:* promises that hold for **every possible content** of the weights | **Exists in part.** Known in control and in provers, not found in an ML framework | 0.65 |
| I | *Added:* only the machine's own evidence can be a reward | **Exists in part**, and this year many work on it | 0.8 |
| J | *Added, long shot:* the bytes of the ROM as free random weights | **I found nothing** for ROM bytes. Generated random weights exist | 0.6 |

## 3. The closest works, and what is left

**A. Learned decisions, evidence kept by the machine**
- Programs with open choices that learning fills in: [HAM, 1997](https://proceedings.neurips.cc/paper_files/paper/1997/file/5ca3e9b122f61f8f06494c97b1afccf3-Paper.pdf) and [ALisp, 2002](https://aima.eecs.berkeley.edu/~russell/papers/aaai02-alisp.pdf) [N], [SmartChoices](https://arxiv.org/abs/1810.00619) [S]. Our `choose` is theirs.
- Programs as the unit, with learned parts and rules: [DSPy Assertions](https://arxiv.org/abs/2312.13382) [S], [Forethought](https://arxiv.org/abs/2607.04096) [R].
- "Verified" given only by a kernel or a log, never by the model: [EG-VAR](https://arxiv.org/abs/2607.12650), [Evidence-Carrying Termination](https://arxiv.org/abs/2608.23623), [PCM](https://arxiv.org/abs/2610.39109) [R], [PRIME](https://arxiv.org/pdf/2610.22426) [N]. All for language models. None mentions tiny hardware.
- Agents on microcontrollers: [ESP-Claw](https://github.com/espressif/esp-claw) [S]. The model runs elsewhere.
- **Left:** both halves in one system, trained, small enough that the decisions, the tools, the checks and the record all live on the device.

**B. Event-driven whole-number networks**
- [NNUE](https://en.wikipedia.org/wiki/Efficiently_updatable_neural_network) adds and subtracts only changed columns, in whole numbers [S]. [Delta networks](https://arxiv.org/abs/1612.05571) [R], [EventNet](https://arxiv.org/abs/1812.07045) [R], [ternary networks](https://arxiv.org/abs/1609.00222) with additions only [S].
- **Left:** NNUE's trick as a recurrent memory whose cells are overwritten by trained on/off gates, with no multiplication anywhere (`kernel/latch.h`). A nice layer, not a heart: on our data it guesses 45.5% right and a table of the same size 46.6%, at 9.8 ms against 2.2 ms (F17, F18, F24).
- "No multiplication" is not automatically fast here. ECLIPSE's ternary lookups in C lost to its assembly code that multiplies, 2.27 s against 0.44 s for a layer. C against assembly is not a fair match, but nobody may claim the opposite without measuring.

**C. The ROM as layers**
- [Estimate and Replace](https://arxiv.org/abs/1804.09028) trains a network around an outside function it can't differentiate [S]. [Physical neural networks](https://arxiv.org/abs/2104.13386) use lasers and circuits as layers [S]. [The Neural Compiler](https://www.alphaxiv.org/abs/2605.22498.md) makes frozen layers from sin, exp and ln [S].
- **Left:** the ROM of the target. But it is not free: `os_Eval` takes about 1.5 ms per call before any maths (measured in the Pico lab, H-007), so 32 such units cost 50 ms or more. Calling TI's routines directly may be faster, we haven't measured it. It is better used as a *tool* that one decision calls, and then it is idea A.

**D. Measured cycles in training**
- [MicroNAS](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11880394/) uses times measured per operation [S], TinyNS asks the real board during the search [R], MCUNet fits the network to the memory [S].
- **Left:** the eZ80. That is a target, not an idea. Keep it as a feature.

**E. Exact credit by snapshots**
- [TRPO's vine](https://arxiv.org/abs/1502.05477) and [Go-Explore](https://arxiv.org/abs/1901.10995) go back to saved states, [VinePPO](https://arxiv.org/abs/2410.01679) does it for each step without a critic [S]. The [Credit Assignment Compiler](https://arxiv.org/abs/1406.1837) does it for ordinary programs [R, N]. [Why Sample What You Can Enumerate?](https://arxiv.org/abs/2609.10221) computes the exact gradient over all tool choices [R].
- **Left:** nothing as a method. Continuing *several* ways gives a good estimate. Only *all* ways give an exact value.

**F. Learning from GOOD and BAD**
- [TAMER, 2008](https://www.cs.utexas.edu/~bradknox/TAMER.html): people teach with plus and minus [S]. [Bandits with 3-bit counters](https://arxiv.org/abs/2605.13346) for small devices [S]. [TinyOL](https://arxiv.org/abs/2103.08295) and [AIfES](https://www.ims.fraunhofer.de/en/Business-Unit/Industry/Industrial-AI/Artificial-Intelligence-for-Embedded-Systems-AIfES.html) train on microcontrollers [S]. [SignalML-CE](https://github.com/lunarcit0/SignalML-TI84CE) trains on this calculator [R].
- **Left:** charm. Three bytes per entry is a good size, not a discovery.

**G. A certificate in the file**
- A proof that travels with the program and is checked on a smart card: [Lightweight bytecode verification](https://www21.in.tum.de/~nipkow/pubs/ccpe01.pdf), and for memory [Mobile Resource Guarantees](https://homepages.inf.ed.ac.uk/stark/mrg-smart-devices.html) [S].
- Sums that can't overflow: [A2Q](https://arxiv.org/abs/2308.13504) [S]. Longest run time: [ACETONE](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.ECRTS.2022.3) [S]. Memory checked when loading: [TensorFlow Lite Micro](https://arxiv.org/abs/2010.08678) [S].
- **Left:** all three for a model file, on the device. **But a certificate is the wrong tool:** the device can add up the weights of each row itself, in one pass. Then nobody has to trust a proof, and nothing extra is shipped.

**H. Promises for every possible weight**
- [Black-Box Simplex](https://arxiv.org/abs/2102.12981): safe whatever the learned controller does [R]. Provers with learned guidance, such as [Proverbot9001](https://arxiv.org/abs/1907.07794), are safe because a kernel checks [S]. Model checkers such as [Storm](https://arxiv.org/abs/1702.04311) judge all possible ways to decide at once [S]. [OS Guardrails](https://rcs.uwaterloo.ca/hotos25/hotos25-156.pdf) watch learned policies in a system [S].
- **Left:** as the promise of an ML framework: retrain, learn on the device, flip bits, and the promise needs no new test. Networks are normally tested again after every change of a weight.

**I. Only evidence is a reward**
- [Reward Hacking Benchmark](https://arxiv.org/abs/2605.02964): models paid for results skip checks [S]. We saw it too: 99.9% → 71.6% right (Pico lab, F34).
- **Left:** a language in which a program *can't* name its own reward (the Pico lab's language spec). A good rule that belongs to A.

**J. ROM bytes as random weights.** Odds that it ever beats a generated sequence: **0.07**
- [SeedLM](https://arxiv.org/abs/2410.10714) and [PRANC](https://arxiv.org/abs/2206.08464) store a seed instead of weights [S]. A model would store only addresses in the 4 MB that are already there. Against it: a shift register gives better noise, for nothing, on every version of the OS.
- Cheapest test: the same small network with hidden weights from random bytes and from program bytes of the same size, only the last layer trained. An hour, on the Mac.

## 4. Ideas for later

These came out of the Pico lab, whose own Waggle *language* (a small language for calculator programs with learned decisions and checked answers) is a separate project. None of this is in Waggle 0.1.

- **A model may choose, only the machine may vouch** (A + H + I). The exported model is a program with learned decisions, and the runtime labels an answer only by checks it saw pass itself, whatever the weights contain. Closest: learned choices in programs (HAM, ALisp, SmartChoices) and "verified only by a kernel" for language models (EG-VAR, PCM). Odds, written by the lab before any test, that the claim survives a hostile expert: 0.60.
- **One tree, two uses** (E + H). List every way a program's learned decisions can go; use the tree both for the exact gradient and to audit the program for every possible weight. Odds: 0.50.
- **The guard** (G) is no longer an idea: it is DESIGN.md section 10, built in 0.1. Its cost on the eZ80 is card W-007 in `LAB.md`.

## 5. Words we must not use

| Don't say | Because |
|---|---|
| "unique", "nobody else", "the first" | We searched for one evening. Say "we know of no other" and link this page |
| "first AI on a calculator", "first to train on one" | ez80ai, ECLIPSE and digit readers run there. SignalML-CE trains there, and [a digit network](https://engineered.at/articles/ai-on-a-calculator-part-1) was timed at 79 s per training picture [R] |
| "always right", "verified AI", "can't make mistakes" | It can be silent, and CHECKED can be wrong |
| "formally verified" | Our prover is tested on millions of points. No proof assistant has seen it |
| "certificate", "ships with a proof" | The loader recomputes. No proof is shipped |
| "exact credit" for four sampled continuations | Only all continuations are exact |
| "invented learned choices", "invented evidence" | [1997](https://proceedings.neurips.cc/paper_files/paper/1997/file/5ca3e9b122f61f8f06494c97b1afccf3-Paper.pdf) and [1973](http://www.erights.org/history/morris73.pdf) [N] |
| "free layers from the ROM" | 1.5 ms per call through `os_Eval` |
| "faster because it doesn't multiply" | Not shown on this processor |
| "the learned planner makes it better" | Not on the Pico lab's problems so far (H-037) |
| "cycle-accurate", without saying of what | Only for runs in the emulator, never for estimates |
