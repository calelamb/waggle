# What is new about Waggle, and what isn't

*22 December 2026. One evening of searching: about 50 web searches and 30 GitHub searches, for new ideas and for reasons why they are old.*

**Not finding something is not a proof.** GitHub search found little for most of our words, papers behind paywalls were not read, and products don't publish how they work. The honest sentence is "we know of no other framework that does this", with this page behind it.

How well a source was read: **[R]** abstract or README read. **[S]** only the search engine's summary. **[N]** read for our earlier notes in `docs/research/notes`. "Sure" is how sure I am of the verdict.

## 1. The four points in DESIGN.md are not new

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
- **Left:** the ROM of the target. But it is not free: `os_Eval` takes about 1.5 ms per call before any maths (H-007), so 32 such units cost 50 ms or more. Calling TI's routines directly may be faster, we haven't measured it. It is better used as a *tool* that one decision calls, and then it is idea A.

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
- [Reward Hacking Benchmark](https://arxiv.org/abs/2605.02964): models paid for results skip checks [S]. We saw it too: 99.9% → 71.6% right (F34).
- **Left:** a language in which a program *can't* name its own reward (spec 03). A good rule that belongs to A.

**J. ROM bytes as random weights.** Odds that it ever beats a generated sequence: **0.07**
- [SeedLM](https://arxiv.org/abs/2410.10714) and [PRANC](https://arxiv.org/abs/2206.08464) store a seed instead of weights [S]. A model would store only addresses in the 4 MB that are already there. Against it: a shift register gives better noise, for nothing, on every version of the OS.
- Cheapest test: the same small network with hidden weights from random bytes and from program bytes of the same size, only the last layer trained. An hour, on the Mac.

## 4. The heart: two ideas and one guard

> **Train what you like. The promises hold for every weight.**

Both claims describe what we would build. Today the language runs on a computer, against a stand-in for TI-OS, and the Python below doesn't exist. The odds are written before any run; the experiments need cards in `lab/ledger.md` first.

### Heart 1: a model may choose, only the machine may vouch (A + H + I)

**Claim.** *We know of no other machine learning framework whose exported model is a program with learned decisions, and whose runtime, on the device, labels an answer only by checks it saw pass itself, whatever the weights contain.*

**On the calculator.** A key `SCRAMBLE`. Solve `X^2-5X+6`: PROVED. Press it: the decision table is filled with random bytes. Solve again: maybe slower, maybe "I can't confirm this", never a false PROVED. No ordinary network can offer this key.

```python
import waggle as wg

prog  = wg.program("planner.wag")          # exact tools, checks, one `choose next`
print(prog.choices["next"].situations)     # 8: all that the model can ever see

brain = wg.nn.Table(prog.choices["next"])  # or a small network with the same inputs
prog.use(brain)
wg.fit(prog, train_problems, reward="proved", price="seconds")

r = prog.run("X^2-4", -10, 10)
print(r.value, r.level, r.evidence)        # the level comes from the machine's record

brain.scramble(seed=1)                     # random weights
assert prog.run("X^2-4", -10, 10).level_is_true()    # compares with the answer key, on the Mac
prog.save("planner.wgl")
```

**What it takes.** There already: the language, two machines that agree, the evidence record, the rule that an illegal option is never taken, and the prover (`waggle/`). Missing: trained tables in the machine (spec 04, W12), a section for programs in `.wgl`, `wg.program` and `wg.fit`, the runtime on the calculator (W8), and a way to add your own tools and checks. Without the last one it is a maths program, not a framework.

**Cheapest experiment that could kill it.** Two, because it can fail in two ways.
1. *Is the promise true?* Run `planner.wag` on 894 problems along **every** path of decisions, at most 5 per problem. That covers all possible tables. One wrong PROVED kills the claim. Half an hour. Odds that it holds: **0.90**.
2. *Is the learning worth anything?* On our own maths problems it is not: a trained planner beat the fixed order by only 0.0022 points (H-037, refuted). So take a second subject, for example splitting numbers into factors: three methods, and the check is multiplying. A learned choice must save at least 10% of the time on unseen numbers. An evening. Odds: **0.40**. If it fails, `choose` is decoration and heart 1 is only a checking machine.

Odds that the claim survives a hostile expert: **0.60**. He will say "that is a proof kernel plus learned guidance", and he is right about the parts.

**What it does not promise.** CHECKED means "this check ran and passed", not "right": of 4,424 answers from programs that only sample, 431 wrong ones stayed CHECKED (H-039). PROVED rests on our prover, which is tested and not itself proved, and the label has been wrong before (H-016, repaired). Bad weights can still make answers slow or missing.

### Heart 2: one tree, two uses (E + H, priced by D)

**Claim.** *We know of no other framework that lists every way a program's learned decisions can go, and uses this one tree both to train with the exact gradient and to audit the program for all possible weights.*

Every loop has a limit and every decision sees a few small values, so the tree is finite. In an earlier agent, 2,000 problems had 126,536 states, about 63 each. The copy at each decision is the 9 KB of the program machine, not the whole calculator.

**On the calculator.** `X^2-5X+6`, key `ALL WAYS`: the screen counts up and says, for example, "5 ways to decide. Lowest label: CHECKED. Wrong: 0. Longest: N calls."

```python
import waggle as wg

prog = wg.program("planner.wag")
tree = wg.tree(prog, train_problems, price="ti84ce")   # every path once, with its time

brain = wg.nn.Table(prog.choices["next"])
opt   = wg.optim.Adam(brain.parameters(), lr=1e-2)
for step in range(200):
    loss = -tree.expected_reward(brain)                # exact: nothing is sampled
    loss.backward(); opt.step(); opt.zero_grad()

audit = wg.audit(prog, test_problems)                  # all paths, so all weights
print(audit.wrong_but_proved)                          # must be 0
print(audit.lowest_level, audit.most_engine_calls)
```

**What it takes.** `sim/rl.py` and `train/graph.py` do the training half for one agent. The compiler already adds up the most engine calls. Missing: the same for any `.wag` program, stopping and copying at `choose` (the machine can already stop there), and the report. The Python part is days, not weeks.

**Cheapest experiment that could kill it.** Count paths and states for the ten example programs and for `planner.wag` with 6 options and 8 rounds. If a normal program needs more than 100,000 states per problem, it only works for toys. An hour. Odds that it stays below: **0.65**.

Odds that the claim survives a hostile expert: **0.50**. He will say "dynamic programming plus model checking". The answer is: yes, and here both are one line each.

**What it does not promise.** The audit covers all weights **for the problems in the list**, not all problems.

### The guard: the loader does the sums itself (G)

**Claim.** *We know of no other runtime for this class of machine that recomputes at loading, from the weights themselves, that no sum of the model can overflow.* Not a heart, but it completes the motto: the only promise that depends on the weights is checked again whenever they change.

**On the calculator.** Change one bias and repair the checksum. The loader says: `Layer 2, output 7: the sum can reach 5,210,000. Limit 4,194,303.`

```python
report = wg.export.guard(program)
print(report.largest_sum, report.arena_bytes, report.most_engine_calls)
broken = program.with_bias("fc2", output=7, value=5_000_000)
wg.interp.load(broken)          # raises: names the layer, the output and the sum
```

**What it takes.** One loop over the weights in `wgl_open`, with the rule of DESIGN.md, section 4. **Kill test:** the time for 100 KB of weights on the emulated processor. Over 1 s at every start, and nobody will leave it on. My estimate is 0.1 to 0.3 s. Odds that it holds up: **0.75**. A bound in *cycles* is not possible where TI's own routines are called, because we know of no published longest time for them. Say "at most N engine calls".

**Order:** the every-path run of heart 1 first. It costs half an hour, tests both hearts, and needs no new framework.

**The rival to fear** is our own W13: Lua with a good library. If it can keep the same promises, the language is not the invention, the record and the audit are.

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
| "the learned planner makes it better" | Not on our problems so far (H-037) |
| "bit for bit the same" for the maths tools | True for networks. The last digit of a decimal can differ (spec 04, section 8) |
| "cycle-accurate", without saying of what | Only for runs in the emulator, never for estimates |
