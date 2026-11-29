# stash_solo

[`stash`](../stash/README.md) with one organism, in one world, learning from nothing but its one life. There is no batch of copies of the world to average over, no replay of anything it has seen before, and its memory is never reset. Every update comes from the last 32 steps of the only life it has. That is the setting that an animal, or a robot learning on the job, is in, and it is the hardest one for an actor-critic, since every update is as noisy as the last few seconds happened to be.

It is the same code as `stash`, built with `STASH_SOLO`, which picks `stash::solo_options()`: one world, a learning rate of 3e-4, and a 3 s fetch. Experiments run with `stash_headless --solo`.

## The task, in short

The organism is shown where a nut is while held still, then kept busy chasing a fly, which it is paid to stay close to, then dropped somewhere at random, standing still, and paid for getting close to the nut. Wherever it was, and however it was moving, says nothing about the nut by then, so the only place to keep it is its LSTM. The busy phase grows by 5% every time it finds the nut (finishes within 0.5 of it) in 75% of a round of 160 trials, and shrinks by 10% if it finds it in under 40%. Going to the middle is the best that anything without memory can do, and finds the nut about 8% of the time.

## What was compared

All single world, at a learning rate of 3e-4, for 3000 simulated hours (54 million steps), 3 seeds each, then tested with learning stopped, at the longest busy phase it ever kept up with, for 400 trials of each of: its memory left alone, wiped at the drop, and swapped for its own memory from the trial before (which holds the nut from then).

| Condition | What it is |
| --- | --- |
| **3 s fetch, trace** | The LSTM learns through 32 steps of backprop, plus `sim::CellTrace` for everything before that |
| **3 s fetch, no trace** | 32 steps of backprop, and nothing before them |
| **6 s fetch, trace** / **no trace** | The same, with twice as long to get to the nut |
| **Frozen LSTM** | The LSTM keeps its random starting weights, and only what comes after it learns (6 s fetch) |
| **No LSTM** | A dense layer of the same size instead (6 s fetch, 1000 hours) |

## Results

The longest is the longest busy phase it found the nut in 75% of a round for, in steps of 0.2 s. Backprop reaches 32 steps.

| Condition | Seed | Longest (steps) | Longest (s) | First passed a round (h) | First past 32 steps (h) | Test: finds | Wiped: finds | Old memory: nearer the old nut | Old memory: finds the old nut |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 s fetch, trace | 1 | **190** | 38 | 250 | 600 | 50% | 6% | 90% | 48% |
| 3 s fetch, trace | 2 | **108** | 21.6 | 300 | 800 | 42% | 8% | 88% | 39% |
| 3 s fetch, trace | 3 | **177** | 35.4 | 300 | 700 | 48% | 7% | 90% | 48% |
| 3 s fetch, no trace | 1 | 48 | 9.6 | 250 | 1250 | 44% | 6% | 88% | 40% |
| 3 s fetch, no trace | 2 | 55 | 11.0 | 750 | 1600 | 67% | 9% | 94% | 71% |
| 3 s fetch, no trace | 3 | 39 | 7.8 | 350 | 1450 | 48% | 6% | 89% | 51% |
| 6 s fetch, trace | 1 | 109 | 21.8 | 400 | 1150 | 8% | 8% | 64% | 5% |
| 6 s fetch, trace | 2 | 67 | 13.4 | 300 | 850 | 24% | 8% | 83% | 24% |
| 6 s fetch, trace | 3 | 93 | 18.6 | 300 | 1050 | 56% | 6% | 92% | 55% |
| 6 s fetch, no trace | 1 | 34 | 6.8 | 300 | 2450 | 50% | 6% | 90% | 49% |
| 6 s fetch, no trace | 2 | 25 | 5.0 | 400 | never | 51% | 7% | 88% | 47% |
| 6 s fetch, no trace | 3 | 41 | 8.2 | 1700 | 1700 | 72% | 5% | 95% | 68% |
| Frozen LSTM | 1 to 3 | never passed | | never | never | 8 to 18% (at 1 s) | 6 to 8% | 53 to 72% | 11 to 18% |
| No LSTM | 1 | never passed | | never | never | 8% (at 1 s) | 6% | | |

### What it shows

**One organism, learning live in one life, holds a position in its LSTM for up to 190 steps (38 s) while doing something else, with backprop only ever reaching 32 steps.** With the trace and a 3 s fetch, every seed got past 100 steps, 3.4 to 5.9 times as far as backprop reaches.

**The memory is in the LSTM, and the LSTM learned it.**

- Wiping the memory at the drop takes it down to 5 to 8%, the same as going to the middle.
- Putting back its own memory from the trial before sends it to the nut from then, 88 to 95% of the time, and finds that nut about as often as it finds the real one.
- With the LSTM frozen at its random starting weights, it never once kept up with even the shortest busy phase in 3000 hours. A random LSTM does hold on to the nut for a while (a straight line fit can read it back out of it, to within 0.10 to 0.14, which is closer than any of the learned ones, at their much longer busy phases), but the organism can't make use of it. With no LSTM at all, it is no better than going to the middle.

**The trace is what lets one organism get far past the end of backprop.** At 3 s, without it, the three seeds got to 48, 55, and 39 steps, 1.2 to 1.7 times as far as backprop reaches, and took 1250 to 1600 hours to get past 32 at all. With it, the same three seeds got to 190, 108, and 177, 2 to 4.5 times as far as without, and were past 32 by 600 to 800 hours. At 6 s it was the same story: 34, 25, and 41 without (one never got past 32), against 109, 67, and 93 with. Without the trace, the busy phase can still creep a little past 32, since what it learned to keep at shorter busy phases carries on working for a while, but that runs out not long after. With 16 worlds, plain truncated backprop got to about 4 times as far as it reaches, by learning what to keep at short busy phases and carrying on doing it as they grow. One organism on its own, with every update that much noisier, mostly doesn't manage that.

**A longer fetch made it worse, not better.** With the trace, 6 s got to 67 to 109 steps, against 108 to 190 for 3 s. A 6 s fetch makes every trial longer, so it has fewer trials, and fewer updates where the nut matters, in the same time, and the 0.5 to count as finding it was never what held it back: in 3 s it could already get there.

**Learning is slow, and not steady.** It took 250 to 400 hours (4.5 to 7 million steps) before it first kept up with even a 1 s busy phase, which is where it learns to chase, to fetch, and to remember all at once. After that, the busy time climbs, falls all the way back every so often, and climbs again. The tests are with the weights from the end of the run, which in one case (6 s, trace, seed 1, 8%) had lost what it had at its best.

### Caveats

- Three seeds of each. Enough to see that the trace and the 3 s fetch help, not enough to say by how much.
- The longest is the best that it ever did, which is kinder to noisier runs.
- Nothing here was compared with backprop through whole trials, which would be the upper bound for what learning could get from the same experience.
- Only one task, one size of LSTM (32), and one curriculum.

## How it compares

### The same kind of task

- **[Hung et al. 2019, *Nature Communications*](https://pmc.ncbi.nlm.nih.gov/articles/PMC6864102)** (Temporal Value Transport) used the same three part structure: find something out, then an unrelated distractor task with rewards of its own, then use what was found out. They found that delays like that "pose enormous difficulties to conventional deep RL", and got past them with an attention based external memory, and by moving value back to the moments that earned it. Here, a plain LSTM, with no external memory, and no special credit assignment besides the trace, does it online.
- **[Bakker 2001, NIPS](https://papers.nips.cc/paper/1953-reinforcement-learning-with-long-short-term-memory)** was the first to show an LSTM learning a memory task (the T-maze) with reinforcement learning (Advantage(λ)), using the same 1997 LSTM learning rule that `sim::CellTrace` is.
- **[Ni et al. 2023, NeurIPS](https://arxiv.org/abs/2307.03864)** found that LSTM agents in the Passive T-Maze, learning offline from whole episodes, were no better than having no memory once something had to be held for 250 steps, while Transformers got to 1500. That is a one bit cue in a grid world, with replay, against a two dimensional position in a continuous world, live, so not a fair comparison, but this gets to 190 steps.
- **[Rafiee et al. 2022, *Adaptive Behavior*](https://arxiv.org/abs/2011.04590)** made diagnostic prediction tasks out of animal conditioning experiments, such as trace conditioning, where a cue predicts something a while later, for exactly this setting of learning online from one stream of experience. The busy phase here is the same idea as their gap between the cue and what it predicts, but with control, instead of only prediction.

### The same kind of learning

Truncated backprop can't link anything further apart than its window. Real time recurrent learning (RTRL) can, by carrying forward how the memory depends on every weight, but exactly, that costs far too much for anything but tiny networks. The recent work all goes after that:

- **[Irie et al. 2024, ICLR](https://arxiv.org/abs/2305.19044)** ran full RTRL in an actor-critic, on memory tasks from DMLab, using recurrent networks where each unit only feeds back to itself, which is what makes it affordable.
- **[Lemmel and Grosu (RTRRL)](https://arxiv.org/abs/2311.04830)** used TD(λ) with eligibility traces and an approximation of RTRL with random feedback.
- **[Elelimy et al. 2024, NeurIPS](https://arxiv.org/abs/2409.01449)** made Recurrent Trace Units, linear recurrent units that exact RTRL is cheap for, and found them better than GRUs and Transformers on several partially observable tasks.
- **[Farr et al. 2026](https://arxiv.org/abs/2605.24709)** is the closest to this: one stream, one sample at a time, no replay, with RTRL through RTUs feeding the eligibility trace. On their MemoryChain task, up to 128 steps long, it kept working where truncated backprop of one step, with feedforward, GRU, or RTU networks, fell apart.
- **[Zucchet et al. 2023, NeurIPS](https://arxiv.org/abs/2305.15947)** and **[Javed et al. 2023, JMLR](https://jmlr.org/papers/v24/23-0367.html)** made other architectures that RTRL is cheap for.

The difference here is that the network is a standard LSTM, unchanged. The trace follows each cell back through itself only, which is exact for the path that holds on to things (the forget gate) and leaves out how cells feed each other, and it sits on top of ordinary truncated backprop rather than replacing it. That costs about one more forward pass per step.

### Whether the memory is really used

Being able to read something out of a memory doesn't mean the agent uses it:

- **[Wijmans et al. 2023, ICLR](https://arxiv.org/abs/2301.13261)** found maps in the LSTM memories of blind navigation agents by reading them back out, and agents without memory failed completely.
- **[Bush et al. 2025, ICLR](https://arxiv.org/abs/2504.01871)** read plans out of a recurrent Sokoban agent, then edited them, and found that only some of what could be read out changed what it did.
- **["What Crosses Time?" (NeurIPS 2026)](https://neurips.cc/virtual/2026/164340)** found past information could be read out of a recurrent memory broadly, while what actually drove behaviour sat in a very small part of it.
- **[Wang and He 2026](https://arxiv.org/abs/2610.13197)** found that recurrent networks left frozen at random weights could hold on to information for hundreds of steps, and do about as well as trained ones on many partially observable tasks.

That is why the tests here intervene rather than only read out: wiping it, and putting an old memory back, are what show the organism uses its memory. The frozen LSTM is the same question as Wang and He's, and here the answer is the other way: the random LSTM holds the nut well enough to read out, but in 3000 hours the organism never learns to use it. Training the LSTM is what makes it a memory the organism can act on.

### Benchmarks

[POPGym](https://arxiv.org/abs/2303.01859) (Morad et al. 2023) and [Memory Gym](https://arxiv.org/abs/2309.17207) (Pleines et al.) are the standard sets of memory tasks for reinforcement learning. Both found the GRU, an older recurrent network, holding up as well as or better than newer ones, especially on Memory Gym's endless tasks. Running the trace on one of those would be the way to compare with other work directly.

The output of every run is in `results/`, one CSV per run, named for its condition and seed, with a row every 50 simulated hours and the test at the end. `python results/summarize.py results` makes the table above from them.

## Running it

```
cmake --build --preset msys2-ucrt64 --target stash_solo stash_headless
build\stash_solo.exe
build\stash_headless.exe --solo --seed 1 --hours 3000 --report 3000 --test 400
```

`--trace 0`, `--freeze-memory 1`, `--memory 0`, and `--fetch S` are the other conditions. With one world, a simulated hour takes about a second on one core, so the 3000 hour runs here took two to three hours each, with a dozen at once. In the window, the busy phase stays at 1 s for the first few hundred simulated hours, so fast forward is the way to watch it.
