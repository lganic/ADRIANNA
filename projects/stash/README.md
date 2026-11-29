# stash

Does an LSTM that learns live, with an actor-critic, really learn to remember? `memory_chase` looked like it did, until it turned out that an organism could keep the dot's mood in where it was, rather than in its memory: being far from the dot meant it was angry. This is built so that the only place left to keep anything is the LSTM, and then checks that it is there by taking it out, and by moving it from one world to another.

## The task

Each trial has three parts:

1. **Shown** (1 s). A nut appears somewhere at random, and the organism gets told where. It is held still the whole time, so it can't point itself at the nut, or start heading for it.
2. **Busy** (grows). The nut is hidden, and a fly buzzes around at random, on a path that has nothing to do with the nut. The organism gets paid for staying close to it, so it can't just sit by the nut and wait. Each busy phase is a random length, from 25% shorter than the busy time to 25% longer, so that it can't count the steps instead of waiting to be told.
3. **Fetch** (3 s). The organism is dropped somewhere at random, standing still, and gets paid for being close to the nut. How close it finishes is how well it remembered. Wherever it was while busy, and however it was moving, says nothing about the nut any more.

It sees how far each wall is, where it is, its velocity, where the nut is (only while being shown), where the fly is from it (only while busy), and which part of the trial it is in. It has `chase_target`'s body: four thrusters, punished for hitting walls and for using too much force. It never stops, and its memory is never reset. One trial runs straight in to the next, and 16 worlds train the same brain at once.

Going to the middle is the best that anything with no memory can do, and finishes 1.22 from the nut on average, close enough to count as finding it (within 0.5) about 8% of the time.

## Learning from further back than backprop reaches

The brain is `memory_chase`'s: an LSTM of 32, a dense layer of 64 that sees it and the inputs, and an actor-critic that backpropagates through 32 steps (6.4 s) at a time, then cuts the memory off from the graph. On top of that, `sim::CellTrace` keeps, for every cell, how much its value depends on each of its own gate weights, faded by the forget gate each step. At the end of each stretch, that is what carries the gradient back past the start of it. It is how the original LSTM learned (Hochreiter and Schmidhuber 1997). It is exact when the hidden state doesn't feed back in to the gates, and costs about as much as a forward pass. See `src/sim/inc/sim/cell_trace.hpp`.

`cell_trace_check grad` checks it against backprop all the way back to the start: it agrees to float precision wherever it should be exact, and has a cosine of 0.91 to 0.97 with the real gradient where it isn't. `cell_trace_check recall` checks that it does what it is for. With the delay between being shown a sign and having to say it fixed at 48 steps, half again as long as the stretches, plain truncated backprop has no way to link the two, and stayed at chance in both seeds. With the trace, both seeds got it right every time.

## Showing that the nut is in the LSTM

| Check | What it should do, if the nut is in the LSTM |
| --- | --- |
| No LSTM (`--memory 0`), with a dense layer of the same size in its place | No better than going to the middle |
| Wipe the memory at the drop | Back to no better than going to the middle |
| Swap in the memory of another world, from its own drop | Go to the other world's nut instead of its own |
| Readout: a straight line fit from the memory to where the nut is | Finds the nut from the memory alone, late in the busy phase |

The wipe and the swap are in `stash_headless --test`, which stops learning, and runs trials until each of the three conditions has had enough. The readout is drawn in the window as an orange ghost, where it thinks the nut is, while the real one is drawn faintly. A random LSTM keeps hold of recent inputs for a little while all by itself, so the readout finds the nut even before any learning. It is the wipe and the swap that show the organism uses it.

## Results

### Whether the nut is in the LSTM

40 simulated hours at a learning rate of 3e-4, 3 seeds of each, tested with 300 trials of each condition. The busy time was still short by then (1 to 3 s, so well inside the 32 step stretches), and each seed was tested at the longest it had kept up with, so the rows aren't at quite the same length:

| | Finds the nut | Miss | Wiped: finds | Swapped: nearer the other world's nut | Swapped: finds the other world's nut |
| --- | --- | --- | --- | --- | --- |
| No LSTM | 8% | 1.45 | | | |
| LSTM, no trace | 60 to 84% | 0.32 to 0.46 | 7 to 9% | 91 to 96% | 61 to 86% |
| LSTM, trace | 49 to 74% | 0.38 to 0.51 | 7 to 8% | 91 to 96% | 55 to 69% |

With no LSTM, it never even learns to go to the middle. With one, wiping the memory at the drop makes it exactly as bad as going to the middle, and giving it another world's memory sends it to that world's nut nearly every time, about as reliably as it finds its own. So the nut is in the LSTM, and nowhere else.

### How long it can hold on, with and without the trace

200 simulated hours at a learning rate of 1e-3, 3 seeds of each. The longest is the longest busy phase it found the nut in 75% of 160 trials in a row for. The test is then at that length, with learning stopped, and the weights from the end of the run:

| | Seed | Longest (steps) | Longest (s) | Test: finds | Wiped: finds | Swapped: nearer the other nut | Swapped: finds the other nut |
| --- | --- | --- | --- | --- | --- | --- | --- |
| No trace | 1 | 131 | 26.2 | 27% | 7% | 78% | 26% |
| No trace | 2 | 140 | 28.0 | 4% | 7% | 57% | 6% |
| No trace | 3 | 131 | 26.2 | 15% | 6% | 72% | 19% |
| Trace | 1 | 177 | 35.4 | 29% | 10% | 86% | 28% |
| Trace | 2 | 146 | 29.2 | 50% | 8% | 91% | 50% |
| Trace | 3 | 273 | 54.6 | 47% | 10% | 89% | 49% |

- **Both get far past the 32 step stretches.** Without the trace, nothing links the nut to the fetch once the busy phase is longer than a stretch, but what it learned at shorter lengths keeps working as the busy phase grows a bit at a time, the same as `cell_trace_check recall` found. That got to about 4 times as long as a stretch.
- **The trace got further in every seed**, by 1.04 to 2.1 times, and the seed that got furthest held the nut for 273 steps, over 8 times as long as a stretch. Three seeds is too few to say how much further it gets in general.
- **At the longest each got to, the trace held on to it much better**, even though it was being tested at longer lengths: it found the nut 29 to 50% of the time, against 4 to 27%, and a swapped memory sent it to the other nut 86 to 91% of the time, against 57 to 78%.
- **The busy time doesn't climb steadily.** Every run fell all the way back to 1 s at least once, then climbed again. Making it harder seems to break what it had, every so often, and it has to learn it again. One seed without the trace had lost it again by the end, so its test was no better than wiping.

For a sense of scale, LSTM agents in [Ni et al. (2023)](https://arxiv.org/abs/2307.03864)'s Passive T-Maze, learning offline from whole episodes, did no better than having no memory once it had to be held for 250 steps. That is a different task and a different way of learning, so it isn't a fair comparison, but it says that 273 steps of holding a position, while busy, learning live, isn't nothing.

### One world

See [stash_solo](../stash_solo/README.md) for the full single world experiments, which these were the first look at. Everything above trains one brain on 16 worlds at once, which is the usual way to run an actor-critic, so that each update sees a mix of situations. `--worlds 1` takes that away: one organism, in one life, learning from nothing but what happens to it. The swap test then gives it its own memory from the trial before, which should send it to that trial's nut.

600 simulated hours, which is less than a fifth of the experience that the 16 world runs above got in 200, with the trace, 3 seeds of each:

| Learning rate | Seed | Longest (steps) | Test: finds | Wiped: finds | Old memory: nearer the old nut | Old memory: finds the old nut |
| --- | --- | --- | --- | --- | --- | --- |
| 3e-4 | 1 | 42 | 64% | 5% | 95% | 69% |
| 3e-4 | 2 | 21 | 54% | 7% | 88% | 47% |
| 3e-4 | 3 | 29 | 48% | 9% | 92% | 51% |
| 1e-3 | 1 | never kept up | 32% (at 1 s) | 8% | 75% | 27% |

At 1e-3, seeds 2 and 3 never learned to fetch at all. With only one world, each update comes from one stretch of one life, which is a lot noisier, and 1e-3 is too much for that. At 3e-4 it learned in every seed, but slowly: it only got good enough for the busy time to start growing after 250 to 300 hours.

Once it had, it was the same as with 16 worlds. Wiping the memory makes it no better than going to the middle, and giving it back its memory from the trial before sends it to the nut from then, about as reliably as it finds the one it was really just shown. So none of this depends on the other worlds: one organism, learning live in one life, keeps the nut in its LSTM. Seed 1 had got to 42 steps by the end, past the 32 step stretches, and was still climbing. How far one world gets with a lot longer to learn is still to find out.

## Running it

```
cmake --build --preset msys2-ucrt64 --target stash stash_headless
build\stash.exe
build\stash_headless.exe --seed 1 --hours 200 --lr 1e-3 --trace 1 --test 300
build\stash_headless.exe --worlds 1 --seed 1 --hours 600 --lr 3e-4 --test 300
```

`stash_headless` prints a row of averages every `--report` minutes, then the test. `--memory 0` and `--trace 0` are the two comparisons, and `--snapshot P` saves what the window would show, partway through a busy phase, as `P_world.png` and `P_cells.png`. See the top of `headless.cpp` for the rest. A simulated hour takes about 5 seconds on one core, so running a few at once is the way to go.

In the window, the busy phase stays at 1 s for the first day or so of simulated time (about 24 hours with seed 125), while it learns to chase the fly and to fetch at all, so fast forward is the way to see it grow. It only gets longer when the organism has found the nut in 75% of a round of 160 trials, and the field for the last round says how close it is.

In the window, the slider for giving the world shown other worlds' memories pauses learning, and at every drop swaps in the memory of a random other world. Its nut shows up in purple, and the organism goes to that one instead.
