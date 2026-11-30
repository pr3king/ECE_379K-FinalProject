# Final Project Report — ECE 379K

**Team name:**
**Members (name + EID):**
**Repository and submitted tag/commit:**
**Date:**

> Delete every quoted instruction line before you submit. Ten pages
> maximum, not counting appendices. Do not paste code: point to files,
> lines, and pull requests. Every number names its machine, its input,
> and the number of runs.

---

## 1. Summary

> One sentence first — the hallway version, updated if the project
> changed since September.

> Then, in plain prose a non-engineer can repeat: what exists now that
> did not before; the success criterion from your proposal, quoted word
> for word, with the measured result beside it and "met", "partly met",
> or "not met"; and the one thing about the hardware or the design that
> most determined the result.

---

## 2. What we built

> One architecture diagram: every kind of thread, the GPU, the data
> that moves between them, and the queues or buffers that connect them.
> Readable in black and white.

**Division of work between CPU and GPU:**

> What runs where and why. Which thread launches kernels; how data moves
> (explicit copies, pinned memory, unified memory); whether transfers
> overlap computation; where the CPU waits for the GPU.

**Shared data and what makes it safe:**

| Shared data | Reached by | Protected by | Why that is correct |
|---|---|---|---|
|  |  | mutex / atomic / single owner / immutable |  |
|  |  |  |  |

**Decisions that mattered:**

| Decision | Alternative rejected | Reason (measured, where possible) |
|---|---|---|
|  |  |  |
|  |  |  |

**Changes since the design document:**

> What changed, and why.

---

## 3. Correctness

**Reference and tolerance:**

> What you compare against (serial version, library, analytical result,
> published data), how, and with what tolerance. For floating point, say
> why the tolerance fits: parallel reductions add in a different order.

**Tests and CI:**

> What the automated tests cover, how to run them, what CI runs on each
> pull request.

**Concurrency checks:**

| Tool | Machine | Input | Result |
|---|---|---|---|
| ThreadSanitizer |  |  |  |
| compute-sanitizer (memcheck) |  |  |  |
| compute-sanitizer (racecheck, if shared memory is used) |  |  |  |

> If a tool could not run where you work (ThreadSanitizer does not run on
> Frontera compute nodes), say where you ran it instead.

**Known defects and limitations:**

> Inputs that fail, sizes never tested, races suspected but not reproduced.

---

## 4. Performance

### 4.1 Method

| Item | Value |
|---|---|
| Machine and node type |  |
| CPU model; GPU model |  |
| Compiler, CUDA version, flags |  |
| Input sizes |  |
| Runs per point; statistic reported |  |
| What the timer includes |  |
| Thread placement / pinning |  |

### 4.2 Baselines

> Single-threaded CPU (optimized build), multithreaded CPU, and the final
> CPU–GPU version — at minimum.

### 4.3 Results

> Figure 1 — CPU speedup vs. thread count, ideal line drawn.
> Figure 2 — run time vs. input size, every version.
> Figure 3 — final version's time by phase (CPU work, host-to-device,
> kernels, device-to-host, waiting) and how much overlaps.
> Labeled axes with units, machine in each caption, one sentence in the
> text saying what to notice.

### 4.4 Analysis

> **CPU side:** where scaling flattens and why — serial fraction (Amdahl,
> from your data), bandwidth, contention, false sharing, NUMA, imbalance.
> Evidence from `perf` or a targeted experiment.
>
> **GPU side:** memory- or compute-bound, achieved vs. peak, occupancy,
> coalescing, divergence. Evidence from Nsight Compute.
>
> **End to end:** what fraction of the time the GPU does useful work, and
> what the next factor of two would require.

### 4.5 One optimization, start to finish

> Symptom → measurement that located the cause → change → time before
> and after → profile showing the bottleneck moved.

---

## 5. Against the proposal

**Success criterion:**

> Quoted, measured result, and if short, why and what meeting it would take.

**Risks:**

| Risk (from the proposal) | Did it happen? | What we noticed, and what we did |
|---|---|---|
|  | yes / partly / no |  |
|  |  |  |
| *(unanticipated)* |  |  |

**Scope:**

> What was cut or added, and when. Say so if you delivered the
> reduced-scope version.

---

## 6. Team and process

### 6.1 Who owned what

| Team member | Owned | Evidence (PRs, files) |
|---|---|---|
| Name (EID) |  |  |
| Name (EID) |  |  |
| Name (EID) |  |  |
| Name (EID) |  |  |

### 6.2 Roles

> One table per member. Every member contributes to all four roles.
> "Attended meetings" is not a contribution; "wrote the stress test that
> found the race in the work queue (PR #41)" is.

**Name (EID):**

| Role | What this member did in it | Evidence |
|---|---|---|
| Technical Lead / Architect |  |  |
| Project Manager |  |  |
| Concurrency Specialist / Performance Engineer |  |  |
| Software Engineer / QA Lead |  |  |

### 6.3 How we worked

> Numbers from the repository: pull requests, reviewers, what CI runs,
> how issues and milestones were tracked. Then where the process broke
> down.

### 6.4 Retrospective

> Half a page: what worked, what did not, what you would do differently.
> Specific actions, not "communicate more".

---

## 7. Reproducing our results

- **Repository and tag/commit:**
- **Build (and modules to load):**
- **Job scripts (allocation, queue):**
- **Command for each figure and table:**
- **Input data — source and how to get it:**

> Before submitting, one teammate follows this section word for word from
> a fresh clone on the target machine.

---

## References

> Papers, documentation, libraries, and any adapted code with its source
> and license. One consistent format.

## Appendices

> Not counted toward ten pages. Every appendix is referred to from the
> report.

---

> **Before you submit:** ten pages or fewer plus appendices · one PDF ·
> every name and EID · the proposal's success criterion quoted beside the
> measured result · every number names machine, input, and runs · every
> performance result explained with a measurement · sanitizer results
> reported · every member in 6.1 and 6.2 with evidence for each role ·
> submitted version tagged and rebuilt from a fresh clone.
