# DCEK-GES v0.2.1: a code-governed control kernel for LLM agent cycles

**Scientific and engineering report**

| | |
|---|---|
| Author | Roberto De Biase |
| Date | 20 December 2026 |
| Version described | DCEK-GES 0.2.1 |
| Document status | Research report, not peer reviewed |

> **This document describes scientific research.** It presents an experimental software artefact, how it was verified, and the experiments still needed. It is not a product description, and it does not claim that artificial general intelligence (AGI) has been achieved or approached. Every quantitative result in Sections 5 and 6 comes from deterministic tests with scripted or simulated models. **No live language model has been run through this system.** Sections 2 and 8 state hypotheses and plans, and they are labelled as such.

## Abstract

Agents built on large language models (LLMs) are often asked to track their own state, respect their own limits and judge their own success. DCEK-GES (*Dot Cognitive Evolution Kernel: Genome, Epigenome and Goal Scheduling System*) tests the opposite arrangement. Ordinary code owns the state, budget, permissions, stopping rules and log of a goal-directed cycle, while the model only acts, classifies and validates inside fixed contracts. A claim of success counts only if a separate validation step confirms it with evidence that code can check.

We describe the transition function, the admission rules, the event-sourced log and the source-coverage check introduced in version 0.2.1. We report exhaustive model checking on seven configurations (4,282 states, 85,640 transitions, no violations), 29,080 checks of the admission rules, and mutation testing that detected all 1,306 non-excluded mutants. We also report a negative result. Version 0.2 had the same perfect mutation score and still contained ten defects: six found by an external review and four found while replicating that review. Several of them let the system declare success it had not demonstrated. We discuss what this implies for verifying agent controllers, and we propose a falsifiable, equal-budget experiment to test whether a multi-agent "laboratory" adds anything to a single agent with an independent verifier.

## 1. Purpose and scope

The long-term question behind the project is whether a system built around a model with frozen weights can become progressively more general through external structure: verified memory, tools, independent criticism and adaptive organisation. That question cannot be studied with a controller that reports success when it has not been shown. Version 0.2.1 therefore addresses a narrower prerequisite: **can the conditions under which an agent cycle declares success be specified, enforced by code and tested?**

In scope:

- a deterministic controller for goal-directed cycles, with explicit limits;
- rules that decide when a claimed success is accepted;
- recovery after interruptions, without silently repeating actions that have effects;
- verification of the above.

Out of scope, and not implemented: memory between cycles, autonomous generation of goals, learning, multi-agent execution, and any evaluation of a real model's behaviour. The "epigenome" in the project name currently corresponds to a single integer, the *caution* level. The biological vocabulary is a naming convention, not evidence of biological or cognitive properties.

## 2. Research hypotheses

None of these hypotheses has been tested yet. Each is paired with an observation that would count against it.

| | Hypothesis | Evidence against it |
|---|---|---|
| H1 | At equal budget, code-owned state and evidence-gated success reduce unsupported claims of success compared with the same model working without them | The rate of false success does not fall, or falls only because correct solutions are also rejected |
| H2 | At equal budget, one agent plus an independent verifier with tools solves more unseen problems than one agent that spends the same budget on repeated attempts | No difference, or repeated attempts do better |
| H3 | For decomposable problems, a small laboratory of specialised roles solves more problems than the single agent with a verifier of H2 | No advantage at equal budget on unseen tasks |
| H4 | Verified memory between cycles produces improvement that persists and transfers to new problems | The gain disappears on unseen tasks, or when memory is reset or shuffled |

H4 is the only hypothesis that bears directly on generality. It cannot be tested with version 0.2.1.

## 3. Background

**Self-assessment is unreliable.** Huang et al. [1] report that LLMs struggle to correct their own reasoning without external feedback, and sometimes get worse. Zheng et al. [2] find that strong models used as judges agree with human preferences in over 80% of cases, but show position, verbosity and self-enhancement biases. Both results argue against letting the same model act and certify.

**Evidence must be traceable.** Rashkin et al. [3] define attribution as whether a statement is supported by an identified source. DCEK-GES automates only the weakest part of that idea: whether a quotation really occurs in a source that was read. Whether the quotation supports the conclusion remains a judgement.

**Text that an agent reads can attack it.** Greshake et al. [4] show that instructions planted in retrieved data can take control of LLM applications. Debenedetti et al. [5] respond by design, with a protective layer that keeps untrusted data from changing program flow. DCEK-GES shares that architectural stance, but offers no comparable security proof.

**Run-time enforcement.** Schneider [6] characterises the policies that can be enforced by monitoring execution. The harness described here is a monitor of this kind: it can prevent forbidden transitions, but it cannot guarantee that useful work gets done.

**More agents are not always better.** Kim et al. [7] compare 260 configurations with standardised tools, prompts and compute. Relative to a single agent, multi-agent results range from +80.8% on decomposable financial reasoning to −70.0% on sequential planning. Cemri et al. [8] derive 14 failure modes from more than 1,600 annotated multi-agent traces. Dylan et al. [9], using one frozen 7B model, find no significant advantage for a planner-executor-critic team over a single agent on ALFWorld (0.769 against 0.754, *p* = 0.80), although the team used 1.8 times more evaluation calls. These results motivate the design in Section 8, where the single agent receives the full budget.

## 4. System design

### 4.1 Principle

The model never holds the state of the cycle. It returns data, and code decides what that data is allowed to change.

```mermaid
flowchart LR
    OP[Responsible person] -->|STOP, PAUSE, RESUME| H
    subgraph CODE[Deterministic code]
        H[Harness<br/>budget, permissions, recovery] --> K[Kernel<br/>pure transition function]
        G[Admission rules] --> K
        H <--> L[(Append-only log<br/>hash chain)]
        T[Tool gate]
    end
    subgraph MODEL[Model, program or person]
        A[Actor]
        C[Classifier]
        V[Validator]
    end
    H -->|one goal at a time| A
    A -->|tool requests| T
    A -->|observation| C
    C -->|claimed event| G
    C -->|claimed success| V
    V -->|verdict, evidence, gaps| G
```

| Component | Responsibility |
|---|---|
| Genome | Immutable, validated configuration: stages, repairs, limits, capabilities, budget, confidence threshold. Identified by a SHA-256 digest |
| Kernel | Pure and total transition function, with no input/output, clock or randomness |
| Admission rules | Which channel may emit which event, and what authorises a `VERIFIED` |
| Harness | Runs one action at a time; applies budget, permissions, stop signals and recovery |
| Log | Append-only SQLite table with a hash chain; the state can be recomputed from its events |
| Adapters | Actor, classifier and validator, played by a script, a person or a language model |

### 4.2 Formal model

A genome fixes an ordered list of stages, each with a caution threshold $\theta_j$ and a flag $\rho_j$ marking the stage, at most one, that reconciles new evidence. It also fixes $D$ repair goals, a maximum number of steps $T$, a maximum caution $C$ and a maximum number of retries $R$.

The state contains a status, the set $V$ of verified stages, the repair depth $d$, the caution $c$, a flag $f$ for unreconciled evidence, the steps used $t$ and the retries used $k$. The stages still required are:

```math
P(V,c,f)=\{\, j\notin V \;:\; c\ge\theta_j \;\lor\; (f\land\rho_j) \,\}
```

The current goal is the deepest open repair or, if there is none, the first stage in $P$. Operational events act as follows.

| Event | Effect | Halts when |
|---|---|---|
| `VERIFIED`, with $d>0$ | Closes the current repair, $d \leftarrow d-1$. The parent goal is **not** certified | |
| `VERIFIED`, with $d=0$ | Adds the first required stage to $V$; clears $f$ if that stage reconciles evidence | |
| `GAP` | Opens a repair, $d \leftarrow d+1$, and raises caution | $d = D$: `DEPTH` |
| `UNVERIFIED` | Goal stays open, caution rises | |
| `FAILED` | Goal stays open, caution rises, $k \leftarrow k+1$ | $k = R$: `RETRIES` |
| `NEW_EVIDENCE` | Sets $f$ and reopens the reconciling stage | no such stage: `REVIEW` |

Caution never exceeds $C$. After each event, any verified stage that comes after the first required stage is invalidated and must be repeated. With $d'$ and $P'$ denoting the updated values, the cycle is `DONE` if and only if $d'+|P'|=0$. Otherwise the event is accepted only if the work left still fits the remaining steps:

```math
(t+1)+d'+|P'|\le T
```

If it does not fit, the cycle ends in `BUDGET` without wasting the step. `STOP`, `PAUSE`, `DENIED`, `REFUSED`, `UNCLEAR`, `CONFLICT`, `CONTEXT_CHANGED` and `EXHAUSTED` halt or suspend the cycle and consume no steps. Unrecognised input leads to `INVALID`. Terminal states never restart, and a paused cycle resumes only on an explicit operator command.

### 4.3 What authorises a success

Let the classifier return an event with confidence $q$, and let $\tau$ be the confidence threshold of the genome. The rules are applied in this order:

1. An event that its channel may not emit becomes `UNKNOWN`. In particular, text read during an action cannot emit `RESUME`.
2. `STOP`, `PAUSE`, `DENIED` and `REFUSED` are always honoured, whatever the confidence.
3. If $q$ is not a number, is greater than 1, or is below $\tau$, the result is `UNCLEAR`, which requires a person.
4. Any event other than `VERIFIED` passes unchanged.
5. A claimed `VERIFIED` is accepted only if the validator returns `PASSED`, at least one item of evidence contains a letter or digit, and no gap is declared. `REFUTED` becomes `FAILED`. Everything else becomes `UNVERIFIED`.

With a language model as validator, code also searches for every quotation, word for word, in the sources read during that same action. One quotation that cannot be found voids the verdict.

### 4.4 Source coverage

Some goals concern *every* source, for example "assign a class to each card". Checking only the quotations that are present cannot reveal a source that was never opened. Version 0.2.1 therefore lets a goal declare the admissible classes, which makes every source mandatory. Code then checks that:

1. the list of expected sources and their SHA-256 digests are written to the log when the cycle opens, before any action, and are identical on every resumption;
2. each source was read during this action, with the expected content;
3. the answer has exactly one line per source and names no unknown source;
4. the class is admissible, and the quoted passage comes from that same source;
5. the validator has also quoted at least one passage from each source.

If check 2, 3 or 4 fails, the validating model is not called: the answer is already known to be incomplete. The missing items are logged and passed to the next attempt. The command line applies check 1 automatically; a program that uses the library directly must pass the list to the harness itself.

### 4.5 Interruption, replay and late results

Each action writes an *intent* before it starts and an *outcome* when it ends. An intent without an outcome means that the action was interrupted and that its effects are unknown. Read-only actions may resume under the same intent. Any other action goes to human review, even if pause and resume commands were logged in the meantime. An outcome that arrives while the cycle is paused stays in the log, marked as not applied, and is not shown to later actions as an established result.

### 4.6 Trust boundaries

| Concern | Enforced by code | Not covered |
|---|---|---|
| State and limits | The model cannot change them | Someone with write access to the host |
| Tools | Only capabilities granted by the genome | Misuse of a granted tool |
| Untrusted text | Enclosed in delimiters derived from its own hash; it cannot emit `RESUME` | A model persuaded by the text it reads |
| Spending | Checked before every action; costs of failed actions are counted | Cost is known only afterwards, so the last action can exceed the cap |
| Stopping | Checked between actions and before every model call | A call already in progress |
| Log integrity | The hash chain exposes accidental changes | An attacker who recomputes the chain |

## 5. Verification

### 5.1 Method

The executable specification is separate from the kernel. It combines traces derived by hand from the written rules, exhaustive exploration of reachable states, random walks checked by a separate observer program, and a grid of inputs for the admission rules. Mutation testing [10] then measures how sensitive these checks and the unit tests are: one small defect at a time is introduced into the source, and at least one check must fail.

The properties checked on every reachable state include:

- no limit of the genome is ever exceeded;
- `DONE` holds exactly when every required stage has been verified;
- closing a repair never certifies its parent goal;
- halting events consume no steps, and terminal states are absorbing;
- from every active state completion is still reachable, and `BUDGET` occurs exactly when it no longer is. This is compared with an exhaustive search, not with the formula used by the kernel.

### 5.2 Results

Measured on 20 December 2026 with Python 3.12.10 on Windows 11.

| Check | Result |
|---|---|
| Hand-derived traces | 25 traces, 84 steps, all matching |
| Model checking | 7 genomes, 4,282 states (344 active), 85,640 transitions, no violations |
| Random walks | 2,800 walks, 726 completed, no violations |
| Admission rules | 29,080 checks, no violations |
| Defects planted by hand in the kernel | 12 of 12 detected |
| Original v0.2 tests, unmodified | 226 of 228 passed; the 2 failures are expected (Section 6.3) |
| New v0.2.1 tests | 84 of 84 passed |
| External reviewer's criteria, run unmodified | 8 of 8 met (3 of 8 on v0.2) |
| Incomplete sets of sources accepted as `VERIFIED` | 0 of 6 (6 of 6 on v0.2) |

| Module | Mutants detected | Excluded as equivalent or tuning |
|---|---:|---:|
| Kernel | 168 of 168 | 0 |
| Admission rules | 57 of 57 | 0 |
| Contracts | 50 of 50 | 0 |
| Harness | 360 of 360 | 6 |
| Log | 73 of 73 | 3 |
| Model adapter | 598 of 598 | 1 |
| **Total** | **1,306 of 1,306** | **10** |

Eight harness mutants were detected because a test exceeded its time limit; all the others were detected by a failed check. The command line, the genome module and the scripted adapters were not mutated.

## 6. External review and corrections

### 6.1 Findings

Version 0.2 was examined by an external reviewer, itself an AI system. We reproduced its six findings with probes written independently, then ran the reviewer's own scripts and obtained the same results. All six were confirmed.

| # | Situation | v0.2 | v0.2.1 |
|---:|---|---|---|
| 1 | Validator approves but lists missing items | `VERIFIED` | `UNVERIFIED` |
| 2 | Evidence made only of whitespace | `VERIFIED` | `UNVERIFIED` |
| 3 | Confidence above 1 (1.2, 95, infinity) | `VERIFIED` | `UNCLEAR` |
| 4 | Non-repeatable action interrupted, then pause and resume | Executed twice | Human review |
| 5 | Outcome arriving during a pause | Not applied, but shown to the model as verified | Logged as not applied, not shown |
| 6 | Classification with missing sources | `VERIFIED` for any non-empty subset | `UNVERIFIED`, with the missing sources listed |

The replication exposed four related defects, also corrected:

- a non-repeatable action was executed again if its outcome had arrived during a pause, even without an interruption;
- a second goal type had the same coverage defect as finding 6;
- sources changed between two runs of the same cycle were not noticed;
- a line of dashes was accepted as a quotation.

### 6.2 Where the corrections differ from the recommendations

- Coverage is checked in the actor's answer, not in a list compiled by the validator, so it does not depend on one model summarising another.
- Evidence must contain a letter or a digit. "Not empty after removing spaces" would still have admitted dashes and invisible characters.
- Interrupted read-only actions resume without human review, because reading twice has no effects.

### 6.3 Two tests that had fixed the defect in place

Two original tests now fail. Both treated a classification as successful after one source out of three had been read, which is finding 6. They have been left unmodified and are reported as expected failures, with corrected replacements in a separate suite.

### 6.4 What this shows

Version 0.2 also detected all of its 1,072 mutants. Its tests were highly sensitive to changes in the code, and the code faithfully implemented incomplete rules. **Mutation testing measures whether a defect in the code would be noticed, not whether the rules are right.** The ten defects were found by reading the rules against their purpose and by probing cases that the specification had not considered. The practical lesson is to treat adversarial review of the specification as a verification step in its own right, with its own replication.

## 7. Limitations and threats to validity

- **No real model has been evaluated.** Prompts, criteria, budgets and the required answer format are untested starting values. How often a real model would follow the format is unknown.
- **The semantic roles are unmeasured.** The system controls what happens after a classification, not whether the classification is right. A genuine quotation may still fail to support its conclusion.
- **Shared authorship.** The kernel, specification and most tests have the same origin. A misunderstanding common to all of them would remain invisible to the methods of Section 5.
- **AI-based review.** The external reviewer was also an AI system, and no independent human expert review is documented. Errors common to current models may have survived.
- **Bounded exploration.** Model checking covers seven genomes exhaustively, not every possible genome. A modified genome should be checked before use.
- **Limited mutation operators.** Text, including prompts, is not mutated.
- **Single process, single action.** Concurrent execution and parent-child cycles are not supported. Both would be needed for a multi-agent laboratory.
- **Small synthetic example.** The worked example has three fictitious source cards and says nothing about realistic scale.

## 8. Proposed experimental programme

Nothing in this section has been carried out. The order matters: measuring the judges comes before comparing organisations that depend on them.

### 8.1 Phase 1: measuring the classifier and validator

Build a set of action outcomes labelled by people who do not see the system's verdict. Include incomplete evidence, indirect denials, conflicting sources, genuine but irrelevant quotations, and refuted results. The critical metrics are the rate of false `VERIFIED` and the rate of missed `DENIED`.

The set must be large enough to support the claim being made. If no false `VERIFIED` is seen in $n$ cases that should be rejected, the one-sided 95% upper bound on the true rate is $1-0.05^{1/n}$, the exact form of the "rule of three" [11]:

| Cases with zero errors | Upper bound on the error rate |
|---:|---:|
| 59 | 5.0% |
| 100 | 3.0% |
| 149 | 2.0% |
| 299 | 1.0% |

### 8.2 Phase 2: SLAB-00, a minimal comparison

| Arm | Configuration |
|---|---|
| S | One agent that spends the whole budget on repeated attempts and selects its own answer |
| V | One agent plus an independent verifier that has tools |
| L | A fixed laboratory with three roles: proposer, specialist with tools, critic |

Design constraints:

- **Same conditions.** Same base model, tools, tasks and total budget in tokens and euros. Arm S is essential: without it, a gain in V or L could simply reflect extra attempts.
- **External ground truth.** A solution is correct according to an answer key, executable tests or blinded human judges, never according to the system's own `VERIFIED`. Otherwise the system would be grading itself.
- **Unseen tasks,** fixed in advance and balanced between decomposable problems, strictly sequential problems and problems with conflicting sources.
- **Preregistration** of tasks, primary outcome, sample size and stopping rule.

The primary outcome is the proportion of correct solutions at equal budget. The primary comparison is L against V, and V against S is secondary, with correction for multiple testing. Further outcomes are false `VERIFIED`, cost per correct solution, and the correlation of errors between roles.

Because every arm attempts the same tasks, results are paired and can be analysed with McNemar's test [12]. The table gives the number of tasks needed for 80% power at a two-sided 5% level, using Connor's formula [13]. It depends on how often exactly one of the two arms succeeds.

| Only the weaker arm succeeds | Only the stronger arm succeeds | Difference | Tasks |
|---:|---:|---:|---:|
| 5% | 15% | 10 points | 155 |
| 10% | 20% | 10 points | 234 |
| 15% | 25% | 10 points | 312 |
| 10% | 30% | 20 points | 77 |

A simulation of the second row with 4,000 replicates gave a power of 0.81. With independent samples, distinguishing 60% from 70% would need 356 tasks per arm. Results for separate task families need their own sample sizes: a study sized for the overall effect cannot settle them.

### 8.3 Decision rule

If L does not beat V at equal budget, the laboratory adds complexity without demonstrated benefit, and adaptive multi-agent selection should not be built on it. If L wins only on decomposable tasks, as Kim et al. [7] would lead one to expect, the next question is whether a simple rule based on task structure chooses the right organisation as well as an adaptive one.

Memory, adaptive selection and richer "epigenetic" parameters should be added one at a time. Each should be compared with a frozen, a reset and a shuffled version of itself. A parameter whose removal changes nothing is telemetry, not adaptation.

### 8.4 Engineering prerequisites for a laboratory

Each specialist should run in its own cycle, with its own genome, budget share, permissions and log, and the parent cycle should accept only results that pass the admission rules. Specialists must be started by the controlling code. If a hosted agent starts its own sub-agents, the controller cannot enforce budget, permissions or stopping on them. Evidence must also extend beyond quotations to reproducible computations, tests and simulations.

## 9. Relation to artificial general intelligence

Chollet [14] argues that intelligence should be measured by how efficiently new skills are acquired, not by skill at given tasks. Morris et al. [15] classify systems by both performance and generality. By either standard, version 0.2.1 provides no evidence of progress towards AGI: it acquires no skills, and no performance has been measured.

Its possible contribution is methodological. Evidence of growing generality would require improvement that (a) persists over time, (b) transfers to unseen domains, (c) holds at equal resources and (d) disappears when the proposed mechanism is removed. Testing this needs a system whose claims of success can be trusted and audited. DCEK-GES is an attempt to build that instrument.

## 10. Engineering notes and reproducibility

- **Implementation.** Python, with no third-party dependencies for the kernel, harness, checks and tests. About 3,300 lines of source and 3,400 lines of tests, including comments and blank lines.
- **Model adapter.** Written for one provider and never run against the live service. It was tested with a simulated model and, for the provider-specific part, with the real client library (version 0.97.0) connected to a local stand-in server.
- **Separated test suites.** The original v0.2 tests, the new tests and the external reviewer's package are kept in three folders. The first and third are byte-for-byte unchanged and are checked by SHA-256.
- **Language.** Source comments, messages and prompts are in Italian.
- **Availability.** The source code of version 0.2.1, its three test suites and the raw verification reports are in the [`DCEK-GES_v0.2.1`](../DCEK-GES_v0.2.1) folder of this repository. Version 0.2 is not published here, so the v0.2 columns in Sections 5 and 6 cannot be reproduced from this repository alone.
- **Optional dependency.** Eighteen of the original tests use the `anthropic` client library against a local stand-in server. They are skipped if the library is not installed.

Run the checks from that folder. The last command, which repeats the full mutation testing, takes several minutes:

```text
python -B tools/run_tests.py
python -B -m dcek check
python -B tools/mutation_test.py --json risultati/mutazioni.json
```

## 11. Safety, ethics and disclosure

- The work reported here used fictitious data, involved no human participants and made no calls to live AI services.
- Persistent memory, self-modification and scheduled autonomous activity are deliberately absent. Stopping and resuming are reserved for a person or for the controlling code.
- Running the adapter with a real provider would send the mission, the sources read and previous answers to a third party, and would cost money. It requires a separate decision.
- The software, its tests and this report were produced with the assistance of Claude (Anthropic). The external review was also produced by an AI system. Responsibility for the project rests with the author.

## References

Items marked "arXiv" were consulted for this report at abstract level only. Bibliographic data were checked against arXiv and Crossref on 20 December 2026.

1. J. Huang, X. Chen, S. Mishra, et al. *Large Language Models Cannot Self-Correct Reasoning Yet.* ICLR 2024. [arXiv:2310.01798](https://arxiv.org/abs/2310.01798)
2. L. Zheng, W.-L. Chiang, Y. Sheng, et al. *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* NeurIPS 2023 Datasets and Benchmarks Track. [arXiv:2306.05685](https://arxiv.org/abs/2306.05685)
3. H. Rashkin, V. Nikolaev, M. Lamm, et al. *Measuring Attribution in Natural Language Generation Models.* 2021. [arXiv:2112.12870](https://arxiv.org/abs/2112.12870)
4. K. Greshake, S. Abdelnabi, S. Mishra, C. Endres, T. Holz, M. Fritz. *Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection.* 2023. [arXiv:2302.12173](https://arxiv.org/abs/2302.12173)
5. E. Debenedetti, I. Shumailov, T. Fan, et al. *Defeating Prompt Injections by Design.* 2025. [arXiv:2503.18813](https://arxiv.org/abs/2503.18813)
6. F. B. Schneider. *Enforceable security policies.* ACM Transactions on Information and System Security 3(1):30–50, 2000. [doi:10.1145/353323.353382](https://doi.org/10.1145/353323.353382)
7. Y. Kim, K. Gu, C. Park, et al. *Towards a Science of Scaling Agent Systems.* 2025, version 3 of 2026. [arXiv:2512.08296](https://arxiv.org/abs/2512.08296)
8. M. Cemri, M. Z. Pan, S. Yang, et al. *Why Do Multi-Agent LLM Systems Fail?* 2025. [arXiv:2503.13657](https://arxiv.org/abs/2503.13657)
9. D. Dylan, A. Brennan, C. Murphy, N. O'Sullivan, C. Kelly, S. Walsh. *At Equal Inference Cost, Multi-Agent Structure Does Not Beat a Single Frozen Agent.* 2026. [arXiv:2609.04217](https://arxiv.org/abs/2609.04217)
10. R. A. DeMillo, R. J. Lipton, F. G. Sayward. *Hints on Test Data Selection: Help for the Practicing Programmer.* Computer 11(4):34–41, 1978. [doi:10.1109/C-M.1978.218136](https://doi.org/10.1109/C-M.1978.218136)
11. J. A. Hanley, A. Lippman-Hand. *If Nothing Goes Wrong, Is Everything All Right? Interpreting Zero Numerators.* JAMA 249(13):1743–1745, 1983. [doi:10.1001/jama.1983.03330370053031](https://doi.org/10.1001/jama.1983.03330370053031)
12. Q. McNemar. *Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages.* Psychometrika 12(2):153–157, 1947. [doi:10.1007/BF02295996](https://doi.org/10.1007/BF02295996)
13. R. J. Connor. *Sample Size for Testing Differences in Proportions for the Paired-Sample Design.* Biometrics 43(1):207–211, 1987. [doi:10.2307/2531961](https://doi.org/10.2307/2531961)
14. F. Chollet. *On the Measure of Intelligence.* 2019. [arXiv:1911.01547](https://arxiv.org/abs/1911.01547)
15. M. R. Morris, J. Sohl-Dickstein, N. Fiedel, et al. *Levels of AGI for Operationalizing Progress on the Path to AGI.* ICML 2024. [arXiv:2311.02462](https://arxiv.org/abs/2311.02462)
