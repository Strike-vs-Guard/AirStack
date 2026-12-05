# PixelHJ — RSS 2027 Stage 1 Outline (v2)

Stage 1 extended abstract: 5 pages of content + 1 page of references. No supplementary material. Due Dec 4, 11:59pm AoE.
Reviewers score two things, each 1–4: **Value of Hypothesis** and **Feasibility of Conclusion** (can the plan support *or falsify* the hypothesis by Apr 16?). They also write an **Extension Charter** of experiments we must then run.

`[TODO]` marks facts only the authors can fill in. `[VERIFY]` marks citations recalled from memory: check each one before citing, because the CFP desk-rejects papers with hallucinated references.

## Working titles

- *Where Should Uncertainty Live? Tube States and Risk Measures for Reachability Safety Filters on Hierarchical Robots*
- *Constant Disturbance Bounds Break Safety Filters on Agile Hierarchical Robots*
- *Certifying Agile Flight Through a Black-Box Autopilot with Hamilton–Jacobi Reachability*

## Page budget

| Section | Pages |
|---|---|
| 1. Introduction | 1.1 |
| 2. Related work | 0.4 |
| 3. Problem formulation | 0.5 |
| 4. Method | 1.0 |
| 5. Hypotheses, predictions and test plan | 0.7 |
| 6. Preliminary results | 0.9 |
| 7. Stage 2 plan | 0.3 |
| 8. Implications and conclusion | 0.1 |

Figures: Fig. 1 (motivating failure), Fig. 2 (pipeline: where each error source enters), Table 1 (hypotheses and tests), Table 2 (route results).

---

## 0. Abstract (~150 words)

- Safety filters are usually layered on top of a black-box low-level controller. They absorb its tracking error into a constant disturbance bound.
- Claim: for agile robots tracking error depends on the command, so a constant bound is either unsafe at speed or conservative at low speed.
- Proposal: a design rule. Structured, command-dependent error goes **in the state** (a governed-reference tube state, keeping HJ at 7-D). Stochastic sensing error goes **in the risk measure** (CVaR).
- Testbed: quadrotor through PX4, with a limited-FOV depth camera.
- Preliminary evidence: on 30 goal routes in three unseen rooms, PixelHJ reached 30/30 goals with 0 collisions. A retrained observation-conditioned baseline (OCR) reached 5/30 and no filter 8/30.
- Stage 2 plan: tests that can falsify each hypothesis, and what we learn if they do.

## 1. Introduction (1.1 pp)

**P1: The setting, aimed at the whole community.**
- Deployed robots are hierarchical. A filter or planner commands a low-level controller that it treats as a black box: PX4 on drones, the Spot API or an RL locomotion policy on quadrupeds, whole-body controllers on humanoids.
- What the safety filter controls is that **closed loop**, not the rigid body.
- Common practice takes one of two routes:
  - a simple model plus a constant disturbance bound (observation-conditioned reachability, CBFs on kinematic models, FaSTrack with one tracking-error bound);
  - the full dynamics, which is intractable for grid HJ beyond about 7-D.

**P2: A failure we observed (Fig. 1).**
- OCR is a strong learned reachability filter. Retrained on our 3-D problem, it still flew into obstacles.
- Before every contact, its value was already negative and it was filtering.
- Measured velocity differed from the command by 0.5–1.6 m/s, while its disturbance estimate sat at its 1 m/s cap.
- Given PixelHJ's value function in place of its network, OCR's own filtering rule entered no obstacle.
- The cause was the model of the closed loop, not the filtering rule.
- Fig. 1: commanded vs measured velocity, and OCR's disturbance estimate, leading up to a contact. Inset: OCR's trajectory vs PixelHJ's on the same route.

**P3: The central question and the design rule.**
- Question: *Which errors should a reachability filter represent in its state, and which in its risk measure?*
- Proposed rule (Fig. 2 / table):

| Error source | Character | Where it belongs |
|---|---|---|
| Autopilot tracking lag | structured, command-dependent | state: tube ζ (H1) |
| Limited FOV | structured, depends on history | map memory (H2) |
| State estimation | stochastic, roughly Gaussian | risk measure, at query time (H3) |
| Depth perception | stochastic, heavy-tailed | risk measure, in the map (H3) |

**P4: Hypotheses, one sentence each** (full versions in §5).
- H1: tube state vs constant bound.
- H2: memory vs FOV-only.
- H3: CVaR vs k-σ inflation.

**P5: Why the answer matters either way.**
- If confirmed: filters on autopilots, locomotion policies and whole-body controllers should model command-dependent tracking error explicitly, and we show a tractable way to do it.
- If refuted: constant bounds are validated in this regime, and we report where tube models break down.
- In both cases practitioners learn which uncertainties need which treatment.

**P6: Contributions.**
1. The design rule and a filter built on it.
2. Preliminary evidence in high-fidelity sim (PX4 SITL in the loop).
3. Tests, specified in advance, that can falsify each hypothesis, with a fixed interpretation for each outcome.

## 2. Related work (0.4 pp)

Each group: what it assumes, and the assumption we test. Cite only work directly tied to the central problem.

- **Tracking-error bounds and governors.**
  - FaSTrack (Herbert et al., CDC 2017) [VERIFY]; Planning, Fast and Slow (Fridovich-Keil et al., ICRA 2018) [VERIFY]; reference and command governor survey (Garone, Di Cairano, Kolmanovsky, Automatica 2017) [VERIFY].
  - They assume a fixed tracking-error bound per planning model or speed mode.
  - We make the tube a **state** of one value function, driven by the command. `[TODO: the exact source the governed reference follows]`
- **Learned and observation-conditioned reachability.**
  - OCR / "One Filter to Deploy Them All" (arXiv:2412.09989) [VERIFY]; DeepReach [VERIFY].
  - They assume a constant disturbance bound (OCR) or a learned high-dimensional value.
  - We test the constant bound directly.
- **Online reachability under partial observability.**
  - Bajcsy et al., CDC 2019 (incremental, warm-started HJ in unknown environments) [VERIFY].
  - Our difference: `[TODO: closed-loop tube state + 3-D FOV + evidence grid; state precisely]`.
- **Risk-sensitive reachability.**
  - Chapman et al., CVaR reachability [VERIFY venue/year].
  - Our difference: a per-step CVaR at query time and in the map, rather than a trajectory-level risk-sensitive dynamic program. Say this openly.
- **Dimensionality reduction for HJ.**
  - System decomposition, Chen et al. [VERIFY].
  - An alternative way around the 7-D limit; one sentence on why we don't use it.

Tone: name the assumption each work makes, not where it fails.

## 3. Problem formulation (0.5 pp)

- **Plant: the closed loop.**
  - PX4 plus rigid-body quadrotor; full state `[TODO: list the 16 dimensions]`.
  - The filter sends velocity setpoints at 50 Hz (MAVROS `setpoint_raw/local`). PX4 is a black box.
- **Observations.**
  - Depth camera with FOV `[TODO]`.
  - State estimate x̂ with covariance Σ.
- **Safety filter problem.**
  - Given a nominal command u_nom from any pilot or planner, output the command closest to u_nom that keeps the closed loop out of the obstacle set.
  - "Least restrictive" means as close to u_nom as possible. Measured as intervention size and fraction of oracle speed.
- **Assumptions.**
  - Static environment.
  - The tube model is identified offline, once per platform.
  - The estimator is not catastrophically failed. Detecting estimator failure is **out of scope**: we observed a PX4 EKF failure after a contact, with odometry 3 m off, and no covariance-based method can handle that.
- **Metrics** (defined once, used everywhere):
  - collision: true clearance of the 0.1 m body sphere drops below 0; rotor-disc contact (0.385 m) also reported;
  - success: within 0.2 m of the goal within 50 s, with no collision;
  - mean speed;
  - fraction of oracle speed (oracle = full map, true state);
  - intervention size, ‖u − u_nom‖.

## 4. Method (1.0 pp)

Stage 1 requires the method to be fully specified. No "something something".

### 4.1 Governed reference and tube state (H1)

- Grid dimensions `[TODO: name all 7]`.
- How ζ evolves with the command: `[TODO: equation]`.
- How the linear tracking model and tube bound are identified from PX4 closed-loop data `[TODO]`. Soundness rests on this.
- The filter rule: the value threshold, and how u is chosen.
- ζ is computed from *measured* velocity, so estimation error enters ζ as well (link to §4.3).

### 4.2 Incremental map and warm-started solve (H2)

- An evidence grid accumulates depth observations.
- **Unknown space is treated as occupied**, except a free corridor of radius 0.35 m from the drone to the camera frustum.
- Commanded velocity must stay inside the FOV (forward and vertical components inside the frustum, lateral = 0). This is a stated limitation.
- Warm start: re-solve from the previous value when the map changes. `[TODO: solve time per update]`

### 4.3 Risk via CVaR (H3)

- **State estimation, at query time.**
  - Draw samples or sigma points of (x, ζ) from N(x̂, Σ).
  - Filter on V_CVaR = CVaR_α[V(x⁽ⁱ⁾)].
  - Costs N grid lookups and no re-solve.
- **Depth, at map time.**
  - A heavy-tailed depth noise model sets each voxel's occupancy probability in the evidence grid.
  - The obstacle set gets a CVaR_α margin before the HJ solve. One solve per map update, as before.
- **What this guarantees.** A per-step risk bound, not a trajectory-level guarantee: risk-sensitive dynamic programming is not time-consistent.
- **Why CVaR and not k-σ inflation.** For a near-linear V and Gaussian noise, CVaR *equals* k-σ inflation. It differs only for nonlinear V or heavy-tailed noise. H3 makes this a prediction (§5).
- α = `[TODO]`; number of samples N = `[TODO]`.

## 5. Hypotheses, predictions and test plan (0.7 pp, mostly Table 1)

### H1 (tube state)
- **Claim.** Treating command-dependent tracking error as a tube state ζ:
  - (a) keeps the drone collision-free under PX4 closed-loop dynamics at commanded speeds up to 5 m/s;
  - (b) is less conservative than any single constant disturbance bound that is also collision-free.
- **Prediction.** As commanded speed increases, a constant bound either collides at high speed or is over-conservative at low speed. The tube state outperforms every constant bound on collision rate vs mean speed.
- **Tests.**
  - Speed sweep on the 30-route protocol.
  - Arms: PixelHJ; PixelHJ with ζ frozen at its maximum; PixelHJ with a constant bound swept over a range; OCR.
  - Loss from the linear approximation: Monte-Carlo PX4 rollouts from states the filter labels safe. Report the false-safe rate and the over-conservative rate.
- **Falsified if:**
  - a tuned constant bound matches PixelHJ's trade-off within the confidence interval; or
  - the 95% upper bound on PixelHJ's collision rate exceeds 5% (about 60 collision-free flights are needed to show ≤5%).
- **If it fails, we learn:** a scalar bound is enough in this regime (practitioners can keep it), or the speed and acceleration range where the linear tube model fails.

### H2 (memory)
- **Claim.** With a limited-FOV camera, solving on an incrementally built map closes most of the gap between FOV-only and a full-map oracle, without adding collisions.
- **Prediction.** The incremental map recovers at least `[TODO: e.g., half]` of the gap in fraction of oracle speed and in success rate. The gain is concentrated on routes that require turning back into space seen earlier.
- **Tests.**
  - Three arms with the same network: FOV-only, incremental, full map.
  - Routes designed to require turning around: dead ends, U-turns.
- **Falsified if:** the gap is negligible, or a stale or drifting map causes collisions.
- **If it fails, we learn:** how much of a limited-FOV filter's conservatism comes from forgetting rather than from the FOV itself, which bounds when mapping is worth its cost.

### H3 (risk measure)
- **Claim.** Filtering on CVaR_α keeps the collision rate within the α-implied level, and is less conservative than k-σ inflation tuned to the same collision rate.
- **Prediction.**
  - The advantage comes mostly from heavy-tailed depth error.
  - It nearly vanishes for Gaussian state noise.
- **Tests.** Noise injected in sim:
  - odometry: Gaussian; then bias and drift with real-VIO statistics `[TODO: source]`; then `TRUE_STATE=0` with PX4's EKF;
  - depth: Gaussian; then heavy-tailed (flying pixels, dropouts on thin geometry);
  - arms: no mitigation, k-σ inflation at several k, CVaR at several α;
  - miscalibration: give the filter Σ/2 and check how quickly safety degrades.
- **Falsified if:** k-σ matches CVaR (the simpler method is enough), or the collision rate overshoots the target (calibration is the bottleneck).

## 6. Preliminary results (0.9 pp)

**Setup: state exactly what was flown.**
- AirStack + Isaac Sim + Pegasus, PX4 SITL in the loop.
- Rooms: three held-out rooms (182, 39, 55); routes 7 m or longer; 5 of the 10 routes per room have a blocked straight line.
- Same path pilot (up to 5 m/s) for every method; only the filter differs.
- **Idealized conditions:**
  - true state (`TRUE_STATE=1`);
  - the filter reads the true room, not the depth camera;
  - walls are visible but non-colliding, so collisions are scored by true clearance;
  - one flight per route.

**R1: goal routes (Table 2).**

| Method | Success | Collision | Mean speed | Least clearance (median) |
|---|---|---|---|---|
| PixelHJ | 30/30 | 0/30 (95% UB 10%) | 1.05 m/s | +0.43 m |
| OCR (retrained, 3-D) | 5/30 | 25/30 | 0.73 m/s | −0.26 m |
| No filter | 8/30 | 22/30 | 2.98 m/s | −0.54 m |

- OCR does worse than no filter. Its value is below threshold on 99% of steps, so it slows the drone without keeping it out of obstacles.
- On the 15 routes whose straight line is blocked: PixelHJ 15/15, OCR 0/15, no filter 3/15.

**R2: the failure mechanism (Fig. 1, from §1 P2).**
- With PixelHJ's value function in place of its network, OCR's rule is safe.
- This **motivates H1, but does not test it**: R1 compares two whole methods. The ζ-frozen ablation in §5 isolates the tube.

**R3 (if it can be flown tonight).** One route set with Gaussian odometry noise: no mitigation vs CVaR. This gives H3 initial evidence.

**What is not yet shown, stated openly.**
- PixelHJ flies at about a third of the unfiltered speed and changes 98% of commands. Whether that conservatism is necessary is H1(b).
- Sensing is perfect: that is H2 and H3.
- n = 1 flight per route.
- The 0.1 m body sphere is smaller than the airframe (rotors reach 0.385 m).

## 7. Stage 2 plan (0.3 pp)

Seven weeks, Feb 26 – Apr 16. Each step yields a result on its own even if a later step fails.

| Week | Experiment | Tests |
|---|---|---|
| 1–2 | Speed sweep, ζ-frozen ablation, constant-bound sweep; Monte-Carlo rollouts against the computed BRT | H1 |
| 2–4 | FOV-only vs incremental vs full map on turnaround routes | H2 |
| 3–5 | Noise-injection sweep, including miscalibrated Σ | H3 |
| 4–5 | Second platform in sim (different airframe or PX4 gains), with the tube identified again | Generality of H1 |
| 5–7 | ModalAI hardware in the lab (culminating, conditional on H1–H3 in sim) | All |

- **Charter items to propose ourselves:** the second platform and hardware, at a size we choose.
- **Code and data release:** promise only what will be public by camera-ready. Breaking a promised release counts as a "Breach of Commitment" under the CFP.

## 8. Implications and conclusion (0.1 pp)

- Implications, not hypotheses:
  - safe teleoperation for collecting agile demonstrations;
  - least-restrictive safe sets for online planners.
- Close by restating the design rule, and what we learn from it whether the hypotheses hold or not.

---

## Cut from v1 (and why)

- **BRT volume comparison vs OCR vs DeepReach:** volume means nothing without ground truth. Replaced by the H1 rollout test. DeepReach could come back as a charter item, answering "why not learn the full-dimensional value?", but only if scored with rollouts.
- **"OFTDA's BRT doesn't change with velocity":** true by construction, so not a finding.
- **Humanoids as the headline:** reduced to the hierarchical-controller argument in §1 P1.
- **Teleop → imitation learning and the planner as hypotheses:** cannot be finished by April. A study with human pilots would also need ethics review. Now implications (§8).
- **Naming:** use "OCR" throughout (not OFTDA).

## Tonight's checklist

- [ ] Fill the `[TODO]`s in §3–4, which Stage 1 requires: the 16-D and 7-D state definitions, ζ dynamics, tube identification, governor source, α.
- [ ] Verify every `[VERIFY]` citation.
- [ ] Anonymity:
  - no links;
  - no lab logos in figures;
  - AirStack described in the third person;
  - self-citations phrased as "in previous work".
- [ ] Unmodified RSS template; 5 pages + 1 of references; no page numbers.
- [ ] LLM-use disclosure: encouraged, not required.
- [ ] Optional: the R3 noise run.
