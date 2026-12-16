# Results: checking the advisor's acquisition function

*Status: 4 Dec 2026. The work behind each section is in the notebooks named in it.*

## The short version

1. **The paper's numbers are real.** Every number in Tables 1 and 2 matches the advisor's raw data,
   re-running the code gives the same results, and the math in the code checks out. We found no bugs.
2. **The new acquisition rule helps a little, and the help comes from the "curvature" part, not from the
   automatic λ.** In the paper's own data, removing the curvature part makes things worse, but swapping the
   automatic λ for a fixed λ = ½ changes nothing.
3. **Across 96 random obstacle layouts, the automatic λ is no better than picking a fixed λ.** Any fixed λ
   between 0.1 and 1 does about as well. Only λ = 0 (ignore the gradient entirely) is clearly bad.
4. **The bigger finding is a safety problem.** In about 1 out of 5 random layouts, the learned safety filter
   sends the arm spinning out of control and it hits an obstacle. This happens with every learning rule,
   including the advisor's. With the true obstacle map it never happens.
5. **One thing we don't understand yet:** random layouts are 5–20× harder for the learned filter than the
   paper's layout, even when the obstacles stay off the arm's path.

---

## How to read the numbers

**Deviation** is the score used everywhere below. At every moment, the controller wants to apply some
torque to follow its path. The safety filter sometimes overrides it to stay away from obstacles.
Deviation is the average size of that override, in N m. **Lower is better**: a filter that is unsure
where the obstacles are overrides more often and more strongly than one that knows.

- A perfect filter that knows the true obstacles (we call it the **oracle**) scores 0.46 N m on the
  paper's layout.
- The advisor's rule scores 2.65 after learning.

**"Could be noise" vs. "clearly real."** We ran each rule on the same scenarios with the same starting
data, so we can compare them scenario by scenario. When we say a difference is *clearly real*, we mean
it is too consistent across scenarios to be luck (statistically, the 95% confidence interval does not
include zero). *Could be noise* means the scenarios disagree too much to tell.

**The rules being compared:**

| Name | What it does |
|---|---|
| **proposed** | The advisor's rule from the paper: λ is set automatically from the arm's speed (eq. 48) |
| **fixed λ = 0 … 1** | Same as proposed, but λ is held constant. λ = 0 only learns the distance to obstacles; λ = 1 only learns the direction away from them |
| **GIBO** | Only learns the direction (no distance, no curvature part) |
| **no curvature** | Proposed, minus the curvature part |
| **static** | No curvature part and λ fixed at ½ (the paper's own comparison) |
| **λ-hybrid** | Your earlier rule |

---

## 1. Did the advisor's results replicate? Yes. (`01_validation.ipynb`, 52 of 52 checks pass)

- **Tables 1 and 2:** we recomputed all 126 numbers (averages and spreads) from the advisor's saved
  run data. Every one matches what is printed in the paper.
- **Re-running the code:** we re-ran 6 of the advisor's simulations from scratch. The results were
  identical to the saved ones, down to the last decimal.
- **The math in the code:** the filter needs to know, at each moment, how far the arm is from an
  obstacle, which direction is "away", and how the obstacle's edge curves, plus how unsure it is about
  each. The code computes these with exact formulas. We recomputed every one the slow, obvious way (by
  nudging the arm's position a tiny amount and seeing what changes). They agree.
- **The acquisition rule does what the paper claims:** the paper says its score for a candidate
  measurement equals how much that measurement would shrink the filter's uncertainty. We tested this
  by actually adding the measurement and measuring the shrinkage. They match.
- **No slow buildup of rounding errors:** the code updates a large matrix one measurement at a time,
  670–1300 times per run. At the end it still matches a fresh calculation.
- **The filter's optimizer:** on 2000 random problems it gives the same answers as a standard
  commercial-grade solver.

**Verdict: no implementation errors found.**

---

## 2. What do the paper's own results actually show?

We compared rules run by run on the paper's layout. M is how many measurements the robot takes every
20 ms (more measurements means faster learning).

**Proposed vs. GIBO:**
- With 2 or 4 measurements, proposed is clearly better: its deviation is about 0.3 N m lower, roughly
  10–20% less filter override.
- With 1 measurement, the difference could be noise.

**Is it the curvature part or the automatic λ that helps?** The paper's comparison rules answer this:
- Removing the curvature part makes proposed clearly worse (by about 0.25 N m) with 2 and 4 measurements.
- Replacing the automatic λ with a fixed λ = ½ (the "static" rule vs. "no curvature") changes nothing at
  any M: the differences are 0.01–0.08 N m, and all could be noise.

So **the curvature part is what helps. The automatic λ, which the paper presents as a contribution,
has no visible effect.**

**Other things worth mentioning to the advisor:**
- The paper's "earlier rule" comparison uses an early draft of your λ-hybrid (one where the gradient
  part barely changed between candidates), not the version you actually used.
- The arm's motor torque is never limited in the simulation (peaks of 92–190 N m in the paper's runs).
- Prop. 3 assumes the filter acts continuously. The code applies each torque for 1 ms.
- The number of starting measurements was raised from 10 to 40 between paper versions. With 10, some
  runs could not prove the start was safe, but the advantage over GIBO was bigger. The paper should say
  why 40 was chosen.

---

## 3. First Monte Carlo attempt: what went wrong (and what we learned)

**Plan:** test the rules on 96 random layouts (24 obstacle arrangements × 4 starting positions) instead of the
paper's single layout.

**What happened:** 30 of the 96 scenarios broke. The filter was stuck with no safe option for most of
the run, and the results were unusable. That turned out to be two separate problems.

### 3a. The "runaway": the arm spins out of control

We traced one broken run moment by moment:

1. At t = 2.0 s, the arm is pressed against an obstacle, nearly stopped, while the path it's supposed
   to follow moves on without it.
2. At t = 2.57 s, the arm frees itself and starts moving at about 4 rad/s (normal speed is up to 7).
3. The filter keeps a safety margin for how unsure it is about the curvature of the obstacle's edge.
   **That margin grows with the arm's speed squared**: double the speed, four times the margin.
4. To meet the bigger margin, the filter pushes the arm harder away from the obstacle. That makes the
   arm faster, which makes the margin bigger, which makes the filter push harder.
5. In 13 milliseconds the arm goes from 5 to 404 rad/s, with the filter commanding 31,000 N m.
   Nothing in the simulation limits the motor torque, so nothing stops it.

The numbers from that moment show the curvature margin taking over:

| Arm speed (rad/s) | Safety margin from curvature uncertainty |
|---|---|
| 4 | 47 |
| 10 | 250 |
| 22 | 997 |
| 40 | 3232 |

Once flung far enough, the arm leaves the area where the simulated obstacle map is defined
(±4.05 × ±3.15 rad, `advisor_sim/sim.py:16`). Outside that area the map fades to nothing and behaves
like a fake wall. **So leaving the map area is a consequence of the runaway, not its cause.**

With the true obstacle map (the oracle), the arm never goes faster than 7.3 rad/s.

### 3b. Huge overrides without a runaway

Many scenarios that didn't run away still had deviations of 10–40 N m (the paper has 2.6). The arm
fell up to 3.4 rad behind its path. When that happens, the controller's requested torque grows with
the lag, so the deviation partly measures "how far behind the arm fell", not just how well it learned.

### Things I got wrong along the way (corrected)
- I first blamed obstacles sitting on the path. That was wrong: how much an obstacle overlaps the path
  does not predict which layouts break. One layout with almost no overlap (0.03 rad) broke, while the
  one with the most overlap (0.49 rad) was fine. The paper's own obstacles also overlap the path (by
  0.17 rad).
- I labeled a run "stuck" if the arm fell more than 1 rad behind its path. But in the paper's own
  layout the arm falls up to 1.46 rad behind, so that label is too strict. Only the "runaway" label is
  used in the results below.
- I guessed the random layouts are harder because the arm approaches the obstacles faster. The data
  don't support that either.

**Still open:** why is a random layout so much harder for the learned filter than the paper's, when the
oracle hardly notices the obstacles? The paper's layout may simply be an easy case.

---

## 4. Second Monte Carlo: obstacles kept off the path (`03_lambda_study.ipynb`)

**What changed:**
- Every obstacle now stays 0.1–0.3 rad away from the entire path. With the true map, the filter never
  has to override at all (oracle deviation = 0). **So any override by a learned rule is purely the
  cost of not knowing where the obstacles are**, which is exactly what a better acquisition rule
  should reduce.
- Each scenario was run once instead of twice, to save time. In the first attempt, repeat runs differed
  by only about 2.5%.
- Every run now records its top speed and largest torque, so runaways are counted instead of hidden.

Data: `outputs/acq_mc_2026-12-04_142814/` (1152 runs, 8 minutes, no crashes).

### 4a. Runaways happen with every learning rule, and they are the only way the arm crashed

How many of the 96 scenarios ended in a runaway:

| Rule | Runaways |
|---|---|
| Oracle (true map) | **0** |
| Proposed (advisor's rule) | 19 |
| Fixed λ = 0.1 to 1 | 15 to 21 |
| GIBO | 17 |
| No curvature | 21 |
| λ-hybrid (yours) | 13 |
| Fixed λ = 0 | **3**, but it overrides 3.7× as much as proposed: it's so cautious the arm rarely gets fast |

- In the runaways, the arm reached 600–2900 rad/s and the filter commanded up to 3 million N m.
  Two runs blew up to infinity.
- **21 runs ended with the arm inside an obstacle, and every one of them was a runaway.** Every run
  without a runaway stayed safe the whole time.
- It isn't just "bad layouts". In the 40 scenarios where some rule ran away, most of the other rules'
  runs (258 of 440) didn't. Whether it happens depends on which measurements the robot happened to take.

**Why this matters most:** the paper's filter is meant to be safe with 99% probability. Here, with
obstacles *off* the path, it crashes in about 1 of 5 scenarios, whichever learning rule is used. The
cause is the speed-squared loop in 3a. Questions for the advisor:
- Shouldn't the simulation limit motor torque?
- Does the 1 ms step size break the paper's continuous-time safety proof (Prop. 3)?
- Why does the paper's layout never trigger this?

### 4b. Automatic λ vs. fixed λ (the 56 scenarios where nothing ran away)

The advisor's rule averaged **14.9 N m** of deviation here. For each other rule, the table shows how its
average compares, and in what share of scenarios it beat the advisor's rule.

| Rule | Average deviation compared to the advisor's rule | Beats the advisor's rule in | Real or noise? |
|---|---|---|---|
| Fixed λ = 0 | 3.7× as much (+40 N m) | 7% of scenarios | **clearly worse** |
| Fixed λ = 0.1 | same (−0.5%) | 57% | noise |
| Fixed λ = 0.25 | 7% less | 59% | **slightly better**, just barely real |
| Fixed λ = 0.5 | same (+0.5%) | 52% | noise |
| Fixed λ = 0.75 | 3% more | 43% | noise |
| Fixed λ = 0.9 | 5% more | 39% | noise |
| Fixed λ = 1 | 5% more | 41% | noise |
| GIBO | 5% more | 43% | noise |
| No curvature | 7% more | 27% | noise (close to real) |
| λ-hybrid (yours) | 7% more | 38% | noise |

What this says:
- **The automatic λ barely moves.** It stays between 0.11 and 0.17 almost all the time, so in practice
  it acts like a fixed λ of about 0.15.
- **Any fixed λ from 0.1 to 1 works about as well.** The best fixed value (0.25) is slightly *better*
  than automatic.
- **λ = 0 is the only bad choice:** if the robot never learns which direction is "away", the filter
  stays very cautious.
- **Automatic λ doesn't pick the right λ for each scenario.** Scenarios where a high λ works best don't
  get a higher automatic λ than others.
- **Against GIBO, no curvature and your λ-hybrid, the advisor's rule is 5–7% better on average**, the
  same direction as the paper, but with 56 scenarios we can't rule out noise. No curvature comes closest
  to a real difference: the advisor's rule beats it in 73% of scenarios.

### Bottom line
- How λ is chosen doesn't matter, as long as it isn't 0.
- The advisor's rule may beat GIBO slightly, mainly thanks to the curvature part, but the effect is small
  across random layouts.
- The runaway safety problem is much bigger than any difference between learning rules, and should
  be raised first.

---

## Where things are
- `01_validation.ipynb`: replication and math checks (section 1, 2)
- `02_run_monte_carlo.ipynb`: runs the Monte Carlo; settings, scenario pictures, progress
- `03_lambda_study.ipynb`: analysis and plots (section 4)
- `outputs/acq_mc_2026-12-04_135207/`: first attempt (section 3, kept for reference)
- `outputs/acq_mc_2026-12-04_142814/`: second attempt (section 4)
