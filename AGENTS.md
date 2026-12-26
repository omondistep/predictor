# Predictor Instructions

## Bettor Agent (opencode)

A sharp, self-improving betting agent ships in this repo (`.opencode/agent/bettor.md`).
It learns from the model, audits weaknesses, improves the pipeline, and produces
its own staking card. Select it in opencode, or use its commands:

| Command | What it does |
|---------|--------------|
| `/bettor audit` | Full weakness report (confidence calibration, anti-leagues, model-vs-model, bias corrections) |
| `/bettor book <slate>` | Bettor's own card: de-vigged edge, EV%, Quarter-Kelly stakes, league reliability |
| `/bettor improve <weakness>` | Implement a data-backed fix + verify against history |

Supporting toolbox (stdlib, read-only on `history.db`):
```bash
.venv/bin/python scripts/bettor.py audit            # weakness report
.venv/bin/python scripts/bettor.py audit --json     # machine-readable
.venv/bin/python scripts/bettor.py card <preds.json | links.txt>   # betting card
.venv/bin/python scripts/bettor.py slip <slip.txt>                 # multi-bet leg verdict (BET/PASS/KILL/NO-DATA) + card
.venv/bin/python scripts/bettor.py research <slip.txt>            # web-check agenda + evidence skeletons
.venv/bin/python scripts/bettor.py research <slip.txt> --apply    # merge evidence → re-priced verdict
.venv/bin/python scripts/bettor.py learn            # bias analysis + ML retrain
.venv/bin/python scripts/bettor.py settle           # resolve kelly_log rows whose matches finished
.venv/bin/python scripts/backfill_pages.py          # resumable: re-read Forebet pages to fill HT scores + repair scrambled odds
.venv/bin/python scripts/audit_league_reliability.py [predictions/report.html]  # per-league diagnosis
.venv/bin/python scripts/analyze_selections.py <selections.txt>       # settle pasted picks by real market + reserve gate
```
House rules the agent follows: no bet without +EV (odds de-vigged), ignore
samples < 25–30, Quarter-Kelly capped at 5%, scrap picks with red flags, never
commit unless asked. An **unmeasured league is not a proven one**: `unknown`
accuracy earns a 0.5 stake haircut, a competition measured at its own base rate
earns 0.75, only a proven positive edge earns a full stake, and a measured
negative edge is `COLD` and vetoed. A ticket that would exceed 100% of the
bankroll has its **lowest-EV legs cut** rather than having every stake scaled
down to fill the cap.

**League reliability is exact and base-relative.** `league_stats.py` replaces
`LIKE '<country>%'` with an exact normalized competition key. It measures each
market against the base rate of the selection actually picked, deduplicates
fixtures by Forebet match id, and grades `reliable` / `at_base` / `weak` /
`unknown` with a 25-pick floor and credibility-shrunk Wilson bound. Old
`Unreliable league (40% accuracy, 1883 matches)` warnings were country/market
pools of **scored picks**, not 1,883 games; those labels are gone. Run
`scripts/audit_league_reliability.py` to get one row per previously warned
competition: its old pooled warning, exact stats, failure class and correction.

**League damping is per-market, not pooled.** `predict.py` computes
`league_stats.market_stat` for O/U and BTTS separately: a measured
`reliable`/`at_base` grade earns factor 1.0, a measured `weak` grade 0.7, and
an unmeasured market (n < 25) falls back to the league-wide factor — the same
0.7/1.0 rule `reliability_factor` applies. A competition weak only in goals
markets is now damped there without dragging down its 1X2 record, and a
strong O/U record is no longer suppressed by an unrelated weak market.

**Two house gates keep the worst-priced legs off the ticket** (both stay
visible in the card's candidate list, annotated, never staked):
reserve/second-team fixtures are never bet, and a leg whose
(market, selection, confidence) bucket is **HELD** by the picks gate
(`data/reliability.json`, same ledger `predictions/picks_<ts>.html` uses) is never bet — only
RELIABLE/WATCH buckets are stakeable.

**No EV is quoted for a market whose prices fail `odds_guard` validation.** 88%
of stored odds are unusable, so a card that prices off them is quoting
fiction. Such picks are listed but annotated `odds failed validation — not
priced`.

The reserve/second-team scanner (`_RESERVE_RE` in `scripts/bettor.py`) treats
tokens like "II/III/B/2/U20/U21" in team names as B-teams. Senior clubs with a
Roman numeral in their official name (e.g. Willem II) are allow-listed in
`_SENIOR_CLUB_ALLOW` so they are not wrongly flagged; genuine reserve sides
(Juventus II, KRC Genk II, Zenit-2) still get blocked.

## Post-Match Calibration Agents (opencode)

A four-agent feedback loop lives in `.opencode/agents/` and turns finished
matches into calibration evidence. It is deliberately layered: independent
analysis, then synthesis, then an out-of-sample check, and only then (opt-in)
application.

| Agent | Mode | Job |
|-------|------|-----|
| `postmortem` | primary | Orchestrates the loop: selects resolved matches, fans out one analyst per game, hands findings to the synthesizer, sends proposals to the verifier, applies only APPROVED items with `--apply`, writes the batch report |
| `match-analyst` | subagent | ONE finished fixture per run: reconstructs the pick, scores it with `audit_reliability.resolve_selection`, compares Poisson/ML/Forebet, checks `odds_guard` and red flags, writes `data/postmatch/findings/match_<id>.json` |
| `calibration-synth` | subagent | Aggregates all findings by market/selection/confidence/league, respects the 25-30 floor and base-rate-relative rules, writes ranked proposals to `data/postmatch/proposals/batch_<id>.{json,md}` |
| `calibration-verifier` | subagent | Re-derives each proposal's evidence, retests it on a chronological holdout with a McNemar/SE noise check, writes APPROVE / REJECT / NEEDS-MORE-DATA to `data/postmatch/verdicts/batch_<id>.json` |

Run it with `/postmortem [--limit N] [--league ...] [--redo] [--no-results] [--apply]`.
Without `--apply` nothing is changed: you get findings, proposals and verdicts.
Generated artifacts stay under `data/postmatch/` (gitignored); the verifier is
the only thing standing between a plausible story and a model change.

## Report Files: `predictions/picks_<timestamp>.html` + card view + bettor card + slip

A prediction run writes **four** HTML files:

| File | What it is | Measured on resolved history |
|------|------------|------------------------------|
| `predictions/picks_<YYYYmmdd_HHMMSS>.html` | The gated report (see below) — the one to read | RELIABLE rows 58.1% vs a 45.7% base (+12.4pt, n=19,327) |
| `predictions/latest_<YYYYmmdd_HHMMSS>.html` (slate) or `predictions/<Team>_<YYYYmmdd_HHMMSS>.html` (single match) | The classic card view: every fixture as a card with confidence, reasoning and filters | 52.7% vs a ~43.0% base (+9.7pt, n=27,465); the Low bucket is only +2.7pt |
| `predictions/bettor_<YYYYmmdd_HHMMSS>.html` | The staking card: de-vigged edge, EV%, Quarter-Kelly stakes | Ticketed legs are logged to `kelly_log` (deduped per match/market/pick/odds) and settled by `bettor.py settle` / `audit` once results land; EV is still model disagreement, not edge |
| `predictions/slip_<YYYYmmdd_HHMMSS>.html` | Consensus slip: RELIABLE rows whose best bet is also the primary pick, at Medium+ confidence with ≥5pt model lift; priced legs (odds passed `odds_guard`) are separated from unpriced ones whose EV cannot be verified | Same RELIABLE selection as `picks` plus a quality floor — Low-confidence RELIABLE picks measured 48.2% hit / −9.0% priced ROI, the weakest published subgroup |

`predictions/index.html` is navigation only: it links the four files from one
completed run.

Every run also tees its terminal output into `logs/run_<YYYYmmdd_HHMMSS>.log`
(`logs/latest.log` points at the newest one), headed by the command and working
directory and footed by the exit code. Repeated or concurrent runs get separate
files, and a run never fails because the log could not be opened.

The card view leads each fixture with that same terminal-style quick read in
monospace (league context → flags → result → pick), and keeps the long
reasoning, model panels and odds tables behind a per-card **Full analysis**
disclosure. The compact block is escaped plain text, so team names and flag
messages cannot inject markup; the terminal output itself is unchanged.

Every generated report name carries a timestamp, so a new prediction run writes
a **fresh file** instead of replacing the previous output — consecutive runs get
different, time-differentiated names and older reports stay on disk.

**Mid-run progress is one file, not one per update.** A long slate refreshes
`predictions/progress.html` and `progress_slip.html` every 50 matches, in place,
and deletes them when the completed report is written. Without that, every
50-match publish stamped a new `picks_*`/`slip_*` pair — a 1,521-match run left
~60 partial files, each a different half-finished snapshot. `index.html` is
updated only at the end, from that run's explicit paths, so it cannot point at a
half-finished snapshot or mix `picks`/`latest`/`bettor` from different runs.

`predictions/highestsuccess_<ts>.html` is **opt-in** (`--high-success`), not
written by default. On a walk-forward holdout its hot-league picks scored 50.8%
against a 38.5% base (+12.3pt) while *all* 1X2 picks scored 49.9% against 38.7%
(+11.2pt) — a +1.1pt difference whose standard error is ~1.3pt. That is not a
measured edge, so the default output does not include another card view over
the same picks.

The legacy per-angle views (`best`, `consistent`, `high80`, `bankers`,
`batch_NNN`) remain opt-in via `pr --all-reports`. They reprint the model's
stated probability with no measured hit rate; the default run does not write
them.

The gate in the latest `picks_<timestamp>.html` works as follows.

It is gated on measured historical performance rather than on the model's own
stated probability. Each pick is looked up in `data/reliability.json` and
placed in one of three tiers:

| Tier | Meaning |
|------|---------|
| **RELIABLE** | ≥200 resolved historical matches of this exact (selection, confidence) pair, its credibility-shrunk hit rate beats the selection's unconditional base rate, and the 95% lower bound on that rate clears the same base rate by the full `min_edge_pts` |
| **WATCH** | Enough history to measure, but no edge over the base rate — shown, not recommended |
| **HELD** | Suppressed. No history, or the measured rate is no better than the market gets for free |

The base-rate test is the whole point. "Over 1.5 lands 88% of the time" is not
a signal — it is the definition of Over 1.5. What matters is whether the model
beats what you'd get by picking blind.

### Every fixture carries a best bet across all markets

Each row prints a **Best bet** cell: the best selection on that match drawn
from *every* market the feed prices — 1/X/2, both BTTS outcomes, the goal
lines — so the recommendation is not obliged to be the model's primary pick and
is not obliged to be 1/X/2. Two rank orders, in priority:

0. **+EV is a precondition.** A candidate that prices at or below zero is not a
   bet. When nothing on the fixture prices positive the cell prints
   **no +EV selection** and shows the least-bad price underneath as *pass* —
   a negative EV under a Best bet heading reads as a bet, which is the one
   thing it must not.
1. **Tier first, EV inside one tier.** Among the candidates that price
   positive, RELIABLE beats WATCH beats HELD, and `calibrated model
   probability × validated price − 1` only chooses *within* the winning tier.
   The reason is in the next section: EV is where the model's opinion of a
   price diverges from the market, and history measures that divergence as
   model error. A +100% EV on a bucket that never clears its base rate ranks
   below a +20% EV on one that does. The price itself must pass `odds_guard`
   or the candidate is not priced at all; a rejected price is printed as
   rejected, never as a number (88% of stored odds fail, so most rows say so).
2. **Model lift over base rate** — this fixture's calibrated probability minus
   what that selection lands on blind, used when nothing prices. Same
   tier-first order. It must be lift, not the ledger's bucket edge: the bucket
   edge is one number per bucket, so ranking on it names the historically
   juiciest *bucket* rather than the best match — which is exactly what the
   Bucket-edge column warns readers not to do.

The cell also carries the selection's own tier, so a fat EV on a bucket that
never clears its base rate is visibly not a recommendation. Two cell states are
warnings rather than picks: a HELD badge is accompanied by
`no measured evidence (n=…)` naming the sample the selection would be judged
on, and a best bet sitting more than 10pts from the de-vigged market prints
that gap next to its EV. Reserve fixtures never get a best bet: their measured
rates describe senior-team football.

### Expected value is model disagreement, not edge

Measured on 3,146 odds-valid resolved rows (9,438 side observations), binned by
how far the model sits from the de-vigged price:

| model − market | n | model says | market says | realised | model err | market err |
|---|---|---|---|---|---|---|
| −20pt | 614 | 30.5% | 51.5% | 53.4% | −22.9 | −2.0 |
| 0 | 4,221 | 29.5% | 29.5% | 30.3% | −0.8 | −0.8 |
| +20pt | 692 | 59.9% | 38.3% | 39.3% | **+20.6** | −1.0 |

Restricted to longshots (fair ≤25%, the odds range the big EVs come from): model
34.5%, market 13.6%, realised **12.7%** — market off 0.9pt, model off 21.7pt.
Where the model and the book disagree, reality follows the book; the model's
error scales with the gap. So `EV = model × price − 1` measures how wrong the
model is, not what the market missed: a reported `+144% EV` on a longshot
corresponds to roughly −6% at the true probability. This is why the best bet
ranks on tier first, why a gap over 10pts is printed next to the EV, and why
the largest EVs on a page are the least trustworthy numbers on it.

Followed through at real prices (vig included), the model's own confident 1X2
picks do not clear the market either: Home n=750 ROI −5.2%, Away n=445 −2.5%,
Draw n=689 +9.2% (the last drawn from the odds-valid subset, which AGENTS
flags as biased). The measured hit-rate gate — a bucket beating *its own base
rate* — remains the only number the history itself supports.

### Variance picks: priced at market, or a pick'em

The 25/12 live-slate half-time grading (n=6, hypothesis-generating only) split
cleanly on two shapes. **Wins** were mismatches the whole market saw: a large
expectation/table gap, both models agreeing at high magnitude, short odds
(1.18/1.33). **Losses** were efficient-market coin flips: model prob ≈ the
de-vigged price (no informational disagreement), thin 1X2 margin or level
expected goals with a live draw (p_draw ≥ ~0.20), and several picks ran
against the table.

`synthesis.fair_prob_for()` now returns the de-vigged market probability per
candidate (1X2/DC/DNB via `odds_guard` fair probs, O/U and BTTS via the
two-way devig, Forebet percentages as the no-odds fallback). Inside
`synthesize()` two flags fire:

- **`no_edge`** — `|model_prob − fair_prob| < 0.05` with model_prob < 0.72
  (heavy favourites are exempt: tracking a short price is expected, not
  remarkable). Costs 0.04 decision value.
- **`pickem`** — p_draw ≥ 0.20 and (1X2 margin < 0.12 or |exp_h − exp_a| <
  0.45); side picks in 1X2/DC/DNB lose 10% of decision value. Draw picks are
  exempt — the draw *is* the pick'em outcome.

Both flags annotate the candidate reason (`[variance pick: ...]`). When the
primary carries **both**, `predict.py` steps confidence down one level and
marks `_variance_pick`; `red_flags.detect_red_flags` also emits a high-sev
"No edge vs market" flag on the primary when model ≈ fair price (<60% prob).
The bettor agent treats doubly-flagged legs as PASS absent independent edge.

### The ledger key includes the market

A bucket is `"<market>|<selection>|<confidence>"` — `1X2|Home win|Medium-High`,
`O/U|Over 3.5|Medium`, `1H|Draw|Medium-High`. The market is part of the key
because "Draw lands 24% of the time at full time" and "Draw lands 40% of the
time at half time" are different facts, and pooling them measured each against
a base rate it had no business beating.

The gate scores a market the way the market is actually settled:

- **1H uses `ht_home_goals` / `ht_away_goals`.** Rows without HT scores are
  skipped, never filled in from the full-time result.
- **DNB draws are pushes** — excluded from both the hit numerator and the
  denominator, which is what "not a loss" means.
- Rows written before `our_market` existed are `NULL`; they are scored as
  full-time and counted in `unknown_market_rows` rather than dropped.

**Half-time gating is currently inert, and that is the correct outcome.**
~32k fixtures have full-time scores but only ~2.3k carry HT scores, so every
`1H` bucket is HELD. Do not "fix" this by borrowing full-time goals — that
would publish a bucket measured against the wrong scoreline. HT scores arrive
two ways: `pr results` collects them going forward, and
`scripts/backfill_pages.py` re-reads finished Forebet pages (which carry
`<span class="ht_scr">`) to fill history — resumable, ~3s/match, so run it in
batches (`--limit`) rather than expecting one sitting.

Because every `1H` bucket is HELD, `_demote_unmeasured_primary` in `predict.py`
would otherwise swap a thin-market candidate (typically a 1H pick) for a
measurable (RELIABLE/WATCH) alternative. **1H is now exempt from that swap**:
its buckets read HELD only because half-time scores are scarce, so the pick is
kept and `reliable_report` still labels it HELD (shown, not recommended) until
the HT backfill measures it. The 1H candidate is also no longer capped to Low
by the old `_cap_conf_if_unmeasured("1H", …)` quarantine, so it is back in the
candidate list. Measured on the 192 1H rows carrying HT scores, scored against
the half-time result: **40.6% against a 41.1% HT-Draw base** — at base rate,
not above it, which is why the gate keeps it HELD.

A HELD *bucket* is not an unmeasured *selection*, though: buckets are keyed by
confidence as well as market and pick, so `DC 1X @ High` can sit at n=112 while
`DC 1X` overall carries n=1,871. When the selection survives at some lower
confidence, `_demote_unmeasured_primary` keeps it and steps the label down
(`DC 1X: High → Medium-High`, via `_best_measurable_confidence`) instead of
swapping markets; only a selection unmeasured at *every* confidence — the 1H
case the rule was written for — is replaced. On the 19/12 slate that
distinction was the whole difference: all 135 demotions were thin slices of
measured selections, and the swaps moved those fixtures from 56.7% to 45.4%
(McNemar p=0.043) while barely moving against each pick's own base rate,
because `DC` lands 57–76% by definition and 1X2 home ~43%. Regression tests:
`TestDemoteUnmeasuredPrimary`.

### Reserve sides can never be RELIABLE

`reserve_filter.py` is the single authority on whether a side is a B-team, and
both `reliable_report.py` and `scripts/bettor.py` call it. A fixture with a
reserve side is forced to HELD and names the side, because the model's inputs
for a B-team describe the wrong players — measured performance on those rows
says nothing about the senior side it is named after.

Matching team names is a minefield. The marker is usually a Roman numeral or a
`B` (`Betis III`, `UD Almería B`, `Barcelona U19`, `Real Madrid Castilla`), and
`Willem II`, `FCSB`, `Kilb` and `NK Ivancica Iv.` are all senior clubs that an
earlier pattern wrongly flagged. Eastern-European second teams carry a hyphen
and a single digit — `Rubin-2 Kazan`, `Rodina-2 Moscow`, `Zenit-2` — and that
digit must be **one** digit, which is what separates them from senior clubs
named after a founding year (`SC Weiche-08`, `PK-35 Vantaa`, `TP-47 Tornio`).
Both directions are pinned by tests in `scripts/test_regressions.py`; re-scan
the full team-name population before changing the pattern.

### Base rates are measured, not assumed

`compute_base_rates()` in `scripts/audit_reliability.py` derives each base rate
from **every resolved match in history**, not just the ones the model predicted
— conditioning on the model's own picks would tilt the yardstick toward the
model's habits. Rates use the same time window as the hit rates they judge.

Two properties worth keeping:

- **Thin populations are still measured**, and labelled `measured on a thin
  population (n matches)`. A ±5pt base rate with visible provenance beats an
  invented constant. `DEFAULT_BASE = 0.40` is reserved for an empty database.
- **A self-check asserts every complement pair sums to 1.0** (`Over 2.5` /
  `Under 2.5`, `Yes` / `No`, …). A breach means `resolve_selection()` and the
  `COMPLEMENTS` table have drifted apart, which would silently corrupt every
  edge figure in the gate.

Measured over 19,780 resolved matches (all time):

| Selection | Base | Selection | Base | Selection | Base |
|-----------|------|-----------|------|-----------|------|
| Home win | 43.0% | X2 | 57.0% | Over 2.5 | 54.7% |
| Draw | 24.2% | 12 | 75.8% | Under 2.5 | 45.3% |
| Away win | 32.8% | Over 1.5 | 77.1% | Over 3.5 | 33.6% |
| 1X | 67.2% | Under 1.5 | 22.9% | Under 3.5 | 66.4% |

Correcting these from hand-picked constants moved the gate from 14 to 20
publishable buckets. The largest corrections were `Over 3.5` (42% → 33.6%),
`Under 3.5` (72% → 66.4%) and `Under 1.5` (27% → 22.9%) — the old constants
were badly wrong, and had been suppressing real edges on those lines.

Rebuild the ledger (auto-runs when missing or >7 days stale):

```bash
.venv/bin/python scripts/audit_reliability.py      # stamp odds + measure + write ledger
.venv/bin/python scripts/audit_reliability.py --days 365   # last year only
```

### The gate asks a *relative* significance question, not a fixed one

A bucket publishes when its credibility-shrunk hit rate beats the base rate
**and** the one-sided 95% Wilson lower bound of that rate clears that same base
rate by the full `min_edge_pts` — the bar the shrunk edge itself has to meet
(`Z_ONE_SIDED_95 = 1.645` in `scripts/audit_reliability.py`).

Both conditions are measured against *the selection's own base rate*, which is
the whole design: `Over 3.5` at 35% and `1X2 Home` at 55% are judged by the
same rule even though one can never win half its matches. There is no absolute
"must win more often than it loses" constant anywhere in the gate.

There used to be one — `min_hit_rate = 0.55` on the Wilson lower bound — and it
held 89 of 100 buckets off the page. Four-fold walk-forward comparison is why
it went: with the floor, 10 buckets judged, 8/10 kept their edge, +6.5 pts
out-of-sample (−44% shrinkage); with significance reduced to "clears base at
all", 28 judged / 23 kept — but `O/U|Under 1.5|Medium` (+0.6pt margin) and
`O/U|Over 3.5|Low` (+0.9pt) then published *and* failed out-of-sample. Asking
for the full 2pt margin keeps those two out while releasing seven genuinely
significant buckets the fixed floor was suppressing, giving **17 publishable
buckets today**. `--min-hit` survives as an opt-in absolute floor (default
`0.0`) for anyone who wants to reason about stakeability that way.

Without any significance test the gate tests its buckets at a flat threshold,
so some publish purely because they were the luckiest of the draws. Asking
whether the *lower* bound clears the bar is the stricter question: is the edge
big enough to survive being re-measured on fresh matches?

Validate the gate out-of-sample before trusting it:

```bash
.venv/bin/python scripts/validate_gate.py --folds 4
```

Each fold fits the gate only on its own past, then scores the approved buckets
on matches the fit never saw. Current results (relative 2pt bar, no absolute
floor):

| Folds | Judged | Kept edge | In-sample | Out-of-sample | Shrinkage |
|-------|--------|-----------|-----------|--------------|-----------|
| 2 | 11 | 10/11 | +10.9 pts | +10.1 pts | −7% |
| 3 | 18 | 16/18 | +10.9 pts | +9.4 pts | −14% |
| 4 | 26 | 23/26 | +10.8 pts | +8.9 pts | −18% |

The old absolute floor scored −26% / −21% / −20% on the same folds with a
third of the coverage. Edges still shrink out-of-sample — that shrinkage is the
honest number, and it is why the gate publishes a subset rather than everything
that beat its base rate in-sample.

### Fixtures are counted once

The same Forebet match can be stored two or three times: its URL turns up with
and without percent-encoding (`...-def-belgrano-%28vr%29-2443574` vs
`...-def-belgrano-(vr)-2443574`), and some fixtures were re-predicted on a later
run with a different pick. 152 such groups exist.

`fixture_key()` / `dedupe_fixtures()` collapse them by trailing Forebet match
id, keeping the earliest row, and both `measure()` and `compute_base_rates()`
apply it. Without it a double-stored match sits in the base-rate numerator twice
and the hit-rate denominator once, biasing every edge figure — and it inflates
`n` on a bucket that only ever saw one fixture, which the significance floor
would then read as strong evidence. It moves the base rates by <0.1pt and the
publishable set not at all (19/54 either way); it is here so the numbers mean
what they say.

Legacy per-angle reports (`best`, `consistent`, `high80`, `bankers`,
`batch_NNN`) are still available behind `--all-reports`. They each reprint the
model's stated probability with no statement of how often that kind of pick
actually lands, which is why they read as confident and are often wrong:

```bash
pr --all-reports links.txt
```

## Retention: generated output self-deletes after 36 hours

Every run writes new timestamped reports and Chrome re-downloads its caches, so
the folder only grows. `scripts/cleanup.py` enforces a **36-hour retention
window on generated files**, and an hourly systemd user timer runs it (armed by
`scripts/install.sh`; on Windows point Task Scheduler at `pr-clean --apply`).

```bash
pr-clean                       # dry run: show what would be deleted
pr-clean --apply               # delete now
pr-clean --apply --verbose     # list every file
pr-clean --install-timer       # hourly timer (also done by scripts/install.sh)
pr-clean --uninstall-timer
pr-clean --json                # machine-readable summary
pr-clean --ttl-hours 12        # override the window
```

What it *does* delete (nothing else is in scope):

| Target | Why it is disposable |
|--------|----------------------|
| `predictions/**` | Entire directory is generated HTML, gitignored; `history.db` is authoritative |
| `predictions/picks_*` titled `N/M done` + its `slip_*` | A mid-run progress snapshot is never a report; only the newest live one is kept, and the sweep runs before the 36h TTL |
| `**/__pycache__/*.pyc`, `*.pyo` | Re-built on the next import |
| `data/browser_profile/Default/{Cache,Code Cache,GPUCache,…}` + `Service Worker` caches | Chrome caches, re-fetched on demand |
| `data/browser_profile/component_crx_cache`, `extensions_crx_cache`, `GPUPersistentCache` | Chrome component downloads |
| `data/browser_profile/Default/Preferences.bad` | Malformed dump Chrome never reads (runaway files of 1.6 GB have been seen) |

What it **never** touches: source code, `history.db`, `seed/`, `ml_models/`,
`data/*.json` state (pending results, reliability, predictions), `links/`
slates, or the browser profile's identity files (`Cookies`, `Local State`) —
that profile holds the Cloudflare clearance `browser_fetch.py` depends on.

Safety properties, all pinned by `TestRetentionCleanup` in
`scripts/test_regressions.py`:

- **Dry run is the default.** Deletion needs `--apply`.
- **Allow-list, not age alone.** A file is unlinked only if it is under one of
  the roots above; the check is repeated immediately before `unlink`.
- **Symlinks are skipped**, never followed, and every resolved path must stay
  inside the repo.
- **Chrome running ⇒ browser caches skipped** (detected via `/proc` or
  `pgrep`); the timer retries next hour, so no cache is corrupted mid-run.

`pr-clean` is the alias; the timer unit is
`football-predictor-cleanup.timer` (`systemctl --user list-timers`).

## Data Integrity: stored odds are mostly unusable

`odds_guard.py` is the single source of truth for whether a price can be
trusted. An Oct 2026 audit of 19,778 resolved matches found **87.7% of stored
prices unusable**:

- **duplicate** (9,393 rows) — the pre-2026-09-22 legacy parser read the price
  of Forebet's own predicted outcome first, so a home forecast produced
  `home == draw` (1.75/1.75/3.30). 98% of duplicate rows have
  `forebet_pred='1'`.
- **favourite_mismatch** (5,666 rows) — the cheapest price is not the outcome
  Forebet ranks first. On duplicate-free rows the stored favourite agrees with
  Forebet's independent percentage only 23% of the time, worse than chance.
- **ok** (2,110 rows, 12.3%)

Consequences already handled:

- Six ML features (`odds_home/draw/away`, `implied_home_prob`,
  `odds_fb_value_home`, `odds_implied_overround`) were fitting scrambled
  numbers on 70.7% of training rows. `extract_features_from_db_row` now
  substitutes a neutral constant when validation fails, so no tree can split
  on a rejected price.
- No report or tool quotes an EV/ROI from *unvalidated* stored odds.
  `scripts/bettor.py` refuses to price a market whose prices fail validation.
  Historical ROI on the surviving subset ran to +145%, which is not a market,
  it is a bug — part of that was `audit_reliability` never subtracting losing
  stakes from `returns` (fixed; pooled RELIABLE priced ROI is now honestly
  ≈ −4.6% on 3,652 validated-price picks, matching an independent backtest).

**Forebet's own percentages are reliable** and remain a strong signal. They are
unaffected by any of this.

Never repair a rejected price — which slot is wrong is unknowable. Classify the
row and treat the price as missing.

## Canonical calibration rows

`calibration_log` accumulates one row per prediction run and per candidate
pick, so a single match easily carries several rows for the same pick (a
result-time log plus a `store_market_results` pass) and several rows for the
same market line (repeated runs, Over/Under pairs). Consumers that measure
"the pick's" accuracy or fit a per-line isotonic map need exactly one row per
match (the current primary pick) and one observation per (match, market,
line). Two helpers in `database.py` provide that:

- `get_canonical_calibration_rows()` — one row per resolved match: the row
  whose (market, our_prediction, confidence) matches the match's stored
  primary pick. Duplicates collapse to the earliest row; among rows sharing
  the earliest `created_at` the one with a non-null `model_prob` wins.
- `get_canonical_outcome_observations()` — one observation per
  (match_id, market, line) for O/U lines 1.5/2.5/3.5 and BTTS Yes. Over and
  Under collapse onto the Over side (`p_over` / `y_over`); Yes and No onto
  the Yes side (`p_yes` / `y_yes`). Lines outside 1.5/2.5/3.5 are not
  observed (the 4.5/5.5 high lines are out of scope for the O/U maps).

Writers were also cleaned up so future pollution stops:

- `update_result()` inserts the primary row only if no row for
  (match_id, market, our_prediction, confidence) exists.
- `store_market_results()` skips the match's primary pick (update_result
  logs it) and dedupes on the same key, so repeated runs add no duplicates.

The canonical rows/observations are what the calibration consumers read:
`calibration_learner.analyze_calibration()`, `_fit_outcome_maps()` (O/U
per-line maps), `calibration_report()`, `_auto_calibrate_thresholds()`
(threshold tightening), the `database.py` accuracy helpers
(`get_calibration_summary`, `get_market_accuracy`, `get_market_accuracy_history`,
`get_league_accuracy`), `league_stats._build_index()` (one record per
fixture + selection; O/U observations are expanded to their Over and Under
sides, BTTS to Yes and No) and `scripts/bettor.py audit`. Historical
(pre-cleanup) rows are still deduped by the same rules, so old duplicates
do not count.

### Dropped and refit legacy maps

Measured on clean canonical rows (chronological cutoffs, deduped
observations), these legacy `calibration_params.json` "markets" maps and
"outcomes" were dispositioned:

- **BTTS** — dropped (both the legacy map and the BTTS outcome map). Its
  measured Yes rate sits at its base rate, and a refit map made it worse
  out-of-sample.
- **DC** — dropped (mixed/harmful on clean rows). Its raw value is kept.
- **DNB** — kept, but refit cleanly from the stored 1X2 probabilities:
  DNB is the 1X2 distribution conditioned on a non-draw, so Home's DNB
  probability is p_home/(p_home+p_draw) (Away's is the mirror) and draws
  are excluded. `fit_dnb_market_map()` in `calibration_learner.py` fits
  the isotonic map; `calibration_params.json` now carries only
  `markets: {DNB}`.
- **1X2 / O/U legacy single-curve maps** — removed; the per-outcome
  (Home/Draw/Away) and per-line (Over 1.5/2.5/3.5) outcome maps remain.

## Calibration

`scripts/audit_reliability.py::calibration()` measures the **production 1X2
ensemble** (measured profile + Forebet + guard-validated 40% market anchor)
and uses each bucket's **actual mean stated probability**, not the bucket's
upper bound. Measured over 34,705 resolved rows the blend is slightly
**under**confident: stated 48.1% vs realised 50.8% (global multiplier
**1.056**; per-bucket ×1.007 at 30–40% up to ×1.157 at 70–80%).

The earlier "systematically overconfident ×0.931" reading came from scoring a
50/50 Poisson+ML average that ignored Forebet and the market anchor, and
labelling every 40–50% pick as 50%. Both defects inflated stated probability by
~5 points and flipped the sign; do not restore that calculation.

`reliable_report.py` multiplies every displayed probability by the measured
factor for its bucket, so the number on screen is the one history says to
expect. Declared confidence labels are *not* reliable and are never used to
gate output — realised accuracy is High 59.7%, Medium-High 53.0%, Medium 43.7%,
Low 29.4%.

`bettor.py audit` [A] reports calibration **per market**, not pooled: pooling
mixed base rates (DC ~74%, 1X2 ~47%) and read as spurious "underconfidence".
Per market the model is mostly *over*confident where it matters (1X2 High
60.1% vs 60% target, O/U Low 30.2% vs 30%, DNB Near Certain 28.6% vs 70%), so
confidence relabeling was evaluated and rejected — the RELIABLE ledger already
measures each (market, selection, confidence) bucket against its own base rate.
`bettor.py audit` now reads the canonical rows (one per resolved match), so its
numbers match the cleaned ledger.

## League sample weighting during retraining

`ml_model.train()` now requests league labels from `load_training_data()`
(new `with_league_labels=True` return value) and scales every training row's
sample weight by its league's measured factor, from the new `league_weighting`
module:

- each row's league is extracted by `row_league_label()` (DB rows carry
  `league`; game records may carry `league` / `competition` / `league_name`);
- the factor comes from `league_stats.reliability_factor`: reliable / at_base
  leagues get 1.0, weak / unknown leagues get 0.7 (unknown is not proven);
- unlabelled rows keep their weight.

The adjusted weights still flow into every learner via the existing
`sample_weights` plumbing (`MLPredictor.train` passes them to the
RandomForest / GradientBoosting / XGBoost / LightGBM fits), and `train()`
prints the per-league allocation (`league_weight_report` /
`print_league_weight_report`). `python league_weighting.py --report` prints
the same table for the current training set.

## Over 2.5 model (Dec 2026)

Over 2.5 is the primary O/U head (four-model ensemble, isotonic-calibrated
until this change). It had never seen Forebet's own goal-line rates even though
~98% of resolved rows carry them, and the O/U heads were still being
isotonic-calibrated on top of probabilities that were already close to the
realised rate.

Production-style chronological holdout — train on rows before 2026-09-01,
feature selection fitted on that window only, score the 18,289 ex-ante matches
after it:

| Head | Before | After |
|------|--------|-------|
| O/U 2.5 log-loss | 0.6754 | **0.6717** |
| O/U 2.5 Brier | 0.2413 | **0.2395** |
| O/U 2.5 accuracy | 57.2% | **58.3%** |
| Over 1.5 log-loss | 0.5493 | **0.5461** |
| Over 3.5 log-loss | 0.6271 | **0.6233** |
| 1X2 log-loss | 1.0302 | **1.0287** |
| 1X2 accuracy | 48.5% | **48.8%** |

What changed:

- **Nine Forebet goal-line columns are features** (`fb_over25_pct`,
  `home/away_over25_pct`, `team_over25_avg/diff`, `home/away_over15_pct`,
  `home/away_over35_pct`), appended after `ml_prob_over/under` so
  `POST_MATCH_FEATURES = {61,62,63}` and every earlier index keep their
  meaning. Missing rows fall back to the measured base rates (0.548 / 0.767 /
  0.338), never an invented constant.
- **They are not force-selected.** Mutual information picks the 2.5 group on
  merit. Forcing all nine into the 50-slot budget displaced independent 1X2
  features and cost 0.0035 1X2 log-loss for a 0.0002 O/U gain.
- **The feature cap is 55, not 50.** On the same holdout, 55 slots let the new
  columns in without displacing independents: O/U accuracy 57.9% → 58.3%,
  1X2 48.7% → 48.8%, Over 1.5/3.5 both improved. 60 slots added nothing.
- **O/U heads are left raw.** Isotonic calibration raised O/U log-loss across
  Sep–Nov folds (0.6697 raw → 0.6736 isotonic) while raw predicted 53.6% Over
  against 54.7% realised. `MLPredictor.train(ou_calibration_method="isotonic")`
  opts back in for comparison; the default is raw.
- **2.5 is a named line.** `predict_proba_line(X, "ou25")` and
  `ml_prob_over25` join the 1.5/3.5 interface, so the slate path treats every
  goal line uniformly.
- **The Platt map is opt-in and validated.** `MLPredictor.load` applies
  `ou_platt.json` only when it declares `active: true` and a positive
  `validated_logloss_gain`. `scripts/fit_ou_platt.py` now fits on the earliest
  60% of its evaluation window and validates on the latest 40% (the old random
  KFold leaked outcomes). The Dec refit gained 0.0003 log-loss, below the 0.001
  bar, so it is written `active: false` and ignored.
- **Stale calibration artifacts cannot win.** `save()` deletes calibration
  files for heads that are now raw, and `load()` trusts
  `meta.calibration_method_ou` over leftover files. Without this a retrain that
  left O/U raw silently kept loading the previous run's isotonic maps.

The performance gate is unchanged: these are model probabilities, not a claim
of betting edge. The ledger still requires a bucket to beat its own base rate
before any pick is staked.

## Ensemble weighting and price gating (Dec 2026)

1X2 and O/U 2.5 profiles are re-fitted chronologically on stored component
probabilities; stale `component_accuracy` attribution is not blended in.

- **1X2** `.25 Poisson / .60 ML / .15 Forebet` (34,705 rows; test log loss
  `0.9995` vs `1.0055` old, accuracy 51.7% vs 50.8%). A de-vigged 1X2 market
  anchor (`MARKET_ANCHOR_WEIGHT = 0.40`) applies only when
  `odds_guard.validate_1x2()` passes (guard-valid holdout 0.9309 → 0.9182).
- **O/U 2.5** `.30 Poisson / .60 ML / .10 Forebet` (2,678 rows; ML alone log
  loss `0.6619` vs Forebet `0.7304`; every expanding fold fitted a 0.93–1.00
  ML share among the two). `OU_MARKET_ANCHOR_WEIGHT = 0.40` applies only when
  `odds_guard.validate_ou()` passes (guard-valid holdout 0.6687 → 0.6628).
- **Per-league ML damping** requires the house 25-match floor and a measured
  `use_ml=False`; the pooled `default` bucket is no longer penalised.
- `synthesis.py` derives Forebet direction from Forebet's own percentages and
  prices every market only through `odds_guard`; rejected odds never affect
  consensus or edge.

## Recent-performance fixes (Oct 2026)

Measured on ex-ante 1X2 picks, Jul–Oct 2026 (9,145 rows). Created-after-kickoff
rows are excluded from the measurement but not yet from ML training.

- **1X2 Draw is never the primary pick.** Draw picks hit 25.6% against a 24.1%
  base rate; the ML's Home/Away call on the same rows hit 43.4%. A Draw primary
  is demoted to the model's favoured side at Low confidence (predict.py,
  "1X2 Draw is never the primary pick"). The ledger already withholds every
  1X2 Draw bucket, so this changes the raw pick, not the published report.
- **Half-time goals are never ML features.** `ht_home_goals` / `ht_away_goals`
  are written after the match; they were in the deployed feature set and are
  always unknown at prediction time. Indices 61–63 are neutralised and excluded
  by `POST_MATCH_FEATURES` in `ml_model.py`.
- **Pre-match Elo features** (`elo_diff`, `elo_home`, `elo_away`, indices
  128–130) come from `elo_pass()`, which rates only earlier results. Gain is
  marginal: a LightGBM walk-forward (Jul–Oct) showed −0.0072 log-loss; the
  production-model holdout (train <Sep 1, test ex-ante Sep–Oct) showed no
  measurable change.
- **High draw probability caps 1X2 side confidence (Nov 2026).** On 10,371
  resolved Home/Away picks, `p_draw >= 0.30` hits 39.2% (n=171) even when the
  side has a clear margin, against 54.4% (n=7,627) when `p_draw < 0.28`.
  The old rule only capped when the draw was within 10pts of the top pick;
  `_cap_conf_for_draw_risk()` now also caps from 0.30 regardless of margin.
  It changes ~75 historical rows (42.5% hit) and slightly improves the
  publishable Medium-High buckets without losing any gate approval. The card
  view prints a `⚠ Draw risk` badge and `data-draw-risk="1"`; both
  `scripts/filter_output.py` and `scripts/filter_output2.py` drop those cards,
  plus reserve/youth fixtures, instead of re-promoting them.
- Known open items: `O/U Over 4.5` hits 17.2% against an 18.4% base; 1H Draw
  is at base rate but has only 86 scored half-time rows to judge from.

## Core Commands

| Command | Description |
|---------|-------------|
| `pr <file>` | Run predictions for matches in a link file |
| `pr <url>` | Predict a single match URL |
| `pr results` | Scrape Forebet for scores, update DB + HTML reports |
| `pr --all-reports <file>` | Also write the legacy secondary reports |
| `pr --today` | Auto-fetch today's + tonight's (00:00–06:00) matches per league → `links/today.html` |
| `pr links/today.html` | Same thing — refetches the slate first if it was built on an earlier date |
| `pr --today --days 30 --high-leagues` | Fetch a 30-day slate containing only leagues with measured 1X2 accuracy ≥70% over ≥30 resolved picks → `links/high_30d.html`. Tune with `--min-league-accuracy` / `--min-league-matches`; `--out` overrides the path. Daily auto-refresh of that file reuses the parameters in its header |
| `pr --hot --today` (or `--tomorrow` / `--weekday` / `--weekend`) | Keep only leagues in good form: HOT/WARM over the last 7 days (the same rating as the card view's League (7d) badge), or — when the 7-day sample is too thin to rate — a long-run base-relative score ≥60 over ≥30 resolved picks → `links/hot_1d.html`, `links/hot_weekday.html`, … The `hot=1` header parameter is re-applied when the slate auto-refreshes |
| `pr --no-refresh <file>` | Predict a generated slate exactly as it sits on disk |
| `pr consensus` / `pr agreement` | Filter the latest card view to 1X2 consensus picks: all three sources agree, or Poisson + ML agree while Forebet differs |
| `pr output` | Filter the latest card view to picks whose exact competition is measured **above its own base rate** *and* where Poisson, ML and Forebet all agree on the 1X2 outcome → `predictions/output_<ts>.html`. Reserve/youth and draw-risk-capped cards are always removed; the weaker `models` tier is not kept |
| `pr --weekday` | Auto-fetch all Mon–Fri matches (this week if mid-week, next week if weekend) via Forebet's AJAX per day → `links/weekday.html` |
| `pr --weekend` | Auto-fetch all Sat–Sun matches (coming weekend; next weekend on Sunday) the same way → `links/weekend.html` |
| `pr --high-only <file>` | Only show High / Near Certain picks |
| `pr --no-ml <file>` | Classic Poisson only (no ML ensemble) |
| `pr --json <file>` | JSON output |
| `pr --workers N <file>` | Concurrent scrapes (default 4). Scraping is 93% of run time |
| `pr --analysis pipeline <file>` | Seven-step analyzer from `pipeline.py` (see "One CLI, two backends") |
| `pr --train-weights` | Train ensemble weights from historical predictions |
| `pr-clean [--apply]` | Delete generated files older than 36h (dry run by default; hourly timer) |

## Generated slates refresh themselves

`links/today.html`, `links/weekday.html` and `links/weekend.html` carry the
`.html` extension for historical reasons but hold one URL per line, and they go
stale silently: yesterday's `today.html` is a list of matches that have already
been played, so
`pr links/today.html` "succeeds" while predicting nothing bettable.

Two mechanisms prevent that wasted run:

- `_write_links_file()` stamps each generated file with
  `# generated <ISO timestamp> — N match URL(s)`. The reader already skipped
  `#` lines, so this costs nothing, and `_links_generated_at()` falls back to
  file mtime for older hand-made files.
- `_slate_needs_refresh()` treats a `today` slate as stale the moment the
  calendar rolls over, and `weekday` / `weekend` slates as stale past 12 hours.
  When stale, `pr <file>` re-fetches before predicting and says so.
  `--no-refresh` opts out.

Independently, a run whose fixtures are *all* already finished now ends with a
plain warning rather than a silent success. That combination is what made the
bettor card report "no bets" on a slate that had been overtaken by time.

Custom slates carry their generation parameters in the same header:
`[days=30 high=1 acc=70 n=30]` or `[days=1 hot=1]`. A slate named
`high_<N>d.html`, `hot_<N>d.html`, `high_hot_<N>d.html` or `today_<N>d.html` is
treated as daily (like `today.html`) rather than rolling (like
`weekday.html`), and `pr <file>` refreshes it with the parameters from that
header. The high-league filter matches the feed's `Country — League` label
against `calibration_log` via `_norm_league_key()` in `predict.py`, so
"measured accuracy" means the same thing it does in `pr --calibrate`. Leagues
with no resolved history are dropped, not assumed good. At the 70%/n=30 default
very few leagues clear the bar (overall 1X2 accuracy is ~52%), so the filter
prints the best rejected leagues to make lowering the threshold an informed
choice rather than a guess.

The hot-league filter (`--hot-leagues` / `--hot`) uses the same exact-league
index but asks a two-step question. First, recent form: a competition with a
usable 7-day sample is kept when it is HOT or WARM and dropped when it is COLD
(the thresholds are `_recent_rating()`'s, shared with the card view's League
(7d) badge: ≥5 scored picks, +5pt edge for hot, ≥ −2pt for warm). A
competition whose 7-day sample is too thin to rate falls back to its long-run
record, kept when the base-relative score is ≥60 (50 = own base rate) over ≥30
resolved picks. Unknown at both scales is dropped, never assumed good. The
recent-only version of this rule blocked nearly every fixture: only ~250 of
1,299 measured competitions have 5+ scored picks in a week. It applies to
`--today`, `--tomorrow`, `--weekday` and `--weekend`, and composes with
`--high-leagues`.

## Long Slates: incremental output and `--workers`

`links/weekday.html` holds ~946 matches. Serially that is ~45 minutes of
apparent hang. Two mechanisms fix it:

**Live output.** A run rewrites `predictions/progress.html` (and its paired
`progress_slip.html`) every 50 matches (`PUBLISH_EVERY`). Open it while the run
continues; it is always a whole-file snapshot, not an append, and it is deleted
when the completed `picks_<ts>.html` is written. Nothing else is written
*mid-run* — no `batch_NNN_<ts>.html` files, which is what the old batcher
produced (46MB across 15 near-duplicate files), and no fresh
`picks_*`/`slip_*` pair per progress update. The card view and
`bettor_<ts>.html` are written once, at the end of the run.

**Overlapped fetching.** Measured per match on live fixtures: 2.5s scraping
against 0.23s of analysis, so scraping is 93% of wall clock and it is spent
waiting on Forebet. `--workers` overlaps those fetches while analysis stays
serial in the consumer thread (SQLite is a single writer, and 0.23s is not
worth parallelising). Prefetch preserves input order, and a worker that
explodes yields a per-match error rather than killing the run.

Forebet throttles by **request volume per IP**, so the gain shrinks the longer
you run and eventually inverts. Measured on never-before-fetched fixtures, 40+
each, run long enough to reach steady state:

| Workers | Per match | Throughput |
|---------|-----------|-----------|
| 1 | 2.50s | 24.0/min |
| 2 | **1.71s** | **35.1/min** ← default |
| 4 | 1.89s | 31.7/min |
| 6 | 9.4s | throttled |
| 8 | 6.57s | throttled |

**Measure long, not short.** An earlier 8-fixture burst test put 6 workers at
1.00s/match and made it look like the sweet spot. It was an artefact: bursts
hide the throttle. A real 1,088-match run at 6 workers averaged 9.4s a match —
three times *worse* than serial. A speedup measured over 20 matches tells you
nothing about a 1,000-match run, which is the only case where speed matters.
Yields were identical at 1, 2 and 4 workers.

## One CLI, two backends

`predict2.py` was deleted. It was a hand-copied 497-line fork of the prediction
loop and it was silently broken: unlike `predict.py` it never called
`add_pending_result()`, so **none of its 2,183 predictions were ever queued for
result scraping and not one was ever resolved**. Its accuracy could not be
measured, and it had already drifted (no `--all-reports`, no report gating,
broken `--json` keys).

The analyzer it used was worth keeping, so it now lives behind one flag:

```bash
pr --analysis pipeline <file>     # or equivalently: pr2 <file>
```

Both backends share the loop, the DB columns and the report, which is the point:
`method_used` carries a `+pipeline` suffix on pipeline rows, so once results
come back the two are directly comparable. `pr2` remains as a two-line shim for
muscle memory — it now forwards to `pr --analysis pipeline` and, unlike the
fork, its picks get scored.

## Workflow

### 1. Predict matches
```bash
pr links.txt          # Run all links
pr data/links.txt     # Run all links (explicit path)
pr upcoming.txt       # Run upcoming matches
```

### 2. Update results (after matches finish)
```bash
pr results            # Scrape Forebet for scores → update DB + HTML → auto-learn
```

### 3. Learn from results (manual, if needed)
```bash
pr --calibrate            # Show accuracy stats per confidence level and league
```

### 4. View reports
- `predictions/picks_<YYYYmmdd_HHMMSS>.html` — **the gated report.** Open this one.
- `predictions/latest_<YYYYmmdd_HHMMSS>.html` — the full card view (single-match runs write
  `predictions/<Team>_<YYYYmmdd_HHMMSS>.html` instead, same format).
- `predictions/bettor_<YYYYmmdd_HHMMSS>.html` — the staking card.
- The remaining legacy views (`batch_NNN`, `best`, `consistent`, `high80`,
  `bankers`) are written only with `pr --all-reports`.

## How It All Fits Together

```
pr links.txt               → Predictions saved to history.db + HTML reports
                           → data/pending_results.json updated with new matches
                           → Cron scheduled to retrain model in 18h

pr results                 → Reads data/pending_results.json
                           → Scrapes Forebet for finished scores
                           → Updates history.db + HTML files
                           → Removes completed entries from pending file
                           → Auto-learn: analyze bias + retrain ML if 50+ new examples

Cron (scheduled by pr)     → Runs auto_retrain() after 18h
                           → Retrains the ML model on latest data
```

**Key point:** `pr results` does NOT trigger learning. It only updates data. Learning happens via `pr --learn-calibration` or the cron job scheduled by `pr links.txt`.

## Aliases

| Alias | What it does |
|-------|--------------|
| `pr` | Runs predict.py with venv Python |
| `output` | Lists (and opens in file manager) every HTML file in `predictions/` |

## Key Files

| File | Purpose |
|------|---------|
| `history.db` | All predictions + results + calibration data (gitignored) |
| `seed/history.db.gz` | Compressed DB snapshot restored by the installers on a fresh clone; `seed/db_snapshot.json` records its date and counts |
| `scripts/snapshot_db.py` | Refresh the DB snapshot (refuses an empty DB) or `--restore [--force]` it over a clobbered checkout |
| `data/pending_results.json` | Matches still needing result updates |
| `data/links.txt` | Forebet URLs to predict |
| `predictions/` | HTML reports (numbered) |
| `calibration_params.json` | Isotonic regression calibration params |
| `ml_models/ml_predictor/` | Trained ML model components |
| `odds_guard.py` | Odds-integrity validator — the only authority on whether a price can be trusted |
| `reliable_report.py` | Builds `predictions/picks_<ts>.html`, the single gated report |
| `data/reliability.json` | The reliability ledger: measured hit rate + base rate per (selection, confidence), calibration curve, odds-integrity counts |
| `scripts/audit_reliability.py` | Rebuilds the ledger (stamp odds → measure → gate → write JSON) |
| `league_stats.py` | Exact competition + market reliability; base-relative grades used by `predict.py`, `pipeline.py` and `scripts/bettor.py` |
| `league_weighting.py` | Per-league sample weighting for ML retraining (factor from each league's measured grade) |
| `scripts/audit_league_reliability.py` | Per-warning diagnosis: pooled cause, exact stats and correction → `reports/unreliable_league_audit.md` |
| `scripts/analyze_selections.py` | Parse/settle a pasted `pr` selection list by stored market, with reserve gate and history validation |
| `scripts/validate_gate.py` | Walk-forward validation of the gate (fit on the past, score on unseen matches) |
| `scripts/test_regressions.py` | Offline regression tests — odds parser, prefetch ordering, Wilson math, exact-league reliability |
| `pipeline.py` | Seven-step analyzer behind `pr --analysis pipeline` |

## Replicate to a New Machine (Linux / macOS / Windows)

The full system ships in git — a compressed DB snapshot, calibration params
and trained ML models — plus a snapshot of regenerated state in `seed/data/`.
To stand up an identical copy:

```bash
git clone <repo-url> predictor
cd predictor
bash scripts/install.sh        # Linux / macOS (delegates to install.ps1 from Git-Bash)
# or on Windows (cmd / PowerShell):
powershell -ExecutionPolicy Bypass -File scripts\install.ps1
```

The installer:
1. Creates `.venv` and installs `requirements.txt` (includes xgboost, lightgbm, curl_cffi)
2. Restores `data/{pending_results,leagues_db,predictions}.json` from `seed/data/`
3. Restores `history.db` from the compressed snapshot `seed/history.db.gz` when
   it is missing or empty. `history.db` is gitignored, so a fresh clone has
   none; the installer never overwrites a DB that already holds matches
4. Verifies ML models load from git (only retrains if broken/missing)
5. Installs the `pr` command — `~/.local/bin/pr` symlink on Linux/macOS,
   `pr.cmd` + `pr.ps1` shims in `%USERPROFILE%\.local\bin` on Windows

**Keep snapshots fresh after big state changes:**
```bash
.venv/bin/python scripts/snapshot_db.py      # refresh seed/history.db.gz (refuses an empty DB)
cp data/pending_results.json data/leagues_db.json data/predictions.json seed/data/
git add seed/ ml_models/ && git commit
```
`seed/db_snapshot.json` records the snapshot's date, match count and calibration
rows, so staleness is visible without decompressing it. To recover a checkout
whose DB was clobbered:
```bash
.venv/bin/python scripts/snapshot_db.py --restore --force   # stop running processes first
```

## Auto-Retrain (systemd timer)

A prediction run arms a **persistent systemd user timer** that retrains the
model 18 hours later. Because it uses an absolute `OnCalendar` time with
`Persistent=true`, a run missed while the machine was powered off executes
once at the next boot (user lingering must be enabled: `loginctl show-user
"$USER" -p Linger`). Cron and the nohup sleeper remain only as fallbacks on
systems without a user systemd manager.

```bash
systemctl --user list-timers football-predictor-retrain.timer
systemctl --user status football-predictor-retrain.timer
tail -f /tmp/retrain.log      # Watch retrain logs
```

## DB Quick Stats

```bash
sqlite3 history.db "SELECT COUNT(*) as total, SUM(CASE WHEN actual_home_goals IS NOT NULL THEN 1 ELSE 0 END) as with_results FROM matches;"
```
