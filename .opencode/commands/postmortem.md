---
description: Run the post-match calibration loop - one independent analyst per finished match, one synthesizer, one verifier. Add --apply to apply verified changes.
agent: postmortem
---

Run the post-match calibration loop over finished matches.

$ARGUMENTS

Defaults when no arguments are given: analyze the 12 most recent resolved
matches that have not been analyzed yet, synthesize all findings, verify the
proposals out-of-sample, and report - without applying anything.

Useful arguments:
- `--limit N` - how many matches to analyze (default 12; batches of at most 12)
- `--league "Spain La Liga"` - restrict to one league label
- `--redo` - re-analyze matches already in the ledger
- `--no-results` - skip the `pr results` refresh at the start
- `--apply` - apply only the proposals the verifier APPROVED, rebuild the
  ledger, re-audit, and retrain if the change affects ML

Follow your orchestrator instructions exactly: independent analysts first,
then synthesis, then verification, then (only with --apply) application.
Never commit.
