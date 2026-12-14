# GROUNDGUARD — Anti-Hallucination Skill for AI Agents

Author: Houtan Marzi (هوتن مرزی)  
Copyright (c) 2026 Houtan Marzi. All Rights Reserved.

![Python](https://img.shields.io/badge/python-3.9%2B-blue) ![Tests](https://img.shields.io/badge/harness-1440%20cases-green) ![License](https://img.shields.io/badge/license-All%20Rights%20Reserved-red)

> Hallucination is the failure mode AI is about to collide with. GROUNDGUARD scores every claim before it is asserted — and refuses, hedges, or verifies first when grounding is weak.

## Mathematical models
- **Bayesian log-odds updating** — prior from model confidence (discounted), evidence as log-likelihood ratios, posterior probability of truth.
- **Corroboration saturation** — `1 - exp(-n/2)`: independent sources help with diminishing returns.
- **Exponential freshness decay** — `exp(-age/tau)` with per-domain tau (price 1h, news 6h, general fact 1y).
- **Calibration gap** — confidence beyond grounding is penalized; Brier score and ECE measure calibration.
- **Belief entropy** — Shannon entropy of the posterior, in bits.
- **Conformal-style selective prediction** — assertion threshold rises with stakes; the system abstains rather than guesses.
- **Risk-coverage tradeoff** — risk = stakes x (1 - grounding) x claim-type factor.

## Hard rules
1. Exact value (number/date/name/citation/quote) with no source: never assert from memory.
2. Contradictory evidence: surface the conflict, do not assert.
3. High stakes + weak grounding + unverifiable: refuse to assert.
4. Silence/unknown is stated plainly, never filled with invention.

## Decisions
`assert` · `assert_with_hedge_and_source` · `verify_first` · `say_unknown` · `refuse_to_assert`

## Quickstart
```bash
python3 src/groundguard/engine.py score --json '{"text":"price is 100","claim_type":"number","model_confidence":0.95}'
python3 tests/harness.py   # 1440-case invariant harness
```

## Harness results (v1.0)
1440 synthetic cases across 12 claim types x 4 stakes x evidence grid: **0 invariant violations**. Synthetic calibration ECE 0.0.

## Public layer
This package contains the structural model with illustrative public parameters. Private calibrated weights, thresholds and test sets are not included. Any use requires written permission of the author.

## فارسی
نسخه فارسی: [README.fa.md](README.fa.md)
