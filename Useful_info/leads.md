# Leads

Ideas worth following up on later - not scheduled, not blocking current work.
Each entry should have enough context to pick back up cold.

## Value as a dedicated OVC-style module (strategy 2 from the "value as a p neuron" plan)

See `Useful_info/experiment_changes.md`, "Plan 2026-12-07: value as a dedicated
hippocampal (p) neuron, not an observation channel" - that plan went with
strategy 1 (a minimal size-1 module hard-written to `v` every step). Strategy
2 is parked here instead of pursued immediately.

**Idea:** `whittington_2020_parameters.py:137-181` already implements a full
mechanism for extra, separately-connected frequency modules
(`separate_ovc`/`n_ovc`/`n_f_ovc`), originally meant for object-vector cells,
but this project has always run with it disabled (`separate_ovc=False`,
`n_ovc=[0,0,0,0,0]`). Turning it on with `n_ovc=[0,0,0,0,1]`,
`separate_ovc=True` would give value its own real module - own compressed
code, own learned temporal-filter `alpha`, own `p` slice - fed `v` instead of
a real sensory vector, rather than being hard-pinned every step.

**Why it's interesting:** a fuller reading of "value as a neuron" - a whole
dedicated pathway with its own learned dynamics, never sharing a channel with
sensory identity at any point, rather than a scalar forced into an otherwise-
normal unit's slot.

**Why it's parked:** this connectivity-mask code path has never actually been
exercised in this codebase (`separate_ovc` is always `False` in every run to
date), so it carries unknown-unknowns risk - "existing scaffolding" here does
not mean "low risk," just "different, untested risk" - and strategy 1 is
cheaper to get a first result from.

**When to pick this up:** if strategy 1's result is ambiguous (e.g. doesn't
cleanly dissociate from the `x_c`-injection baseline, or the hard-pinned unit
turns out to get washed out/ignored by the rest of the network) and the extra
engineering risk of exercising untested OVC machinery seems worth it for a
cleaner "dedicated pathway" result.
