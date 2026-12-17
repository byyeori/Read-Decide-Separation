# Website verification

- Source archive: Read-Decide-Separation-main.zip (commit recorded in archive: d49495413f2d1b293b3536cb2f0bf8c9d10654f2).
- Existing Python research files are byte-identical to source archive.
- Added app.py, figures PNG renders, .streamlit/config.toml; appended Streamlit dependency and website README instructions.
- `python -m py_compile app.py`: passed.
- `python rds.py --dry-run`: passed without a key.
- `rds.compare_methods()` contract test with mocked model functions: passed; four responses and intermediate fields verified with distinct non-overlapping values. These are test doubles, not live LLM results.
- Main numerical results cross-checked against supplied paper and stored summaries (multirun_and_logprobs, holdout2, auto_attack, writer_quality, freeform_summary).
- Streamlit package was unavailable in this environment; install attempt failed. Actual Streamlit page rendering and click testing remain unverified. No live OpenRouter calls, no charges, no remote deployment.
- Existing summary audit file reports 24 total disagreement cases (13+11, including auxiliary conditions); the exported filename refers to 19. The website does not claim independent human review or reproduce this disputed denominator.
- The original repository includes summary files, not all raw generation logs. Results displayed are reported research results, not independently regenerated results.

- Fixed: `rds._distinct_values()` used plain substring matching, so `$4,939.07` and `$939.07` collapsed into one value and RDS (label-free) answered with the injected `$939.07` on the default demo example. It now uses the paper's boundary-aware matcher (`exp_h2_large_validation.val_hit` + date normalization `nd`, the same rule as `scripts/exp_listing.distinct` used by `exp_tighten_proof.make_label_free_answer`). The research scripts themselves are unchanged.
- `st.image(use_container_width=True)` replaced with `width='stretch'` (deprecated option); `streamlit>=1.50` required.
