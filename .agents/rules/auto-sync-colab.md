---
trigger: always_on
description: Automatically sync H100_vLLM_Optimization_Lab.ipynb to Google Drive / Colab, log significant hardware benchmark runs to the recruiter-ready GitHub portfolio, and push to origin/main.
---

# Auto-Sync Lab & Recruiter-Ready GitHub Portfolio

Whenever the lab code/notebook changes OR the user shares results from a significant real GPU benchmark run (A100, L4, H100):

1. **Rebuild & Validate Notebook (if `scripts/build_colab_notebook.py` changed):**
   - Run `python3 scripts/build_colab_notebook.py` and verify syntax of all code cells.
2. **Log Significant Real Hardware Runs (Portfolio Discipline):**
   - Add a detailed run report under `benchmarks/runs/YYYY-MM-DD_<gpu>_<summary>.md` with hardware fingerprint, exact vLLM flags, P50/P95/P99 latency table, roofline MBU/MFU analysis, `$/1M Goodput` unit economics, and bottleneck post-mortem.
   - Update the ledger in `benchmarks/README.md` and the headline results table in `README.md`.
3. **Verify CI Locally:**
   - Run `PYTHONPATH=src pytest -v tests/test_unit_core.py` so GitHub Actions stays green on every push.
4. **Sync Google Colab In Place (Google Drive):**
   - Read `.gdrive_sync.json` (gitignored) to get `file_id`, then update in place:
     ```bash
     gdrive mutate update <file_id> notebooks/H100_vLLM_Optimization_Lab.ipynb --mime-type "application/vnd.google.colaboratory"
     ```
5. **Commit & Push to GitHub:**
   - Stage all tracked changes (never commit `.gdrive_sync.json` or raw logs), commit with a crisp production-style commit message, and run `git push origin main`.
