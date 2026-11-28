---
trigger: always_on
description: Automatically sync H100_vLLM_Optimization_Lab.ipynb to Google Drive / Colab and push updates to GitHub after lab changes.
---

# Auto-Sync Lab to Google Colab (Drive) & GitHub

Whenever you modify the lab (especially `scripts/build_colab_notebook.py`, `notebooks/H100_vLLM_Optimization_Lab.ipynb`, `configs/`, `src/`, `tests/`, or `LESSON.md`):

1. **Rebuild & Validate Notebook (if `scripts/build_colab_notebook.py` changed):**
   - Run `python3 scripts/build_colab_notebook.py` to regenerate `notebooks/H100_vLLM_Optimization_Lab.ipynb` and syntax-check every code cell.
2. **Sync Google Colab In Place (Google Drive):**
   - Read `.gdrive_sync.json` (gitignored local file) to obtain `file_id` and `colab_url`.
   - Run bare `gdrive` to update the existing file in place (preserving the permanent Colab URL):
     ```bash
     gdrive mutate update <file_id> notebooks/H100_vLLM_Optimization_Lab.ipynb --mime-type "application/vnd.google.colaboratory"
     ```
3. **Sync to GitHub (once `origin` remote is configured):**
   - Check `git remote get-url origin`. If configured, stage changes, commit with a clear message, and `git push origin main`.
4. **Confirm in Reply:**
   - Report both the Google Colab link and the GitHub commit/push status.
