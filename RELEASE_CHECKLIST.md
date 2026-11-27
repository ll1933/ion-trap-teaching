# Release checklist: GitHub + Zenodo

Use one of the two routes below.

- **Route A (recommended):** public GitHub repository + Zenodo GitHub integration.
  Zenodo mints the DOI automatically when you publish a GitHub release.
- **Route B (simplest):** upload `simulation_supplementary.zip` manually to
  Zenodo. No GitHub account is required. You can add a GitHub/Gitee mirror later.

The DOI is what the paper cites; a GitHub URL is optional.

---

## 0. Before releasing

From the `code/` directory:

```powershell
python -m pytest -q            # if pytest is available
python tools/test_smoke.py     # or: python tools\test_smoke.py
```

- [ ] `README.md` installs and runs from a clean environment.
- [ ] `CITATION.cff` has the final author/affiliation/email.
- [ ] `LICENSE` says Copyright (c) 2026 Lin Li.
- [ ] `.zenodo.json` title/description/version are final.
- [ ] No `__pycache__/`, `*.pyc`, `teaching_output*/`, or large scratch files.
- [ ] Version string is `1.0.0` in `CITATION.cff`, `.zenodo.json`, and the paper.

---

## Route A: GitHub + Zenodo integration

### A1. Create the GitHub repository

1. Sign in at <https://github.com>.
2. **New repository** → name it e.g. `ion-trap-teaching`.
3. Choose **Public** (Zenodo can only archive public repositories).
4. Do **not** initialize with a README (this folder already has one).

From `code/`:

```powershell
git init
git add .
git commit -m "srteaching8 v1.0.0"
git branch -M main
git remote add origin https://github.com/<your-user>/ion-trap-teaching.git
git push -u origin main
```

If Git asks for a password, use a **personal access token** (GitHub → Settings →
Developer settings → Personal access tokens → Tokens (classic) → `repo` scope),
not your account password.

### A2. Connect the repository to Zenodo

1. Sign in at <https://zenodo.org> (you can use "Sign in with GitHub").
2. Open **Settings → GitHub**.
3. If asked, authorize Zenodo to see your repositories.
4. Find `ion-trap-teaching` and flip the switch **ON**.

### A3. Create the release that mints the DOI

On GitHub:

1. Open the repository → **Releases** → **Draft a new release**.
2. Tag: `v1.0.0` (create the tag on `main`).
3. Title: `srteaching8 v1.0.0`.
4. Describe the release briefly.
5. **Publish release**.

Zenodo will archive the release automatically. Within a minute or two the
record appears under **Zenodo → Upload** with a DOI.

Or from the command line:

```powershell
git tag -a v1.0.0 -m "srteaching8 v1.0.0"
git push origin v1.0.0
```

Then create the release from that tag on GitHub.

### A4. Copy the DOI

On the Zenodo record you will see two DOIs:

- **Version DOI** (e.g. `10.5281/zenodo.1234567`) — cite this in the paper for
  exactly v1.0.0.
- **Concept DOI** (e.g. `10.5281/zenodo.1234560`) — always points to the latest
  version; use it in the README badge.

Copy the **version DOI** for the manuscript.

---

## Route B: manual Zenodo upload (no GitHub)

1. Sign in at <https://zenodo.org>.
2. **New upload**.
3. Upload `simulation_supplementary.zip` (the same archive you submit to AJP).
4. Fill in:
   - Title and description (copy from `.zenodo.json`).
   - Creator: Lin Li, School of Electronic and Information Engineering,
     Huaihua University, Huaihua 418000, China.
   - License: MIT.
   - Version: `1.0.0`.
   - Keywords.
5. **Publish**.
6. Copy the DOI (`10.5281/zenodo.XXXXXXX`).

A GitHub repository is then optional. If you want one, you can mirror the code
to GitHub or Gitee and put that URL in the README; the paper can cite the
Zenodo DOI alone.

---

## Where the DOI/URL must be inserted

After you have the DOI and URL:

1. `manuscript/references.bib` → `ioncode2026`
   - `doi = {10.5281/zenodo.XXXXXXX}`
   - `url = {https://github.com/<user>/ion-trap-teaching}` (or the Zenodo URL)
   - remove `note = {DOI and repository URL to be activated ...}`
2. `code/CITATION.cff`
   - `doi: "10.5281/zenodo.XXXXXXX"`
   - `repository-code: "https://github.com/<user>/ion-trap-teaching"`
3. `code/README.md` → add a DOI badge/link.
4. `manuscript/ion_simulation_aip_revised.tex` and `..._marked.tex`
   - Data availability: "will be archived" → "is archived at Ref. 32".
   - Code section: "prepared for deposition on Zenodo" → "archived on Zenodo".
5. `response/response_letter.tex`
   - replace the placeholder paragraph with the actual DOI/URL.
6. Rebuild the PDFs and the submission package.

---

## Versioning later

- Keep the **concept DOI** stable in the README.
- For a new version, bump `version` in `CITATION.cff`/`.zenodo.json`, commit,
  tag `v1.0.1`, and publish a new GitHub release. Zenodo mints a new version
  DOI; the concept DOI still resolves to the latest.

---

## If GitHub is slow or unavailable

- Use **GitHub Desktop** to create and push the repository without the command
  line.
- Use a **Gitee** mirror for browsing, but keep the DOI on Zenodo.
- Route B (manual Zenodo upload) is sufficient for the paper; the GitHub URL is
  not required for a DOI.
