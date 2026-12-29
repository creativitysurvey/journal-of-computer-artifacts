# Journal of Computer Artifacts (JCA)

An open, GitHub-native computer science journal where every indexed paper ships with immutable source code, raw experiment logs, and SHA-256 checksums — ranked transparently by community GitHub Stars.

- **Portal:** https://journal-of-computer-artifacts.github.io/
- **Submit a Paper:** [Open a Submission Issue](https://github.com/journal-of-computer-artifacts/journal-of-computer-artifacts.github.io/issues/new?template=submit-paper.yml)

## Submission Requirements

1. Maintain a public GitHub repository containing your paper PDF, runnable code, environment specification, and raw experiment logs.
2. Place a [`jca-manifest.yaml`](templates/jca-manifest.yaml) file at the root of your repository.
3. Include a `SHA256SUMS.txt` file covering your raw experiment logs.
4. Submit the repository URL and an immutable Commit SHA or Release Tag via the submission form.

## Tier Criteria

- **Cold-start (< 100 indexed papers):** Tier S (`>= 500 ★`), Tier A (`>= 100 ★`), Tier B (`>= 20 ★`), Tier C (Verified & Indexed).
- **Mature (>= 100 indexed papers):** Subfield percentiles — Tier S (Top 5%), Tier A (Top 20%), Tier B (Top 50%), Tier C (Remaining).
