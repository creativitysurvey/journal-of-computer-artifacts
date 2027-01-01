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

Tiers reflect verification & review depth (decoupled from GitHub Star counts, which rank trending and all-time impact):

- **Tier C (Submitted & Verified):** Complete paper PDF, runnable code, environment spec, raw experiment logs, and valid `SHA256SUMS.txt` locked to an immutable Commit SHA.
- **Tier B (Automated AE Passed):** Zero-LLM deterministic Artifact Evaluation executed via JCA's official reusable workflow (`ae-reusable.yml`) on submitter-provided compute (CPU, GitHub Larger GPU, or self-hosted / rented cloud GPU), stripping first-party logs prior to execution and matching outputs against verified first-party data.
- **Tier A (LLM-Reviewed + AE):** Passed Tier B AE plus structured multi-criterion LLM peer review.
- **Tier S (Human / Independent Verification):** Passed Tier A plus open human peer review and/or independent third-party replication.
