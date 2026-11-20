# How we build v1 together (one file, four owners)

1. **Himanshu** commits `v1_pipeline.py` and the `snippets/` folder to `main` first (the skeleton).
2. Each member, from their OWN GitHub account:
   - open `v1_pipeline.py` > pencil icon (edit)
   - find your `BEGIN ... END` markers (search for your name)
   - delete the `TODO` line and paste your snippet from `snippets/` between the markers
   - commit to a new branch `part-<yourname>` with the message "Add <your part> (v1)", open a PR
3. After all four PRs are merged, `v1_pipeline.py` is complete. Copy it into a Kaggle notebook, Run All, submit.

| Member | Markers to fill | Snippet files |
|---|---|---|
| Lakshay | `part1_lakshay` | `snippets/part1_lakshay.py` |
| Varun | `part2_varun`, `part2b_varun` | `snippets/part2_varun.py`, `snippets/part2b_varun.py` |
| Bhawna | `part3a_bhawna`, `part3b_bhawna` | `snippets/part3a_bhawna.py`, `snippets/part3b_bhawna.py` |
| Himanshu | `part4_himanshu` | `snippets/part4_himanshu.py` |

Sections are not next to each other by owner because the pipeline must run in order.
