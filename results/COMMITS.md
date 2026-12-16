# Commit ids in the result files

The repository's history was rewritten once, after the T4 and M1 runs, to set the author name on
every commit. Rewriting changes every commit id, so the ids recorded in the older result files
(`meta.commit`) no longer exist under that name. The code at each commit is unchanged.

| recorded id | current id | result files that record it |
|---|---|---|
| `263f69e` | `4d56f8f` | results/t4/agent.json, results/t4/sharegpt.json (and kernel.log); the first ten rows of results/m1/agent.json (see its `meta.provenance`) |
| `597b81e` | `da87791` | results/m1/agent.json (`meta`, and its hf c=4 row), results/m1/sharegpt.json |

The parity and gather files record no commit. Runs made after the rewrite (results/t4-repeats/)
record current ids.
