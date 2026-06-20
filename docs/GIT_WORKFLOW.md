# Git workflow

A lightweight trunk-plus-develop model that keeps `main` always green and maps
cleanly onto the MLflow experiment log.

## Branches

| Branch | Purpose | Protected |
| --- | --- | --- |
| `main` | Release-ready. Every commit passes CI. Tagged for milestones. | yes |
| `develop` | Integration branch where features land before release. | yes |
| `feature/*` | One branch per unit of work (e.g. `feature/minimax-q`). | no |
| `experiment/*` | Throwaway branches for hyperparameter sweeps you may not merge. | no |

## Day-to-day loop

```bash
git checkout develop
git pull
git checkout -b feature/pareto-evaluation     # start work

# ... code, then commit in small, typed steps (Conventional Commits) ...
git commit -m "feat(eval): add exploitability metric for self-play"
git commit -m "test(eval): cover exploitability edge cases"

git push -u origin feature/pareto-evaluation   # opens CI on the PR
# open a Pull Request into develop; CI must pass before merge
```

## Conventional Commits

Use a type prefix so history is scannable and changelogs can be generated:
`feat`, `fix`, `refactor`, `test`, `docs`, `chore`, `perf`, `ci`.

## Releases

```bash
git checkout main && git merge --no-ff develop
git tag -a v1.0.0 -m "Single-agent patrol + minimax-Q self-play"
git push --follow-tags
```

## Mapping branches to experiments

Each branch that changes the learning setup gets its own MLflow run, so code and
results stay linked:

- Log the branch + short SHA as MLflow tags:
  ```python
  import subprocess, mlflow
  sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"]).decode().strip()
  branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"]).decode().strip()
  mlflow.set_tags({"git_sha": sha, "git_branch": branch})
  ```
- A hyperparameter sweep lives on an `experiment/*` branch; the winning config is
  cherry-picked into a `feature/*` branch and merged. Losing runs stay in MLflow
  for the report's ablation table but never pollute `main`.
