# Experiments

Each folder is a full copy of the code as it was for that experiment, so the
folders share many files. Start from `decider_eval/run_experiment.py` and
`decider_eval/config.json`.

```sh
cd experiments/08-corrected-protocol-18-datasets
uv run python decider_eval/run_experiment.py
```

Run from inside the experiment folder: paths to `../../results/` depend on it.
A run may overwrite files in the matching results folder.

- The Decider experiments call OpenRouter and need `OPENROUTER_API_KEY` in the
  environment.
- Folders 09 and 10 submit jobs to MareNostrum 5. Replace `YOUR_BSC_USER` and
  `YOUR_BSC_PROJECT`, and define the SSH host `bsc-gpp`. The model and container
  paths belong to our cluster project.
- Changed for publication: the account name, the project name and local folder
  paths. Nothing else was edited.
