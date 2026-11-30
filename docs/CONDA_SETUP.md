# StratFlow Python 3.11 setup on Windows, macOS and Linux

The Conda environment is **start_flow**. The same commands work on Windows,
macOS and Linux. The full GitHub release ZIP includes runtime and development
locks under `requirements/<os>-<architecture>-py311/`.

```sh
conda env create -f environment.yml
conda activate start_flow
python scripts/dependencies.py install
python -m streamlit run dashboard/app.py
```

For development, use `install-dev`. In a source checkout without native locks,
run `python scripts/dependencies.py deps-compile` and
`python scripts/dependencies.py deps-compile-dev` first. Development pins
are constrained to the runtime versions. Both inputs are shared across OSes.

The Makefile and `stratflow.bat` expose the same task names, including
`install`, `install-dev`, `deps-compile`, `deps-compile-dev`, `deps-sync` and
`deps-sync-dev`. Sync removes packages outside the selected lock, so run it
in a dedicated StratFlow environment.

## Configuration and persistence

Start once with `stratflow --init-home`. Place `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `DEEPSEEK_TOKEN` or other supported provider credentials into `~/stratflow/.env`. UI session overrides are masked and are not saved. Use the **Refresh LLM session** button to clear the Streamlit session; it does not delete `.env` or revoke API keys.

All persistent data, reports, logs, document indices and RL policies live under `~/stratflow`, or under `STRATFLOW_HOME` if set. The dashboard uses top horizontal tabs and only executes the active page. Configurable tab ordering is in `config/base.yaml`.

## Verification

```bash
python --version   # must be Python 3.11.x
python -m pip check
python -m pytest -q
stratflow_agents --validate-config
```

The prebuilt Python wheel declares compatibility with Python >=3.11,<3.12. Platform wheels for major scientific dependencies are resolved by pip on the chosen operating system.
