# AGENTS.md: notes for the next coding agent

Read `README.md` first.

- **Two environments depend on this.** sailrl and pelorus pin a commit. After a change here, move both pins and run both
  test suites, or say plainly which one you left behind. Installing both in one environment needs the same pin.
- **Raise the version with every change.** Otherwise `pip install -e .` in an environment whose pin has moved keeps the old
  seastate it already has. The version is in `pyproject.toml` and `seastate/__init__.py`.
- **Same seed, same day.** Changing the order or number of random draws changes every seeded race and passage, and agents'
  benchmark numbers with them. If you must, say so in the commit.
- **The weather never uses up the episode's randomness.** Sky draws come from their own streams (`day._stream`).
- **The weather hangs together.** `tests/test_couplings.py` says how wind, waves, cloud, rain and visibility must go
  together. When you change one, look at what follows from it, and add the relationship there if it is new.
- **No boats.** What the wind and sea do to a boat belongs in the environment. The wind shadow and wakes of boats are here
  because they are changes to the wind and the water.
- **No land.** The lee of an island is pelorus's, which knows where the islands are.

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e '.[dev,cfd]'
.venv/bin/python -m pytest -q
```
