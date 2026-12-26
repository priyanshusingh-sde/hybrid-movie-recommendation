"""CLI entrypoint for `make evaluate` -> `python -m recsys.eval --config ...`."""

from recsys.eval.runner import main

if __name__ == "__main__":
    raise SystemExit(main())
