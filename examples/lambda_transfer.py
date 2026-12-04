"""Dephasing Lambda-transfer tutorial; see tutorials/02_lambda_transfer.md."""
if __package__:
    from .run_example import main
else:
    from run_example import main

if __name__ == "__main__":
    raise SystemExit(main("lambda"))
