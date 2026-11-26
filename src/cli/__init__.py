"""Local ARC commands. They call the running API and do not start research themselves."""

__all__ = ["main"]


def main(argv: list[str] | None = None) -> int:
    from cli.__main__ import main as run

    return run(argv)
