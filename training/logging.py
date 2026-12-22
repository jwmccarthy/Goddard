import logging
from argparse import Namespace
from datetime import datetime
from pathlib import Path

from rich.logging import RichHandler
from rich.progress import (
    BarColumn,
    Progress,
    TaskProgressColumn,
    TextColumn,
    TimeRemainingColumn,
)


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[RichHandler(show_time=False, show_path=False, show_level=False)]
    )


def run_directory(args: Namespace, algorithm: str) -> Path:
    if args.resume and not args.run_name:
        return args.resume.resolve().parent

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = args.run_name or f"{algorithm}-{timestamp}-{args.seed}"
    path = args.output_dir / name
    path.mkdir(parents=True, exist_ok=True)

    return path


def progress_bar() -> Progress:
    return Progress(
        TextColumn("[bold]{task.description}"),
        BarColumn(bar_width=None),
        TaskProgressColumn(),
        TextColumn("{task.fields[rate]}", justify="right"),
        TimeRemainingColumn()
    )
