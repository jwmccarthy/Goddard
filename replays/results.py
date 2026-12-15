"""Point and match outcomes for discriminator expert selection."""

import json
import logging
from pathlib import Path

import numpy as np

from replays import layout

GOAL_LINE_Y = 5120.0
BALL_RADIUS = 92.75
GOAL_TRIGGER_Y = GOAL_LINE_Y + BALL_RADIUS
GOAL_MOUTH_X = 950.0
GOAL_MOUTH_Z = 700.0
GRAVITY = 650.0


def winning_team(metadata: dict) -> int | None:
    game = metadata.get("game", {})
    scores = (game.get("team_0_score"), game.get("team_1_score"))

    if any(type(score) is not int or score < 0 for score in scores):
        return None

    if scores[0] == scores[1]:
        return None

    return int(scores[1] > scores[0])


def infer_goal_outcome(path: Path) -> str | None:
    """Recover goal outcome from the final ball state if the goal frame was clipped."""
    if not path.is_file():
        return None

    try:
        rows = np.load(path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError):
        return None

    if rows.ndim != 2 or len(rows) == 0 or rows.shape[1] < 6:
        return None

    pos = np.asarray(rows[-1, 0:3], dtype=np.float64) * layout.POSITION_SCALE
    vel = np.asarray(rows[-1, 3:6], dtype=np.float64) * layout.BALL_VELOCITY_SCALE

    if not (np.isfinite(pos).all() and np.isfinite(vel).all()):
        return None

    # Past the goal plane inside the goal mouth (ego attacks +Y).
    if abs(pos[1]) > 5050.0 and abs(pos[0]) < GOAL_MOUTH_X and pos[2] < GOAL_MOUTH_Z:
        return "scored" if pos[1] > 0 else "conceded"

    # Within ~1-2 replay frames (<=0.15s) of crossing the goal trigger line.
    if pos[1] * vel[1] <= 0 or abs(vel[1]) <= 100.0:
        return None

    target_y = GOAL_TRIGGER_Y if pos[1] > 0 else -GOAL_TRIGGER_Y
    dt = (target_y - pos[1]) / vel[1]

    if not 0.0 <= dt <= 0.15:
        return None

    ex = pos[0] + vel[0] * dt
    ez = pos[2] + vel[2] * dt - 0.5 * GRAVITY * dt * dt

    if abs(ex) < GOAL_MOUTH_X and -50.0 <= ez < GOAL_MOUTH_Z:
        return "scored" if pos[1] > 0 else "conceded"

    return None


def winning_perspectives(
    paths:     list[Path],
    directory: Path,
    unknown:   bool = False
) -> list[Path]:
    """Select perspectives whose period ended in a won point (scored goal)."""

    del directory
    selected, unresolved = [], []
    conceded = 0
    no_goal = 0

    for path in paths:
        metadata = path.with_suffix(".json")
        values = json.loads(metadata.read_text()) if metadata.is_file() else {}
        has_outcome = "goal_outcome" in values
        outcome = values.get("goal_outcome")

        if outcome is None:
            outcome = infer_goal_outcome(path)

        if outcome == "scored":
            selected.append(path)
        elif outcome == "conceded":
            conceded += 1
        elif has_outcome:
            no_goal += 1
        else:
            unresolved.append(path)

    logging.info(
        "Expert perspectives: %s scored, %s conceded, %s no-goal, %s unknown.",
        f"{len(selected):,}",
        f"{conceded:,}",
        f"{no_goal:,}",
        f"{len(unresolved):,}"
    )

    if unknown:
        selected.extend(unresolved)
    elif unresolved:
        logging.warning(
            "Excluded %s expert perspectives with unknown point outcomes.",
            f"{len(unresolved):,}"
        )

    return sorted(selected)
