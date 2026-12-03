"""Prepare the shot histories checked in notebook 01. Refactored with OpenAI Codex."""

from zipfile import ZipFile

import pandas as pd


def load_eligible_shots(archive_path):
    """Load shots with three earlier attempts in an unambiguous player-game."""
    with ZipFile(archive_path) as archive:
        with archive.open("NBA_2025_Shots.csv") as csv_file:
            shots = pd.read_csv(csv_file)

    # A tied clock makes the order of that player's attempts ambiguous.
    clock_columns = ["GAME_ID", "PLAYER_ID", "QUARTER", "MINS_LEFT", "SECS_LEFT"]
    tied_clock = shots.duplicated(subset=clock_columns, keep=False)
    player_game_has_tie = tied_clock.groupby(
        [shots["GAME_ID"], shots["PLAYER_ID"]]
    ).transform("any")
    ordered_shots = shots.loc[~player_game_has_tie].sort_values(
        clock_columns, ascending=[True, True, True, False, False]
    )

    # Use only earlier shots and reset the history for every player-game.
    ordered_shots["last_three_makes"] = (
        ordered_shots.groupby(["GAME_ID", "PLAYER_ID"])["SHOT_MADE"]
        .transform(lambda makes: makes.shift(1).rolling(3).sum())
    )
    return ordered_shots.dropna(subset=["last_three_makes"]).copy()
