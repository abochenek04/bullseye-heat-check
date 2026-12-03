"""
may seem redundant since notebook 02 does most of this, but without a shared function (split by date), 
copying cells between notebooks could cause errors if one copy changes. then notebooks would use 
different splits without knowing, and results would not be comparable. Claude Code assisted in generating code, 
however generation was checked for understadning and correctness.
"""

import pandas as pd


# split boundaries live in one place, so every notebook uses the same split.
# each period includes its start date and excludes its end date.

TRAIN_START = pd.Timestamp("2024-10-01")
VALIDATION_START = pd.Timestamp("2025-02-01")
TEST_START = pd.Timestamp("2025-03-01")
TEST_END = pd.Timestamp("2025-05-01")
TEST_TEAM = "Chicago Bulls"

def split_by_date(eligible_shots):
    """Return (train_shots, val_shots, test_shots) split by game date.

    Train: league-wide, Oct-Jan. Validation: league-wide, February.
    Test: Chicago Bulls only, March-April.
    """
    # work on a copy so the caller's table isn't changed.
    shots = eligible_shots.copy()

    # dates arrive as text like "01-01-2025"; convert so we can compare them.
    # if they're already datetimes, this leaves them unchanged.
    shots["GAME_DATE"] = pd.to_datetime(shots["GAME_DATE"], format="%m-%d-%Y")
    game_date = shots["GAME_DATE"]

    # one True/False mask per split. whole games stay together automatically,
    # because every shot in a game shares the same date.
    in_train = (game_date >= TRAIN_START) & (game_date < VALIDATION_START)
    in_validation = (game_date >= VALIDATION_START) & (game_date < TEST_START)
    in_test = (
        (game_date >= TEST_START)
        & (game_date < TEST_END)
        & (shots["TEAM_NAME"] == TEST_TEAM)
    )

    train_shots = shots.loc[in_train].copy()
    val_shots = shots.loc[in_validation].copy()
    test_shots = shots.loc[in_test].copy()

    #safety check: no game may appear in two splits. If any pair shares a game, raise an error and stop.
    train_games = set(train_shots["GAME_ID"])
    val_games = set(val_shots["GAME_ID"])
    test_games = set(test_shots["GAME_ID"])
    split_pairs = {
        "train and validation": train_games & val_games,
        "train and test": train_games & test_games,
        "validation and test": val_games & test_games,
    }
    for pair_name, shared_games in split_pairs.items():
        if shared_games:
            raise ValueError(f"{len(shared_games)} games appear in both {pair_name}")

    return train_shots, val_shots, test_shots