#build shooting histroy features from games played prior to, exclduing, the current game
#Claude code helped to generate lines of code, but all code was covered and confirmed for understanding and correctness

from zipfile import ZipFile
import pandas as pd


def player_game_totals(archive_path):
    #return one row per player per game: date, makes, and attempts, using ALL shots
    #read only the four columns we need from the raw archive
    with ZipFile(archive_path) as archive:
        with archive.open("NBA_2025_Shots.csv") as csv_file:
            shots = pd.read_csv(csv_file, usecols=["PLAYER_ID", "GAME_ID", "GAME_DATE", "SHOT_MADE"])
    shots["GAME_DATE"] = pd.to_datetime(shots["GAME_DATE"], format="%m-%d-%Y")

    # collapse shots into game totals: makes = sum of True values, attempts = number of shots
    games = (
        shots.groupby(["PLAYER_ID", "GAME_ID", "GAME_DATE"])["SHOT_MADE"]
        .agg(makes="sum", attempts="size")
        .reset_index()
        # put each player's games in date order so "previous games" means earlier dates
        .sort_values(["PLAYER_ID", "GAME_DATE", "GAME_ID"])
    )
    return games

def add_prior_form(shots, games, prior_rate, window=5, prior_weight=20):
    #add_prior_form: sum of players total shots and makes smoothed make rate over the player's previous 5 games

    #prior_rate: league make rate from the training games, used to smooth small samples
    #prior_weight: how many league-average shots to blend in (larger = more smoothing)
    games = games.copy()

    # shift(1) drops the current game, so a game only sees games before it
    # rolling(window, min_periods=1) sums up to the last 5 earlier games, even if fewer exist
    # fillna(0): a player's first game has no earlier games, so 0 makes and 0 attempts
    games["previous_game_makes"] = games.groupby("PLAYER_ID")["makes"].shift(1)
    games["previous_game_attempts"] = games.groupby("PLAYER_ID")["attempts"].shift(1)

    #add up the previous games, up to 'window' (5) of them, separately for each player.
    #min_periods=1 means a player with only 2 earlier games still gets a sum of those 2.
    #fillna(0) gives a player's first game 0 makes and 0 attempts.

    #transform: runs a calculation on each player's games separately, then puts the results back in the original row order so they fit as a new column.
    #lambda: the calculation itself, a one-line function that takes one player's previous-game makes and returns the rolling sum of up to 5 games.
    games["prior_makes"] = (
        games.groupby("PLAYER_ID")["previous_game_makes"]
        .transform(lambda makes: makes.rolling(window, min_periods=1).sum())
        .fillna(0)
    )
    games["prior_attempts"] = (
        games.groupby("PLAYER_ID")["previous_game_attempts"]
        .transform(lambda attempts: attempts.rolling(window, min_periods=1).sum())
        .fillna(0)
    )

    #necessary because we need to seperate rolling sums between one player's games and another's, so these terms help keep seperated

    #smoothing will blend in 20 league-average shots so small samples (like 1/1 = 100%) (0/2 = 0%)
    #get pulled toward the league rate instead of producing less reliable values

    smoothed_makes = games["prior_makes"] + prior_weight * prior_rate
    smoothed_attempts = games["prior_attempts"] + prior_weight
    games["prior_form"] = smoothed_makes / smoothed_attempts

    #attach each game's prior_form to every shot from that player-game.
    #how="left" keeps all shots; validate="many_to_one" errors if a game row is duplicated
    return shots.merge(
        games[["PLAYER_ID", "GAME_ID", "prior_form", "prior_attempts"]],
        on=["PLAYER_ID", "GAME_ID"],
        how="left",
        validate="many_to_one",
    )