# Bullseye: A Chicago Bulls Heat Check

A Chicago Bulls machine learning project testing whether recent shooting streaks improve next-shot predictions after accounting for the shooter and shot location.

## What it Does

This project looks at past shooting data (NBA 2024-2025 season) to predict whether or not a shooter that has a "hot hand" (i.e. has made more of their last 3 shots, counted from 0 to 3) has a higher chance of making their next shot, after accounting for who is shooting and what kind of shot it is. The model uses a logistic regression model to analyze the data in a linear way (each feature adds its own fixed amount to the prediction), and then uses a small neural network to learn interactions between features (such as a streak mattering more for some shot types) to detect any additional patterns that the logistic regression could not pick up. We train on the beginning of the 2024-2025 season (October–January) with all teams (including the Bulls), use February games to tune the models, and then test the models on the last 22 games of the Bulls season (March–April).

## Quick Start

There is no user input to this project. To recreate the results, install the required libraries
from the project folder:

```bash
python3 -m pip install -r requirements.txt
```

Then run the notebooks in order (01 → 06) from the `notebooks/` folder. See SETUP.md for full details.


## Video Links

## Evaluation
