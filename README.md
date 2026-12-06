# Bullseye: A Chicago Bulls Heat Check

A Chicago Bulls machine learning project testing whether recent shooting streaks improve next-shot predictions after accounting for the shooter and shot location.

## What it Does

This project looks at past shooting data (NBA 2024-2025 season) to predict whether or not a shooter that has a "hot hand" (i.e. has made more of their last 3 shots, counted from 0 to 3) has a higher chance of making their next shot, after accounting for who is shooting and what kind of shot it is. The model uses a logistic regression model to analyze the data in a linear way (each feature adds its own fixed amount to the prediction), and then uses a small neural network to learn interactions between features (such as a streak mattering more for some shot types) to detect any additional patterns that the logistic regression could not pick up. We train on the beginning of the 2024-2025 season (October–January) with all teams (including the Bulls), use February games to tune the models, and then test the models on the last 22 games of the Bulls season (March–April).

This project is inspired (alongside personal interest) by past research conducted to analyze whether the "hot-hand" fallacy has truth. Specifically, drawing from the research article (The Hot Hand: A New Approach to an Old "Fallacy") that found players who are "hot" tend to take harder shots, and that once shot difficulty is accounted for, a small hot-hand effect appears. This project applies the same idea to the 2024–25 Chicago Bulls by predicting each shot's chance of going in after accounting for the shooter and the type of shot, then testing whether a player's last three shots improve that prediction.

## Quick Start

There is no user input to this project. To recreate the results, install the required libraries
from the project folder:

```bash
python3 -m pip install -r requirements.txt
```

Then run the notebooks in order (01 → 06) from the `notebooks/` folder. See SETUP.md for full details.


## Video Links

- [Demo video](https://drive.google.com/file/d/1bykie7fS2NCZ2z1nNT1lSvq6r_cCE_X7/view?usp=sharing)
- [Technical walkthrough](https://drive.google.com/file/d/17hPaz6XtyBa6bs7o5xT_lpcC9WtHtUX-/view?usp=sharing)

## Evaluation

I tested whether knowing how many of a player’s previous three shots in the same game went in helps predict their next shot, after accounting for who was shooting and what kind of shot they took. I trained on league-wide games from October through January, chose model settings on February games, and evaluated every model on the same **1,385 Bulls shots from their final 22 games**.

### Bulls test results

My main metric was **log loss** because the goal was to estimate the chance of a make. It penalizes predictions that give the actual outcome a low probability. I also report **Brier score** for probability error and **ROC-AUC** for how well the models rank makes above misses.

| Model | Log loss ↓ | Brier score ↓ | ROC-AUC ↑ |
| --- | ---: | ---: | ---: |
| Constant guess (46.7%) | 0.69545 | 0.25115 | 0.50000 |
| Logistic regression, context | 0.65163 | 0.23032 | 0.65018 |
| Logistic regression, context + streak | 0.65118 | 0.23014 | 0.64934 |
| Neural network, context | 0.64716 | 0.22849 | 0.65301 |
| Neural network, context + streak | **0.64595** | **0.22799** | **0.65341** |


*Neural-network rows show mean scores across three runs.*

### What the streak added

Shot context gave the biggest improvement over the constant guess. The neural network did slightly better than logistic regression with the same inputs. When I averaged the three network predictions for each shot, adding the streak lowered that combined model’s log loss by 0.00120. I measured uncertainty by resampling whole games **2,000 times** because attempts within a game share shooting history. When I resampled the Bulls games, adding the streak sometimes helped logistic regression and sometimes made its predictions worse. It helped the neural network in nearly all the resamples, although the improvement was small.

![Game-level bootstrap of the improvement from adding recent makes](docs/figures/bootstrap.png)

The streak network predicted **47.8%** on average, while the Bulls made **50.1%** of their shots. The biggest gains came from knowing the shooter and the shot. The records lack defender distance, which limits how fully the models can account for shot difficulty. [Calibration and error analysis](notebooks/06_the_bulls.ipynb)