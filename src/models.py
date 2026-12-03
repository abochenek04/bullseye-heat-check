"""Build Logistic Regression models used to predict the shot makes
Code generation supported by Claude Code, however code anaylzed to ensure understanding and correcntess
"""

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def add_game_clock(shots):
    #how much time is left in quarter
    shots = shots.copy()
    shots["SECONDS_LEFT_IN_PERIOD"] = shots["MINS_LEFT"] * 60 + shots["SECS_LEFT"]
    return shots

def build_logistic_model(categorical_features, numeric_features, C=1.0):
    #return untrinaiend pipeline, prepare features and fit logistic regression
    preprocess = ColumnTransformer([
        #one hot turns label into 0/1, then ignoring unkown players to avoid crashing
        #standardize each number to mean 0 and sd 1 so distance and time are comparable, and so regularization pentaly treats each fairly
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("numbers", StandardScaler(), numeric_features),
    ])
    return Pipeline([
        ("preprocess", preprocess),
        #learn a weight per column, sum for a shot, expect proabbility between 0 and 1, C controls pentaly (small c is strong, large c is weak)
        ("classifier", LogisticRegression(C=C, max_iter=2000)),
    ])

    #wrap in pipeline so that there is one model object per one call to .fit(), essentially helps to keep data consistent and split