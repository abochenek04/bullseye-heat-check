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

#NN will need same one-hot and standardize step that LR uses. instead of copying, make a function that both models share
#comparison will stay controlled (and more modular code)

def build_preprocessor(categorical_features, numeric_features):
    """Return the shared feature preparation used by both logistic regression and the neural network,
    one-hot encode labels and standardize numbers."""
    return ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("numbers", StandardScaler(), numeric_features),
    ])

def build_logistic_model(categorical_features, numeric_features, C=1.0):
    #return untrinaiend pipeline, prepare features and fit logistic regression
    preprocess = build_preprocessor(categorical_features, numeric_features)
    return Pipeline([
        ("preprocess", preprocess),
        #learn a weight per column, sum for a shot, expect proabbility between 0 and 1, C controls pentaly (small c is strong, large c is weak)
        ("classifier", LogisticRegression(C=C, max_iter=2000)),
    ])

    #wrap in pipeline so that there is one model object per one call to .fit(), essentially helps to keep data consistent and split