"""this file takes each model's predicted chances, compares them with whether the shots actually 
went in, and reports how good those predictions were in three different ways (log loss, brier score and ROC-AUC).
Claude code was utilized to help structure and generate code for efficiency, however most code was written in file by hand for understanding"""

from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

def evaluate(model_name, y_true, make_probability):
    #return the results for one row with predictions
    #y_true are the actual outcomes (1=made, 0 = missed)
    #make_probability is models predicited chnace of a make, between 0-1

    """understand what each metric result means, and how to interupt:
        -ROC-AUC: Did made shots get higher probabilities than missed one? (higher is stronger)
        -Log loss: how honest are the probabiltiies? Apply a heavy penalty for being confidently wrong (lower is stronger)
        -Brier Score: On average, how far was each probability from the actual result? (lower is stronger)
    """
    return {"Model": model_name, "Log Loss": log_loss(y_true, make_probability), 
            "Brier score": brier_score_loss(y_true, make_probability), "ROC-AUC": roc_auc_score(y_true, make_probability), "Shots": len(y_true),}