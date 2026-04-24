from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression

def tune_model(X_train, y_train):
    model = LogisticRegression(max_iter=1000)

    param_grid = {
        "C": [0.01, 0.1, 1, 10],
        "penalty": ["l2"]
    }

    grid = GridSearchCV(
        model,
        param_grid,
        scoring="f1",
        cv=3,
        n_jobs=-1
    )

    grid.fit(X_train, y_train)

    return grid.best_estimator_, grid.best_params_