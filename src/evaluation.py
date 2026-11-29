from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    recall_score
)
import pandas as pd


def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    recall = recall_score(y_test, y_pred)
    print(f"\nRecall (Churn = 1): {recall:.3f}")


def feature_importance(model, X):
    if hasattr(model, "feature_importances_"):
        importances = pd.Series(
            model.feature_importances_,
            index=X.columns
        ).sort_values(ascending=False)

        print("\nTop 10 Important Features:")
        print(importances.head(10))
    else:
        print("\nFeature importance not available for this model.")
