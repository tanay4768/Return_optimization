import pandas as pd

# Load dataset at module import so helper functions can use it
df = pd.read_csv('return_manager_dataset.csv')

def manual_naive_bayes_predict(df, row):
    target_col = 'AcceptReturn'
    classes = df[target_col].unique()
    priors = df[target_col].value_counts(normalize=True).to_dict()

    features = [col for col in df.columns if col not in [target_col, 'CustomerID']]

    def likelihood(feature, val, cls):
        subset = df[df[target_col] == cls]
        count_val_cls = (subset[feature] == val).sum()
        total_cls = len(subset)
        return (count_val_cls + 1) / (total_cls + len(df[feature].unique()))

    posteriors = {}
    for cls in classes:
        posterior = priors[cls]
        for feature in features:
            posterior *= likelihood(feature, row[feature], cls)
        posteriors[cls] = posterior

    total_posterior = sum(posteriors.values())
    if total_posterior > 0:
        for cls in posteriors:
            posteriors[cls] /= total_posterior

    return posteriors


def predict_accept_return(input_features):
    """Return posterior probability dictionary for input_features.

    input_features: dict mapping feature name -> value
    Returns: dict {class_label: probability}
    """
    return manual_naive_bayes_predict(df, input_features)


if __name__ == "__main__":
    # Example/demo only runs when invoked directly
    print(f"Loaded dataset with {len(df)} rows")
    sample_posteriors = manual_naive_bayes_predict(df, df.iloc[2])
    print(f"Posterior probabilities for a sample row: {sample_posteriors}")
    print(f"Predicted class: {max(sample_posteriors, key=sample_posteriors.get)}")
