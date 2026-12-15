from sklearn.model_selection import train_test_split


def train_model(df, target, pipeline):
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' was not found in the dataset.")

    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    pipeline.fit(X_train, y_train)
    return pipeline, X_test, y_test
