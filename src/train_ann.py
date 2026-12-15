from sklearn.model_selection import train_test_split

from src.ANN import MLP


def train_ANN_model(df, target):
    X = df.drop(columns=[target])
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = MLP()
    model.fit(X_train, y_train, epochs=50, validation_split=0.1)
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test loss: {loss:.4f}")
    print(f"Test accuracy: {accuracy:.4f}")
    return model, X_test, y_test
