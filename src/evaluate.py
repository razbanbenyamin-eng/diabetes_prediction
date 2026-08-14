from sklearn.metrics import recall_score,accuracy_score

def evaluate_model(model, X_test , y_test):

    pred = model.predict(X_test)

    print('acc total :',accuracy_score(y_test,pred))
    print('recall : ',recall_score(y_test,pred))