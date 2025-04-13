import pandas as pd
import numpy as np
from sklearn.feature_selection import RFECV
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV
from xgboost import XGBClassifier
from sklearn.preprocessing import OrdinalEncoder
from prince import FAMD


def famd_transform(X_train, X_test, n_components):
    famd = FAMD(n_components=n_components, random_state=42)
    famd.fit(X_train)
    X_train_famd = famd.transform(X_train)
    X_test_famd = famd.transform(X_test)
    return X_train_famd, X_test_famd

def knn_classifier(X_train, X_test, y_train, y_test):
    # Define the parameter grid for KNN
    param_grid = {
        'n_neighbors': [3, 5, 7, 9, 11],
        'weights': ['uniform', 'distance'],
        'metric': ['euclidean', 'manhattan', 'minkowski']
    }

    # Initialize the KNN classifier
    knn = KNeighborsClassifier()

    grid_search(knn, param_grid, X_train, X_test, y_train, y_test)


def svm_classifier(X_train, X_test, y_train, y_test):

    # Define the parameter grid for SVM
    param_grid = {
        'C': [0.1, 1, 10, 100],
        # 'kernel': ['linear', 'rbf', 'poly'],
        # 'kernel': ['linear', 'rbf'],
        'gamma': ['scale', 'auto', 0.1, 0.01],
        'degree': [2, 3]
    }

    # Initialize the SVM classifier
    svm = SVC() 

    grid_search(svm, param_grid, X_train, X_test, y_train, y_test)



def dt_classifier(X_train, X_test, y_train, y_test):
    # Define the parameter grid for Decision Tree
    param_grid = {  
        'max_depth': [3, 5, 7, 10, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'criterion': ['gini', 'entropy'],
        'splitter': ['best', 'random']
    }

    # Initialize the Decision Tree classifier
    dt = DecisionTreeClassifier(random_state=42)

    grid_search(dt, param_grid, X_train, X_test, y_train, y_test)


def rf_classifier(X_train, X_test, y_train, y_test):
    # Define the parameter grid for Random Forest
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [10, 20, 30, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2', None],
        'criterion': ['gini', 'entropy']
    }

    # Initialize the Random Forest classifier
    rf = RandomForestClassifier(random_state=42)

    grid_search(rf, param_grid, X_train, X_test, y_train, y_test)



def xgb_classifier(X_train, X_test, y_train, y_test):
    # Define the parameter grid for XGBoost
    param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.1, 0.3],
    'subsample': [0.8, 0.9, 1.0],
    'colsample_bytree': [0.8, 0.9, 1.0],
    'min_child_weight': [1, 3, 5],
    'gamma': [0, 0.1, 0.2]
    }   

    encoder = OrdinalEncoder()
    y_train = encoder.fit_transform(y_train.to_frame())
    y_test = encoder.transform(y_test.to_frame())

    # Initialize the XGBoost classifier
    xgb = XGBClassifier(random_state=42, eval_metric='logloss', enable_categorical=True)

    grid_search(xgb, param_grid, X_train, X_test, y_train, y_test)


def feature_importance(X_train, y_train):
    clf = RandomForestClassifier(n_estimators=1000, random_state=42)

    clf.fit(X_train, y_train)
    importance = clf.feature_importances_
    
    num_cols = X_train.select_dtypes(include=[np.number]).columns


    # Create a DataFrame with features and their importance scores
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': importance,
        'is_numeric': [col in num_cols for col in X_train.columns]
    })

    # Sort by importance in descending order
    feature_importance = feature_importance.sort_values('importance', ascending=False)

    # Print features with their importance ranks
    print("\nFeature Importance Rankings:")
    for rank, (_, row) in enumerate(feature_importance.iterrows(), 1):
        print(f"{row['feature']}: {rank}")


    # Define colors based on feature type
    colors = ['blue' if is_numeric else 'green' for is_numeric in feature_importance['is_numeric']]

    # Create the sorted bar plot
    plt.bar(range(len(importance)), feature_importance['importance'], color=colors)
    plt.xticks(range(len(importance)), feature_importance['feature'], rotation=90)
    plt.title("Feature Importance in Random Forest (Sorted)")
    plt.tight_layout() 
    plt.show()

    rfe = RFECV(clf,cv=5,scoring="accuracy", verbose=1)

    rfe.fit(X_train,y_train)
    selected_mask = rfe.get_support()
    selected_features_importance = pd.DataFrame({
        'feature': X_train.columns[selected_mask],
        'importance': importance[selected_mask]
    })
    
    # Sort by importance
    selected_features_importance = selected_features_importance.sort_values('importance', ascending=False)
    print("Selected features (sorted by importance):")
    print(selected_features_importance)



def grid_search(estimator, param_grid, X_train, X_test, y_train, y_test):

    # Initialize the GridSearchCV object
    grid_search = GridSearchCV(estimator=estimator, param_grid=param_grid, cv=5, n_jobs=-1, scoring='accuracy', verbose=1)

    # Fit the grid search to the data
    grid_search.fit(X_train, y_train)

    # Get the best parameters and the best score
    best_params = grid_search.best_params_
    best_score = grid_search.best_score_

    print(f"Best Parameters: {best_params}")
    print(f"Best Cross-Validation Accuracy: {best_score}")

    # Train the classifier with the best parameters
    best_model = grid_search.best_estimator_
    best_model.fit(X_train, y_train)

    # Predict on the test set
    model_predictions = best_model.predict(X_test)

    # Evaluate the classifier
    model_accuracy = accuracy_score(y_test, model_predictions)
    print(f"Classifier Accuracy: {model_accuracy}")

    model_report = classification_report(y_test, model_predictions)
    print(f"Classification Report: {model_report}")


def apply_famd(X_train, X_test, n_components):
    famd = FAMD(n_components=n_components, random_state=42)

    famd_X_train = famd.fit_transform(X_train)
    famd_X_test = famd.transform(X_test)
    return famd, famd_X_train, famd_X_test