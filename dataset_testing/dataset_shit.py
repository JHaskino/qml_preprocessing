import pandas as pd
import numpy as np
from sklearn.feature_selection import RFECV
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

def knn_classifier(X_train, X_test, y_train, y_test):
    # Create and train the KNN Classifier
    knn_classifier = KNeighborsClassifier(n_neighbors=5)
    knn_classifier.fit(X_train, y_train)

    # Make predictions
    y_pred_knn = knn_classifier.predict(X_test)

    # Evaluate the model
    knn_accuracy = accuracy_score(y_test, y_pred_knn)
    print(f"KNN Accuracy: {knn_accuracy:.4f}")
    print("\nKNN Classification Report:")
    print(classification_report(y_test, y_pred_knn))


def svm_classifier(X_train, X_test, y_train, y_test):
    # Create and train the SVM Classifier
    svm_classifier = SVC(random_state=42)
    print(svm_classifier.kernel)
    svm_classifier.fit(X_train, y_train)

    # Make predictions
    y_pred_svm = svm_classifier.predict(X_test)

    # Evaluate the model
    svm_accuracy = accuracy_score(y_test, y_pred_svm)
    print(f"SVM Accuracy: {svm_accuracy:.4f}")
    print("\nSVM Classification Report:")
    print(classification_report(y_test, y_pred_svm))


def dt_classifier(X_train, X_test, y_train, y_test):
    # Create and train the Decision Tree Classifier
    dt_classifier = DecisionTreeClassifier(random_state=42)
    dt_classifier.fit(X_train, y_train)

    # Make predictions
    y_pred = dt_classifier.predict(X_test)

    # Evaluate the model
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))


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
