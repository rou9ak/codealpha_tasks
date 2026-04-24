import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

class IrisClassifierPipeline:
    def __init__(self, data_path):
        self.data_path = data_path
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
    def load_and_preprocess(self):
        """Loads data, drops non-predictive columns, and scales features."""
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Dataset not found at {self.data_path}. Please check the path.")
            
        df = pd.read_csv(self.data_path)
        
        # Drop the identifier
        if 'Id' in df.columns:
            df = df.drop('Id', axis=1)
            
        # Separate features and target
        X = df.drop('Species', axis=1)
        y = df['Species']
        
        # Encode string labels to integers
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled, y_train, y_test
        
    def train_and_evaluate(self):
        """Trains the model and outputs performance metrics."""
        X_train, X_test, y_train, y_test = self.load_and_preprocess()
        
        print("Training Random Forest Classifier...")
        self.model.fit(X_train, y_train)
        
        predictions = self.model.predict(X_test)
        
        print("\n--- Model Evaluation ---")
        target_names = self.label_encoder.classes_
        print("\nClassification Report:")
        print(classification_report(y_test, predictions, target_names=target_names))
        
        # Plot Confusion Matrix
        cm = confusion_matrix(y_test, predictions)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=target_names, yticklabels=target_names)
        plt.title('Confusion Matrix - Iris Classification')
        plt.ylabel('Actual Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        # Save the plot automatically
        plt.savefig('confusion_matrix.png')
        print("\nConfusion matrix visualization saved as 'confusion_matrix.png'.")
        plt.show()

if __name__ == "__main__":
    # Path is set relative to the root of the repository
    pipeline = IrisClassifierPipeline(data_path='datasets/Iris.csv')
    pipeline.train_and_evaluate()