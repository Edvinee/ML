import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib

class VehicleTypePredictor:
    def __init__(self, data_path):
        """Initialize vehicle type prediction model"""
        self.df = pd.read_csv(data_path)
        self.model = None
        self.label_encoders = {}
        self.feature_names = ['income', 'client_age', 'province', 'district']
        self.target = 'vehicle_type'
        
    def prepare_data(self):
        """Prepare data for machine learning"""
        # Select features and target
        features = self.feature_names.copy()
        X = self.df[features].copy()
        y = self.df[self.target].copy()
        
        # Encode categorical variables
        categorical_features = ['province', 'district']
        
        for feature in categorical_features:
            le = LabelEncoder()
            X[feature] = le.fit_transform(X[feature])
            self.label_encoders[feature] = le
        
        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Training set size: {self.X_train.shape}")
        print(f"Test set size: {self.X_test.shape}")
        print(f"Features: {features}")
        print(f"Target classes: {sorted(y.unique())}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def train_model(self, optimize_hyperparameters=True):
        """Train Random Forest model"""
        if not hasattr(self, 'X_train'):
            self.prepare_data()
        
        if optimize_hyperparameters:
            print("Optimizing hyperparameters...")
            # Define parameter grid
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
            
            # Grid search with cross-validation
            rf = RandomForestClassifier(random_state=42)
            grid_search = GridSearchCV(
                rf, param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=1
            )
            grid_search.fit(self.X_train, self.y_train)
            
            self.model = grid_search.best_estimator_
            print(f"Best parameters: {grid_search.best_params_}")
            print(f"Best cross-validation score: {grid_search.best_score_:.3f}")
        else:
            # Use default parameters
            self.model = RandomForestClassifier(
                n_estimators=200,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42
            )
            self.model.fit(self.X_train, self.y_train)
        
        # Cross-validation scores
        cv_scores = cross_val_score(self.model, self.X_train, self.y_train, cv=5)
        print(f"Cross-validation scores: {cv_scores}")
        print(f"Average CV score: {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")
        
        return self.model
    
    def evaluate_model(self):
        """Evaluate model performance"""
        if self.model is None:
            self.train_model()
        
        # Make predictions
        y_pred = self.model.predict(self.X_test)
        
        # Calculate accuracy
        accuracy = accuracy_score(self.y_test, y_pred)
        print(f"Test Accuracy: {accuracy:.3f}")
        
        # Classification report
        print("\n=== CLASSIFICATION REPORT ===")
        print(classification_report(self.y_test, y_pred))
        
        # Confusion matrix
        cm = confusion_matrix(self.y_test, y_pred)
        
        # Plot confusion matrix
        vehicle_types = sorted(self.df[self.target].unique())
        fig = px.imshow(
            cm,
            text_auto=True,
            aspect="auto",
            title="Confusion Matrix - Vehicle Type Prediction",
            labels=dict(x="Predicted", y="Actual"),
            x=vehicle_types,
            y=vehicle_types,
            color_continuous_scale='Blues'
        )
        fig.show()
        
        return accuracy, classification_report(self.y_test, y_pred, output_dict=True)
    
    def feature_importance_analysis(self):
        """Analyze feature importance"""
        if self.model is None:
            self.train_model()
        
        # Get feature importance
        importance = self.model.feature_importances_
        feature_names = self.feature_names.copy()
        
        # Create feature importance dataframe
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        print("=== FEATURE IMPORTANCE ===")
        print(importance_df)
        
        # Plot feature importance
        fig = px.bar(
            importance_df,
            x='importance',
            y='feature',
            orientation='h',
            title='Feature Importance for Vehicle Type Prediction',
            labels={'importance': 'Importance Score', 'feature': 'Features'},
            color='importance',
            color_continuous_scale='viridis'
        )
        fig.update_layout(yaxis={'categoryorder': 'total ascending'})
        fig.show()
        
        return importance_df
    
    def prediction_analysis(self):
        """Analyze prediction patterns"""
        if self.model is None:
            self.train_model()
        
        # Get predictions for entire dataset
        X_full = self.df[self.feature_names].copy()
        
        # Encode categorical variables
        for feature in ['province', 'district']:
            X_full[feature] = self.label_encoders[feature].transform(X_full[feature])
        
        predictions = self.model.predict(X_full)
        prediction_proba = self.model.predict_proba(X_full)
        
        # Add predictions to dataframe
        analysis_df = self.df.copy()
        analysis_df['predicted_vehicle_type'] = predictions
        analysis_df['prediction_confidence'] = np.max(prediction_proba, axis=1)
        
        # Accuracy by income range
        income_ranges = pd.cut(analysis_df['income'], bins=5, labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])
        accuracy_by_income = analysis_df.groupby(income_ranges).apply(
            lambda x: (x['vehicle_type'] == x['predicted_vehicle_type']).mean()
        )
        
        print("=== ACCURACY BY INCOME RANGE ===")
        print(accuracy_by_income)
        
        # Plot accuracy by income range
        fig1 = px.bar(
            x=accuracy_by_income.index,
            y=accuracy_by_income.values,
            title='Prediction Accuracy by Income Range',
            labels={'x': 'Income Range', 'y': 'Accuracy'},
            color=accuracy_by_income.values,
            color_continuous_scale='greens'
        )
        fig1.show()
        
        # Prediction confidence distribution
        fig2 = px.histogram(
            analysis_df,
            x='prediction_confidence',
            nbins=30,
            title='Prediction Confidence Distribution',
            labels={'x': 'Confidence Score', 'y': 'Count'}
        )
        fig2.show()
        
        return analysis_df
    
    def save_model(self, model_path='vehicle_prediction_model.pkl'):
        """Save the trained model and encoders"""
        if self.model is None:
            self.train_model()
        
        model_data = {
            'model': self.model,
            'label_encoders': self.label_encoders,
            'feature_names': self.feature_names,
            'target': self.target
        }
        
        joblib.dump(model_data, model_path)
        print(f"Model saved to {model_path}")
    
    def predict_vehicle_type(self, income, client_age, province, district):
        """Predict vehicle type for new customer"""
        if self.model is None:
            print("Model not trained yet. Please run train_model() first.")
            return None
        
        try:
            # Prepare input data
            input_data = pd.DataFrame({
                'income': [income],
                'client_age': [client_age],
                'province': [province],
                'district': [district]
            })
            
            # Encode categorical variables
            for feature in ['province', 'district']:
                if feature in self.label_encoders:
                    input_data[feature] = self.label_encoders[feature].transform(input_data[feature])
                else:
                    print(f"Unknown {feature}: {input_data[feature].iloc[0]}")
                    return None
            
            # Make prediction
            prediction = self.model.predict(input_data)[0]
            prediction_proba = self.model.predict_proba(input_data)[0]
            
            # Get confidence scores for all classes
            classes = self.model.classes_
            confidence_scores = dict(zip(classes, prediction_proba))
            
            return {
                'predicted_vehicle_type': prediction,
                'confidence': max(prediction_proba),
                'all_probabilities': confidence_scores
            }
        
        except Exception as e:
            print(f"Error making prediction: {e}")
            return None
    
    def get_available_locations(self):
        """Get available provinces and districts for prediction"""
        provinces = sorted(self.df['province'].unique())
        districts_by_province = {}
        
        for province in provinces:
            districts = sorted(self.df[self.df['province'] == province]['district'].unique())
            districts_by_province[province] = districts
        
        return provinces, districts_by_province

if __name__ == "__main__":
    # Run vehicle type prediction
    predictor = VehicleTypePredictor('../data/vehicles_rwanda_market.csv')
    
    # Train model
    model = predictor.train_model(optimize_hyperparameters=False)  # Set to True for better results
    
    # Evaluate model
    accuracy, report = predictor.evaluate_model()
    
    # Feature importance
    importance = predictor.feature_importance_analysis()
    
    # Prediction analysis
    analysis = predictor.prediction_analysis()
    
    # Save model
    predictor.save_model('vehicle_prediction_model.pkl')
    
    # Example prediction
    print("\n=== EXAMPLE PREDICTION ===")
    result = predictor.predict_vehicle_type(
        income=2500,
        client_age=35,
        province='Kigali',
        district='Gasabo'
    )
    if result:
        print(f"Predicted vehicle type: {result['predicted_vehicle_type']}")
        print(f"Confidence: {result['confidence']:.3f}")
        print("All probabilities:")
        for vehicle_type, prob in result['all_probabilities'].items():
            print(f"  {vehicle_type}: {prob:.3f}")