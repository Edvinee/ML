import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib

class CustomerSegmentation:
    def __init__(self, data_path):
        """Initialize customer segmentation model"""
        self.df = pd.read_csv(data_path)
        self.scaler = StandardScaler()
        self.kmeans_model = None
        self.optimal_clusters = None
        self.X = None
        self.X_scaled = None
        
    def prepare_data(self):
        """Prepare data for clustering"""
        # Select features for clustering
        features = ['income', 'vehicle_price', 'client_age']
        self.X = self.df[features].copy()
        
        # Handle any missing values
        self.X = self.X.fillna(self.X.mean())
        
        # Scale the features
        self.X_scaled = self.scaler.fit_transform(self.X)
        
        print(f"Data prepared for clustering: {self.X.shape}")
        print(f"Features used: {features}")
        
        return self.X, self.X_scaled
    
    def find_optimal_clusters(self, max_clusters=10):
        """Find optimal number of clusters using Elbow Method and Silhouette Score"""
        if self.X_scaled is None:
            self.prepare_data()
        
        # Calculate metrics for different cluster numbers
        cluster_range = range(2, max_clusters + 1)
        inertias = []
        silhouette_scores = []
        
        for k in cluster_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(self.X_scaled)
            
            inertias.append(kmeans.inertia_)
            silhouette_scores.append(silhouette_score(self.X_scaled, kmeans.labels_))
        
        # Plot Elbow Method
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(
            x=list(cluster_range),
            y=inertias,
            mode='lines+markers',
            name='Inertia',
            line=dict(color='blue', width=2),
            marker=dict(size=8)
        ))
        fig1.update_layout(
            title='Elbow Method for Optimal Clusters',
            xaxis_title='Number of Clusters',
            yaxis_title='Inertia',
            showlegend=False
        )
        fig1.show()
        
        # Plot Silhouette Scores
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=list(cluster_range),
            y=silhouette_scores,
            mode='lines+markers',
            name='Silhouette Score',
            line=dict(color='red', width=2),
            marker=dict(size=8)
        ))
        fig2.update_layout(
            title='Silhouette Score for Different Cluster Numbers',
            xaxis_title='Number of Clusters',
            yaxis_title='Silhouette Score',
            showlegend=False
        )
        fig2.show()
        
        # Find optimal number of clusters (highest silhouette score)
        optimal_idx = np.argmax(silhouette_scores)
        self.optimal_clusters = list(cluster_range)[optimal_idx]
        
        print(f"Optimal number of clusters: {self.optimal_clusters}")
        print(f"Silhouette Score: {silhouette_scores[optimal_idx]:.3f}")
        
        return {
            'cluster_range': list(cluster_range),
            'inertias': inertias,
            'silhouette_scores': silhouette_scores,
            'optimal_clusters': self.optimal_clusters
        }
    
    def perform_clustering(self, n_clusters=None):
        """Perform K-Means clustering"""
        if self.X_scaled is None:
            self.prepare_data()
        
        if n_clusters is None:
            if self.optimal_clusters is None:
                self.find_optimal_clusters()
            n_clusters = self.optimal_clusters
        
        # Perform clustering
        self.kmeans_model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.cluster_labels = self.kmeans_model.fit_predict(self.X_scaled)
        
        # Add cluster labels to original dataframe
        self.df['cluster'] = self.cluster_labels
        
        # Calculate silhouette score
        silhouette_avg = silhouette_score(self.X_scaled, self.cluster_labels)
        
        print(f"Clustering completed with {n_clusters} clusters")
        print(f"Silhouette Score: {silhouette_avg:.3f}")
        
        return self.cluster_labels
    
    def analyze_clusters(self):
        """Analyze and describe the clusters"""
        if 'cluster' not in self.df.columns:
            self.perform_clustering()
        
        # Cluster statistics
        cluster_stats = self.df.groupby('cluster').agg({
            'income': ['mean', 'std', 'count'],
            'vehicle_price': ['mean', 'std'],
            'client_age': ['mean', 'std'],
            'vehicle_type': lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'Mixed'
        }).round(2)
        
        print("=== CLUSTER ANALYSIS ===")
        print(cluster_stats)
        
        # Cluster descriptions
        cluster_descriptions = {}
        for cluster_id in sorted(self.df['cluster'].unique()):
            cluster_data = self.df[self.df['cluster'] == cluster_id]
            
            avg_income = cluster_data['income'].mean()
            avg_price = cluster_data['vehicle_price'].mean()
            avg_age = cluster_data['client_age'].mean()
            most_common_vehicle = cluster_data['vehicle_type'].mode().iloc[0]
            
            # Create cluster description
            if avg_income < 1500:
                income_level = "Low Income"
            elif avg_income < 3000:
                income_level = "Middle Income"
            else:
                income_level = "High Income"
            
            if avg_age < 30:
                age_group = "Young"
            elif avg_age < 50:
                age_group = "Middle-aged"
            else:
                age_group = "Mature"
            
            description = f"{age_group} {income_level} - Prefers {most_common_vehicle}"
            cluster_descriptions[cluster_id] = description
            
            print(f"\nCluster {cluster_id}: {description}")
            print(f"  - Average Income: ${avg_income:.0f}")
            print(f"  - Average Vehicle Price: ${avg_price:.0f}")
            print(f"  - Average Age: {avg_age:.0f}")
            print(f"  - Most Common Vehicle: {most_common_vehicle}")
            print(f"  - Size: {len(cluster_data)} customers")
        
        return cluster_stats, cluster_descriptions
    
    def visualize_clusters(self):
        """Create cluster visualizations"""
        if 'cluster' not in self.df.columns:
            self.perform_clustering()
        
        # 3D scatter plot
        fig1 = px.scatter_3d(
            self.df,
            x='income',
            y='vehicle_price',
            z='client_age',
            color='cluster',
            title='Customer Segments (3D View)',
            labels={
                'income': 'Monthly Income (USD)',
                'vehicle_price': 'Vehicle Price (USD)',
                'client_age': 'Age'
            },
            hover_data=['vehicle_type', 'province']
        )
        fig1.show()
        
        # 2D scatter plots
        fig2 = make_subplots(
            rows=2, cols=2,
            subplot_titles=[
                'Income vs Vehicle Price',
                'Income vs Age',
                'Vehicle Price vs Age',
                'Cluster Distribution'
            ]
        )
        
        # Income vs Vehicle Price
        for cluster in sorted(self.df['cluster'].unique()):
            cluster_data = self.df[self.df['cluster'] == cluster]
            fig2.add_trace(
                go.Scatter(
                    x=cluster_data['income'],
                    y=cluster_data['vehicle_price'],
                    mode='markers',
                    name=f'Cluster {cluster}',
                    showlegend=True
                ),
                row=1, col=1
            )
        
        # Income vs Age
        for cluster in sorted(self.df['cluster'].unique()):
            cluster_data = self.df[self.df['cluster'] == cluster]
            fig2.add_trace(
                go.Scatter(
                    x=cluster_data['income'],
                    y=cluster_data['client_age'],
                    mode='markers',
                    name=f'Cluster {cluster}',
                    showlegend=False
                ),
                row=1, col=2
            )
        
        # Vehicle Price vs Age
        for cluster in sorted(self.df['cluster'].unique()):
            cluster_data = self.df[self.df['cluster'] == cluster]
            fig2.add_trace(
                go.Scatter(
                    x=cluster_data['vehicle_price'],
                    y=cluster_data['client_age'],
                    mode='markers',
                    name=f'Cluster {cluster}',
                    showlegend=False
                ),
                row=2, col=1
            )
        
        # Cluster size distribution
        cluster_counts = self.df['cluster'].value_counts().sort_index()
        fig2.add_trace(
            go.Bar(
                x=[f'Cluster {i}' for i in cluster_counts.index],
                y=cluster_counts.values,
                name='Cluster Size',
                showlegend=False
            ),
            row=2, col=2
        )
        
        fig2.update_layout(height=800, title_text="Customer Segmentation Analysis")
        fig2.show()
    
    def save_model(self, model_path='customer_segmentation_model.pkl'):
        """Save the trained model and scaler"""
        if self.kmeans_model is None:
            self.perform_clustering()
        
        model_data = {
            'kmeans_model': self.kmeans_model,
            'scaler': self.scaler,
            'optimal_clusters': self.optimal_clusters,
            'feature_names': ['income', 'vehicle_price', 'client_age']
        }
        
        joblib.dump(model_data, model_path)
        print(f"Model saved to {model_path}")
    
    def predict_segment(self, income, vehicle_price, client_age):
        """Predict customer segment for new data"""
        if self.kmeans_model is None:
            print("Model not trained yet. Please run perform_clustering() first.")
            return None
        
        # Prepare input data
        input_data = np.array([[income, vehicle_price, client_age]])
        input_scaled = self.scaler.transform(input_data)
        
        # Predict cluster
        cluster = self.kmeans_model.predict(input_scaled)[0]
        
        return cluster

if __name__ == "__main__":
    # Run customer segmentation
    segmentation = CustomerSegmentation('../data/vehicles_rwanda_market.csv')
    
    # Find optimal clusters
    metrics = segmentation.find_optimal_clusters()
    
    # Perform clustering
    labels = segmentation.perform_clustering()
    
    # Analyze clusters
    stats, descriptions = segmentation.analyze_clusters()
    
    # Visualize clusters
    segmentation.visualize_clusters()
    
    # Save model
    segmentation.save_model('customer_segmentation_model.pkl')