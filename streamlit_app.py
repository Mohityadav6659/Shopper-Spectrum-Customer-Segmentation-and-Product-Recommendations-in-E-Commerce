# streamlit_app.py

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import json
from pathlib import Path

# --- Page Configuration ---
st.set_page_config(
    page_title="🛒 Shopper Spectrum",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Load Models and Data ---
@st.cache_resource(show_spinner="Loading models...")
def load_models():
    """Load all required models and data files"""
    try:
        seg_model = joblib.load('customer_segmentation_model.pkl')
        rec_model = joblib.load('product_recommendation_model.pkl')
        cluster_profiles = pd.read_csv('cluster_profiles.csv')
        
        try:
            with open('model_metadata.json', 'r') as f:
                meta = json.load(f)
        except:
            meta = {}
        
        try:
            sample_cust = pd.read_csv('sample_customers.csv')
            sample_prod = pd.read_csv('sample_products.csv')
        except:
            sample_cust, sample_prod = None, None
        
        return seg_model, rec_model, cluster_profiles, meta, sample_cust, sample_prod
    
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        return None, None, None, {}, None, None

# Load all models and data
seg_model, rec_model, cluster_profiles, meta, sample_cust, sample_prod = load_models()

# --- Custom CSS Styling ---
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .metric-card {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
        margin: 0.5rem 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .insight-box {
        background-color: #2E8B57;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #667eea;
        margin: 1rem 0;
    }
    .recommendation-card {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        border: 1px solid #e1e5e9;
        margin: 0.5rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .stButton > button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.5rem 2rem;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 10px rgba(0,0,0,0.2);
    }
</style>
""", unsafe_allow_html=True)

# --- Helper Functions ---
def predict_customer_segment(recency, frequency, monetary):
    """Predict customer segment based on RFM values"""
    try:
        if seg_model is None:
            return {'error': 'Segmentation model not loaded'}
        
        # Get model components
        kmeans_model = seg_model['kmeans_model']
        scaler = seg_model['scaler']
        cluster_labels = seg_model['cluster_labels']
        
        # Create input array
        input_features = np.array([[recency, frequency, monetary]])
        
        # Scale the features
        input_scaled = scaler.transform(input_features)
        
        # Predict cluster
        cluster_pred = kmeans_model.predict(input_scaled)[0]
        
        # Get business label
        business_segment = cluster_labels[cluster_pred]
        
        # Get cluster characteristics from cluster_profiles
        cluster_info = cluster_profiles[cluster_profiles['Cluster'] == cluster_pred]
        if not cluster_info.empty:
            cluster_info = cluster_info.iloc[0]
            return {
                'cluster': int(cluster_pred),
                'business_segment': business_segment,
                'characteristics': cluster_info['Characteristics'],
                'percentage': cluster_info['Percentage'],
                'count': cluster_info['Count']
            }
        else:
            return {
                'cluster': int(cluster_pred),
                'business_segment': business_segment,
                'characteristics': 'Segment characteristics not available',
                'percentage': 0,
                'count': 0
            }
    
    except Exception as e:
        return {'error': str(e)}

def recommend_products(product_name, n_recommendations=5):
    """Get product recommendations using collaborative filtering"""
    try:
        if rec_model is None:
            return {'error': 'Recommendation model not loaded'}
        
        # Get model components
        item_similarity_matrix = rec_model['item_similarity_matrix']
        product_info = rec_model['product_info']
        
        # Find products matching the input name
        matching_products = product_info[
            product_info['Description'].str.contains(product_name, case=False, na=False)
        ]
        
        if matching_products.empty:
            # Try with individual words
            words = product_name.lower().split()
            for word in words:
                if len(word) > 2:  # Only consider words with more than 2 characters
                    matching_products = product_info[
                        product_info['Description'].str.contains(word, case=False, na=False)
                    ]
                    if not matching_products.empty:
                        break
        
        if matching_products.empty:
            return {'error': f"No products found matching '{product_name}'. Try using different keywords."}
        
        # Use the most popular matching product
        target_product = matching_products.loc[matching_products['Popularity_Score'].idxmax()]
        product_code = target_product['StockCode']
        
        # Get similar products
        if product_code in item_similarity_matrix.index:
            similar_scores = item_similarity_matrix[product_code].sort_values(ascending=False)
            similar_products = similar_scores.drop(product_code).head(n_recommendations)
            
            recommendations = []
            for stock_code, similarity in similar_products.items():
                product_detail = product_info[product_info['StockCode'] == stock_code]
                if not product_detail.empty:
                    product_detail = product_detail.iloc[0]
                    recommendations.append({
                        'stock_code': stock_code,
                        'name': product_detail['Description'],
                        'similarity_score': float(similarity),
                        'popularity': float(product_detail['Popularity_Score']),
                        'customers': int(product_detail['Unique_Customers'])
                    })
            
            return {
                'input_product': {
                    'stock_code': product_code,
                    'name': target_product['Description']
                },
                'recommendations': recommendations
            }
        else:
            return {'error': f"Product '{product_name}' found but no similarity data available"}
    
    except Exception as e:
        return {'error': str(e)}

def create_rfm_radar_chart(recency, frequency, monetary):
    """Create an RFM radar chart"""
    categories = ['Recency\n(Days)', 'Frequency\n(Purchases)', 'Monetary\n(Dollars)']
    
    # Normalize values for better visualization
    max_recency = 365
    max_frequency = 20
    max_monetary = 2000
    
    normalized_values = [
        (max_recency - recency) / max_recency * 100,  # Invert recency (lower is better)
        frequency / max_frequency * 100,
        monetary / max_monetary * 100
    ]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=normalized_values + [normalized_values[0]],
        theta=categories + [categories[0]],
        fill='toself',
        name='Customer Profile',
        line_color='#667eea',
        fillcolor='rgba(102, 126, 234, 0.3)'
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                ticksuffix='%'
            )
        ),
        showlegend=False,
        title="Customer RFM Profile",
        height=400
    )
    
    return fig

# --- Main Application ---

# Header
st.markdown("""
<div class="main-header">
    <h1>🛒 Shopper Spectrum</h1>
    <h3>Customer Segmentation & Product Recommendations</h3>
    <p>Advanced E-Commerce Analytics Platform</p>
</div>
""", unsafe_allow_html=True)

# Check if models loaded successfully
if seg_model is None or rec_model is None:
    st.error("""
    ⚠️ **Models failed to load!** 
    
    Please ensure the following files are in the same directory as this app:
    - `customer_segmentation_model.pkl`
    - `product_recommendation_model.pkl`
    - `cluster_profiles.csv`
    - `model_metadata.json` (optional)
    - `sample_customers.csv` (optional)
    - `sample_products.csv` (optional)
    """)
    st.stop()

# Sidebar
with st.sidebar:
    st.markdown("# 🛒 Navigation")
    st.markdown("---")
    
    # Model info
    st.markdown("### 📊 Model Information")
    if meta and 'dataset_info' in meta:
        st.metric("👥 Customers", f"{meta['dataset_info'].get('unique_customers', 'N/A'):,}")
        st.metric("🛍️ Products", f"{meta['dataset_info'].get('unique_products', 'N/A'):,}")
        st.metric("🎯 Clusters", f"{meta.get('clustering_info', {}).get('n_clusters', 'N/A')}")
        st.metric("📈 Quality", f"{meta.get('clustering_info', {}).get('performance', {}).get('silhouette_score', 0):.3f}")
    
    st.markdown("---")
    st.markdown("*© 2025 Shopper Spectrum*")

# Create tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🏠 Home", 
    "👥 Customer Segmentation", 
    "🛍️ Product Recommendations", 
    "📊 Analytics Dashboard", 
    "ℹ️ About"
])

# --- HOME TAB ---
with tab1:
    st.markdown("## 🎯 Welcome to Shopper Spectrum!")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        ### 🚀 Platform Overview
        
        Shopper Spectrum is a comprehensive e-commerce analytics platform that leverages 
        machine learning to provide actionable insights for business growth.
        
        **Key Capabilities:**
        - 🎯 **Customer Segmentation**: RFM analysis with K-Means clustering
        - 🛍️ **Product Recommendations**: AI-powered collaborative filtering
        - 📊 **Business Intelligence**: Real-time analytics and insights
        - 🎨 **Interactive Visualizations**: Dynamic charts and dashboards
        """)
    
    with col2:
        if meta and 'dataset_info' in meta:
            st.markdown("### 📈 Key Metrics")
            st.markdown(f"""
            <div class="metric-card">
                <h3>{meta['dataset_info'].get('unique_customers', 'N/A'):,}</h3>
                <p>Customers Analyzed</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown(f"""
            <div class="metric-card">
                <h3>{meta['dataset_info'].get('unique_products', 'N/A'):,}</h3>
                <p>Products Cataloged</p>
            </div>
            """, unsafe_allow_html=True)

# --- CUSTOMER SEGMENTATION TAB ---
with tab2:
    st.markdown("## 👥 Customer Segmentation")
    
    st.markdown("""
    <div class="insight-box style="color: #2E8B57">
        <h4>🎯 RFM Analysis</h4>
        <p>Classify customers based on their purchasing behavior using Recency, Frequency, and Monetary analysis.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Input section
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### 📊 Customer Input")
        
        # RFM input fields
        recency = st.number_input(
            "🕐 Recency (Days since last purchase)",
            min_value=0,
            max_value=1000,
            value=30,
            help="Number of days since the customer's last purchase"
        )
        
        frequency = st.number_input(
            "🔄 Frequency (Number of purchases)",
            min_value=1,
            max_value=100,
            value=5,
            help="Total number of purchases made by the customer"
        )
        
        monetary = st.number_input(
            "💰 Monetary (Total spending $)",
            min_value=0.01,
            max_value=50000.0,
            value=500.0,
            help="Total amount spent by the customer"
        )
        
        # Predict button
        if st.button("🎯 Predict Customer Segment", type="primary"):
            with st.spinner("🔄 Analyzing customer profile..."):
                result = predict_customer_segment(recency, frequency, monetary)
                
                if 'error' not in result:
                    st.session_state.prediction_result = result
                    st.session_state.input_values = {'recency': recency, 'frequency': frequency, 'monetary': monetary}
                else:
                    st.error(f"❌ Error: {result['error']}")
    
    with col2:
        st.markdown("### 💡 Sample Customers")
        
        if sample_cust is not None and not sample_cust.empty:
            st.markdown("Try these example profiles:")
            
            sample_display = sample_cust.head(3)
            for idx, row in sample_display.iterrows():
                with st.expander(f"Customer {row['CustomerID']}"):
                    st.write(f"**Segment:** {row['Business_Segment']}")
                    st.write(f"**Recency:** {row['Recency']} days")
                    st.write(f"**Frequency:** {row['Frequency']} purchases")
                    st.write(f"**Monetary:** ${row['Monetary']:,.2f}")
                    
                    if st.button(f"Use This Profile", key=f"sample_{idx}"):
                        result = predict_customer_segment(row['Recency'], row['Frequency'], row['Monetary'])
                        st.session_state.prediction_result = result
                        st.session_state.input_values = {
                            'recency': row['Recency'], 
                            'frequency': row['Frequency'], 
                            'monetary': row['Monetary']
                        }
                        # st.experimental_rerun()
                        st.rerun()
                        

    
    # Results section
    if 'prediction_result' in st.session_state and 'input_values' in st.session_state:
        result = st.session_state.prediction_result
        input_vals = st.session_state.input_values
        
        st.markdown("---")
        st.markdown("## 🎯 Segmentation Results")
        
        # Result display
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                "🎯 Cluster",
                f"Cluster {result['cluster']}",
                help="Assigned cluster number"
            )
        
        with col2:
            st.metric(
                "👥 Business Segment",
                result['business_segment'],
                help="Business-friendly segment label"
            )
        
        with col3:
            st.metric(
                "📊 Market Share",
                f"{result['percentage']:.1f}%",
                help="Percentage of total customer base"
            )
        
        # Detailed analysis
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("### 📊 Customer Profile")
            st.markdown(f"**Segment:** {result['business_segment']}")
            st.markdown(f"**Characteristics:** {result['characteristics']}")
            st.markdown(f"**Similar Customers:** {result['count']:,} ({result['percentage']:.1f}%)")
            
            st.markdown("### 📈 Input Values")
            st.markdown(f"🕐 **Recency:** {input_vals['recency']} days")
            st.markdown(f"🔄 **Frequency:** {input_vals['frequency']} purchases")
            st.markdown(f"💰 **Monetary:** ${input_vals['monetary']:,.2f}")
        
        with col2:
            st.markdown("### 🎨 RFM Visualization")
            fig = create_rfm_radar_chart(input_vals['recency'], input_vals['frequency'], input_vals['monetary'])
            st.plotly_chart(fig, use_container_width=True)

# --- PRODUCT RECOMMENDATIONS TAB ---
with tab3:
    st.markdown("## 🛍️ Product Recommendations")
    
    st.markdown("""
    <div class="insight-box">
        <h4>🤖 AI-Powered Product Discovery</h4>
        <p>Find similar products using advanced collaborative filtering and machine learning algorithms.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Input section
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.markdown("### 🔍 Product Search")
        
        # Product search input
        product_query = st.text_input(
            "🛍️ Enter product name or description:",
            placeholder="e.g., white hanging heart, candle, bag, decoration",
            help="Enter any product name or keywords to find similar items"
        )
        
        # Number of recommendations
        num_recommendations = st.slider(
            "📊 Number of recommendations:",
            min_value=1,
            max_value=10,
            value=5,
            help="Select how many similar products you want to see"
        )
        
        # Search button
        if st.button("🔍 Get Recommendations", type="primary"):
            if product_query.strip():
                with st.spinner("🔄 Finding similar products..."):
                    recommendations = recommend_products(product_query.strip(), num_recommendations)
                    st.session_state.recommendations = recommendations
                    st.session_state.search_query = product_query.strip()
            else:
                st.warning("⚠️ Please enter a product name to search for recommendations.")
    
    with col2:
        st.markdown("### 💡 Sample Products")
        
        if sample_prod is not None and not sample_prod.empty:
            st.markdown("Try these examples:")
            
            sample_products = sample_prod['Description'].head(6).tolist()
            for i, product in enumerate(sample_products):
                if st.button(f"🔍 {product[:25]}...", key=f"sample_prod_{i}"):
                    with st.spinner("🔄 Finding similar products..."):
                        recommendations = recommend_products(product, num_recommendations)
                        st.session_state.recommendations = recommendations
                        st.session_state.search_query = product
                        # st.experimental_rerun()
                        st.rerun()
    
    # Results section
    if 'recommendations' in st.session_state and 'search_query' in st.session_state:
        recommendations = st.session_state.recommendations
        search_query = st.session_state.search_query
        
        st.markdown("---")
        st.markdown(f"## 🎯 Recommendations for: '{search_query}'")
        
        if 'error' in recommendations:
            st.error(f"❌ {recommendations['error']}")
        else:
            # Display input product
            if 'input_product' in recommendations:
                st.success(f"✅ **Selected Product:** {recommendations['input_product']['name']}")
                st.markdown(f"**Stock Code:** {recommendations['input_product']['stock_code']}")
            
            # Display recommendations
            if recommendations['recommendations']:
                st.markdown(f"### 🛍️ {len(recommendations['recommendations'])} Similar Products")
                
                for idx, rec in enumerate(recommendations['recommendations']):
                    with st.expander(f"{idx+1}. {rec['name'][:50]}..."):
                        st.write(f"**Stock Code:** {rec['stock_code']}")
                        st.write(f"**Similarity:** {rec['similarity_score']:.3f}")
                        st.write(f"**Popularity:** {rec['popularity']:.2f}")
                        st.write(f"**Customers:** {rec['customers']:,}")

# --- ANALYTICS DASHBOARD TAB ---
with tab4:
    st.markdown("## 📊 Analytics Dashboard")
    
    if cluster_profiles is not None and not cluster_profiles.empty:
        col1, col2 = st.columns(2)
        
        with col1:
            # Pie chart
            fig_pie = px.pie(
                cluster_profiles,
                values='Count',
                names='Business_Label',
                title="Customer Segment Distribution"
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with col2:
            # Bar chart
            fig_bar = px.bar(
                cluster_profiles,
                x='Business_Label',
                y='Count',
                title="Customers by Segment"
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        
        st.dataframe(cluster_profiles, use_container_width=True)

# --- ABOUT TAB ---
with tab5:
    st.markdown("## ℹ️ About Shopper Spectrum")
    
    st.markdown("""
    ### 🎯 Project Overview
    Shopper Spectrum is a comprehensive e-commerce analytics platform that combines advanced customer 
    segmentation with intelligent product recommendations to drive business growth.
    
    ### 🛠️ Technology Stack
    - **Machine Learning:** scikit-learn, K-Means clustering, Collaborative Filtering
    - **Data Processing:** pandas, numpy
    - **Visualization:** plotly, streamlit
    - **Deployment:** Streamlit
    
    ### 👨‍💻 Developer
    **Mohit** - Data Scientist & ML Engineer  
    📧 mohit6659mohit@gmail.com
    """)
    
    st.markdown("---")
    st.markdown("*© 2025 Shopper Spectrum - E-Commerce Analytics Platform*")
