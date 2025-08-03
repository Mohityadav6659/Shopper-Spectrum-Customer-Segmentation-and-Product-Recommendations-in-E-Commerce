# 🛒 Shopper Spectrum: E-Commerce Customer Segmentation & Product Recommendation

A powerful, end-to-end e-commerce analytics project for customer segmentation and intelligent product recommendations, powered by machine learning and interactive Streamlit dashboards.

---

## 🚀 Features

- **Customer Segmentation**: RFM (Recency, Frequency, Monetary) analysis and clustering (KMeans, DBSCAN, Hierarchical), mapping shoppers as High-Value, Regular, Occasional, or At-Risk.
- **Product Recommendations**: Item-based and user-based collaborative filtering (cosine similarity) for smart suggestions.
- **Rich Analytics**: Interactive visualizations and dashboards for key e-commerce trends and business insights.
- **Streamlit Application**: User-friendly web app for real-time analysis, segment prediction, and product discovery.
- **Full Notebook Walkthrough**: Jupyter notebook with code, charts, and business logic.
- **Model & Data Files**: Ready-to-use models, summaries, and sample data for easy experimentation.

---

## 🗂️ Project Structure

    shopper-spectrum-ecommerce-ml/
    ├── streamlit_app.py
    ├── shopper_spectrum.ipynb
    ├── requirements.txt
    ├── customer_segmentation_model.pkl
    ├── product_recommendation_model.pkl
    ├── cluster_profiles.csv
    ├── sample_customers.csv
    ├── sample_products.csv
    ├── model_metadata.json
    ├── final_project_report.txt
    ├── online_retail.csv
    └── README.md

---

## 📦 Installation

Clone the repository and install all dependencies:
git clone https://github.com/Mohityadav6659/Shopper-Spectrum-Customer-Segmentation-and-Product-Recommendations-in-E-Commerce.git
cd Shopper-Spectrum-Customer-Segmentation-and-Product-Recommendations-in-E-Commerce
pip install -r requirements.txt

---

## 🖥️ Usage

### 1. **Start the Streamlit Web App**

streamlit run streamlit_app.py

### 2. **Explore the Jupyter Notebook**

- Open `shopper_spectrum.ipynb` for full data science workflow, charts, and explanations.

---

## 🏠 Streamlit App Features (Screenshots)

### Home

![Home Screenshot](images/home_section.png)

---

### Customer Segmentation

![Customer Segmentation](images/customer_segmentation.png)

---

### Product Recommendations

![Product Recommendations](images/product_recommendations.png)

---

### Analytics Dashboard

![Analytics Dashboard](images/analytics_dashboard.png)

---

### About

![About Section](images/about_section.png)

---

## 💡 Business Use-Cases

- Targeted marketing campaign planning.
- Personalized product suggestions for e-commerce customers.
- Detecting at-risk customers for retention efforts.
- Inventory optimization based on demand patterns.
- Dynamic pricing and customer value analytics.

---

## 🛠️ Tech Stack

- **Python**, **pandas**, **numpy**, **scikit-learn**
- **Streamlit** for interactive UI
- **Plotly**, **seaborn**, **matplotlib** for visualizations
- **Machine Learning**: KMeans, DBSCAN, Agglomerative Clustering, Collaborative Filtering (cosine similarity)
- **Jupyter Notebook** for step-by-step EDA, feature engineering, modeling & explanation

---

## 📄 Files Overview

- **streamlit_app.py**: Production-ready Streamlit dashboard
- **shopper_spectrum.ipynb**: Main analysis notebook (EDA, charts, modeling)
- **customer_segmentation_model.pkl**: Trained clustering/scaler model for Streamlit
- **product_recommendation_model.pkl**: Saved recommendation engine artifact
- **cluster_profiles.csv**: Segment definitions and summaries
- **sample_customers.csv**, **sample_products.csv**: Example data to help demo the app
- **model_metadata.json**: Info and configuration metadata for the project/app
- **final_project_report.txt**: Concise project summary
- **online_retail.csv**: (Place your dataset here.)

---

---

## ✨ Acknowledgments

- Based on the [UCI Online Retail dataset](https://archive.ics.uci.edu/ml/datasets/Online+Retail)
- For learning/demo use only—extend or adapt for your use-case!

---

## 📝 Contact

Project by **Mohit**  
Questions or suggestions? Email: mohit6659mohit@gmail.com

---

> _“Shopper Spectrum brings ML-powered intelligence to every corner of your e-commerce strategy!”_
