import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🏠 House Price Predictor",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load dataset for dropdown options
@st.cache_data
def load_data():
    return pd.read_excel("data/HousePricePrediction.xlsx")

df = load_data()


# ─────────────────────────────────────────────────────────────────────────────
# LOAD PIPELINE & METRICS
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_pipeline():
    try:
        if not os.path.exists("pipeline_rf_v1.4.pkl"):
            st.error("❌ `pipeline_rf_v1.4.pkl` not found! Please download it from Colab.")
            return None
        return joblib.load("pipeline_rf_v1.4.pkl")
    except AttributeError as e:
        if "_RemainderColsList" in str(e) or "ColumnTransformer" in str(e):
            st.error("🔄 Version mismatch detected!")
            st.markdown("""
            **Fix:** Your scikit-learn version doesn't match the one used to save the pipeline.
            
            **Option A (Recommended):** 
            ```bash
            pip install scikit-learn==1.4.0 pandas==2.1.4 numpy==1.26.4 --force-reinstall
            ```
            
            **Option B:** Re-train the pipeline locally using `train_local.py`
            """)
        else:
            st.error(f"❌ Failed to load pipeline: {e}")
        return None
    except Exception as e:
        st.error(f"❌ Unexpected error: {e}")
        return None

#def load_pipeline():
#    if not os.path.exists("pipeline_rf.pkl"):
#        st.error("❌ `pipeline_rf.pkl` not found! Please ensure it's in the same folder.")
#        return None
#    return joblib.load("pipeline_rf_v1.4.pkl")

pipeline = load_pipeline()

if pipeline is None:
    st.stop()

# Extract feature names dynamically from the fitted pipeline
try:
    preprocessor = pipeline.named_steps['preprocessor']
    num_cols = preprocessor.transformers_[0][2]
    cat_cols = preprocessor.transformers_[1][2]
    MAE = 22914
except Exception as e:
    st.error(f"⚠️ Failed to extract feature names: {e}")
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# APP LAYOUT
# ─────────────────────────────────────────────────────────────────────────────
st.title("🏠 House Price Prediction System")
st.markdown("Enter the property details below to get an instant market estimate.")

# Sidebar for instructions & model info
with st.sidebar:
    st.header("ℹ️ How It Works")
    st.markdown("""
    - This app uses a **Random Forest Pipeline** trained on real market data.
    - All preprocessing (imputation, encoding, scaling) happens automatically.
    - Predictions include a **confidence range** based on model error (MAE).
    """)
    st.markdown(f"**📊 Model MAE:** `${MAE:,.0f}`")
    st.markdown("""
    Property Details
    - MSSubClass: Type of dwelling involved in the sale.      
    - LotArea: Lot size in square feet.
    - OverallCond: Overall condition rating of the house.
    - YearBuilt: Original construction year.
    - YearRemodAdd: Remodel year (same as construction year if no remodeling).
    - BsmtFinSF2: Type 2 finished square feet of the basement.
    - TotalBsmtSF: Total basement area in square feet.

    Categorical Features:         
    - MSZoning: General zoning classification of the property.
       - RL: Residential Low Density
       - RM: Residential Medium Density
       - FV: Floating Village Residential
       - RH: Residential High Density
       - C (all): Commercial           
    - LotConfig: Configuration of the lot.
       - Inside: Inside lot
       - Corner: Corner lot
       - CulDSac: Cul-de-sac
       - FR2: Frontage on 2 sides of property
       - FR3: Frontage on 3 sides of property
    - BldgType: Type of dwelling.
       - 1Fam: Single-family Detached
       - TwnhsE: Townhouse End Unit
       - Twnhs: Townhouse Inside Unit
       - Duplex: Duplex
       - 2FmCon: Two-family Conversion; originally a single-family home
    - Exterior1st: Exterior covering of the house.
       - VinylSd: Vinyl Siding
       - MetalSd: Metal Siding
       - Wd Sdng: Wood Siding
       - HdBoard: Hardboard
       - BrkFace: Brick Face
       - WdShing: Wood Shingles
       - AsbShng: Asbestos Shingles
       - Stucco: Stucco
       - Plywood: Plywood
       - CemntBd: Cement Board    
    """)
    st.caption("Built with scikit-learn & Streamlit 🐍")

# ─────────────────────────────────────────────────────────────────────────────
# INPUT FORM
# ─────────────────────────────────────────────────────────────────────────────
with st.form("prediction_form", clear_on_submit=True):
    st.subheader("📝 Property Details")
    inputs = {}
    
    col1, col2 = st.columns(2)
    for i, col in enumerate(num_cols):
        with col1 if i % 2 == 0 else col2:
            clean_name = col.replace('_', ' ').title()
        
            if col in df.columns:
                default_val = float(df[col].median())
            else:
                default_val = 0.0

            inputs[col] = st.number_input(
                f"🔢 {clean_name}",
                min_value=0.0,
                value=default_val,
                step=1.0
            )
            #inputs[col] = st.number_input(f"🔢 {clean_name}", min_value=0.0, step=1.0, help="Enter numerical value")
            
    st.markdown("---")
    st.subheader("🏷️ Categorical Features")
    
    for col in cat_cols:
        clean_name = col.replace('_', ' ').title()
    
        if col in df.columns:
            options = sorted(df[col].dropna().unique())
            default_index = 0

            inputs[col] = st.selectbox(
                f"{clean_name}",
                options=options,
                index=default_index
            )
        else:
            inputs[col] = st.selectbox(f"{clean_name}", options=["Unknown"])
            
    submitted = st.form_submit_button("🔮 Predict Price", type="primary")

# ─────────────────────────────────────────────────────────────────────────────
# PREDICTION & DISPLAY
# ─────────────────────────────────────────────────────────────────────────────
if submitted:
    # 1️⃣ Input Validation
    missing = [k for k, v in inputs.items() if v is None]
    if missing:
        st.warning(f"⚠️ Please fill all fields. Missing: {', '.join(missing[:5])}...")
    else:
        # 2️⃣ Create DataFrame & Predict
        df_input = pd.DataFrame([inputs])
        
        with st.spinner("📊 Analyzing market patterns..."):
            try:
                pred = pipeline.predict(df_input)[0]
                lower = pred - MAE
                upper = pred + MAE
                
                # 3️⃣ Display Results
                st.success("✅ Prediction Ready!")
                st.markdown(f"### 💰 Estimated Price: `${pred:,.0f}`")
                st.info(f"📈 Confidence Range: `${lower:,.0f}` – `${upper:,.0f}` (±`${MAE:,.0f}`)")
                
                # 4️⃣ Optional Visualization: Feature Importance
                st.markdown("---")
                st.subheader("🔍 What Drove This Prediction?")
                
                model = pipeline.named_steps['model']
                ohe = preprocessor.named_transformers_['cat'].named_steps['onehot']
                ohe_features = ohe.get_feature_names_out(cat_cols)
                all_features = list(num_cols) + list(ohe_features)
                importances = model.feature_importances_
                
                # Top 8 features
                top_idx = np.argsort(importances)[-8:][::-1]
                fig, ax = plt.subplots(figsize=(8, 4))
                sns.barplot(
                    x=importances[top_idx], 
                    y=[all_features[i].replace('_', ' ').title() for i in top_idx],
                    ax=ax, palette="viridis", edgecolor="white"
                )
                ax.set_xlabel("Relative Importance")
                ax.set_title("Top Factors Influencing Price")
                st.pyplot(fig)
                
                # Downloadable result
                csv = df_input.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download Input Data",
                    data=csv,
                    file_name="house_input.csv",
                    mime="text/csv"
                )
                
            except Exception as e:
                st.error(f"❌ Prediction failed: {e}")
                st.info("Tip: Check that numerical values are reasonable and categorical options are selected.")
