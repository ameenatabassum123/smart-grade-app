import streamlit as st
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt

st.title("Student Grade Prediction App ")

if "base_data" not in st.session_state:
    csv_file = "EDA_Formatted_Data.csv"
    if os.path.exists(csv_file):
        st.session_state.base_data = pd.read_csv(csv_file)
    else:
        st.error(f"❌ {csv_file} not found!")
        st.stop()


if "knn" not in st.session_state:
    model_file = "knn_model.pkl"
    if os.path.exists(model_file):
        st.session_state.knn = joblib.load(model_file)
    else:
        st.error(f"❌ {model_file} not found!")
        st.stop()


if "predictions" not in st.session_state:
    st.session_state.predictions = st.session_state.base_data.copy()

# Calculate statistics for standardization
if "internal_stats" not in st.session_state:
    st.session_state.internal_stats = {
        "mean": st.session_state.base_data["Internal Marks (Standardized)"].mean(),
        "std": st.session_state.base_data["Internal Marks (Standardized)"].std()
    }
    
if "preboard_stats" not in st.session_state:
    st.session_state.preboard_stats = {
        "mean": st.session_state.base_data["Preboard Marks (Standardized)"].mean(),
        "std": st.session_state.base_data["Preboard Marks (Standardized)"].std()
    }

st.header("Predict Student Grade")
internal_raw = st.number_input("Internal Marks (0 to 40)", 0.0, 40.0, step=1.0)
preboard_raw = st.number_input("Preboard Marks (0 to 60)", 0.0, 60.0, step=1.0)


if st.button("Predict Grade"):
    # Standardize input values - map UI ranges to training data ranges
    # UI ranges: Internal (0-40), Preboard (0-60)
    # Training data standardized ranges: Internal (-5.37 to 1.47), Preboard (-1.86 to 1.69)
    # Linear transformation: new_value = (old_value - old_min) * (new_max - new_min) / (old_max - old_min) + new_min
    
    # Map Internal marks (0-40) to standardized range (-5.37 to 1.47)
    internal_min_std, internal_max_std = -5.37, 1.47
    internal_std = (internal_raw - 0) * (internal_max_std - internal_min_std) / (40 - 0) + internal_min_std
    
    # Map Preboard marks (0-60) to standardized range (-1.86 to 1.69)
    preboard_min_std, preboard_max_std = -1.86, 1.69
    preboard_std = (preboard_raw - 0) * (preboard_max_std - preboard_min_std) / (60 - 0) + preboard_min_std
    
    # Create DataFrame with proper column names to avoid sklearn warnings
    input_data = pd.DataFrame({
        "Internal Marks (Standardized)": [internal_std],
        "Preboard Marks (Standardized)": [preboard_std]
    })
    prediction = st.session_state.knn.predict(input_data)[0]
    st.success(f"Predicted Grade: {prediction}")

    # Calculate dataset statistics for comparison
    base_data = st.session_state.base_data
    mean_internal = base_data["Internal Marks (Standardized)"].mean()
    mean_preboard = base_data["Preboard Marks (Standardized)"].mean()
    mean_grade = base_data["Predicted Grade"].mean()
    
    # Add current prediction to session state for history tracking
    new_row = {
        "Internal Marks (Standardized)": internal_std,
        "Preboard Marks (Standardized)": preboard_std,
        "Predicted Grade": prediction
    }
    st.session_state.predictions = pd.concat(
        [st.session_state.predictions, pd.DataFrame([new_row])],
        ignore_index=True
    )

    st.header("Prediction Analysis")
    
    # Visualization 1: Comparison with dataset averages
    st.subheader("Your Input vs Dataset Averages (Standardized)")
    st.caption("Values are standardized for model comparison")
    comparison_data = pd.DataFrame({
        "Metric": ["Internal Marks", "Preboard Marks"],
        "Your Input (Standardized)": [internal_std, preboard_std],
        "Dataset Average": [mean_internal, mean_preboard]
    })
    st.bar_chart(comparison_data.set_index("Metric"))
    
    # Visualization 2: Feature contribution analysis
    st.subheader("Feature Analysis (Standardized)")
    st.caption("Values are standardized for model comparison")
    feature_importance = pd.DataFrame({
        "Feature": ["Internal Marks", "Preboard Marks"],
        "Value": [internal_std, preboard_std],
        "Average": [mean_internal, mean_preboard]
    })
    
    # Calculate how each feature compares to average (percentage difference)
    feature_importance["Difference_from_Avg"] = (
        (feature_importance["Value"] - feature_importance["Average"]) /
        feature_importance["Average"] * 100
    )
    
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ['green' if x > 0 else 'red' for x in feature_importance["Difference_from_Avg"]]
    ax.bar(feature_importance["Feature"], feature_importance["Difference_from_Avg"], color=colors)
    ax.set_ylabel("Percentage Difference from Average (%)")
    ax.set_title("How Your Scores Compare to Dataset Averages")
    ax.axhline(y=0, color='black', linewidth=0.5)
    st.pyplot(fig)
    
    # Visualization 3: Grade distribution with current prediction highlighted
    st.subheader("Grade Distribution")
    temp_df = st.session_state.predictions
    grade_counts = temp_df['Predicted Grade'].value_counts().sort_index()
    
    fig, ax = plt.subplots(figsize=(10, 4))
    bars = ax.bar(grade_counts.index, grade_counts.values,
                   color=['red' if x == prediction else 'blue' for x in grade_counts.index])
    ax.set_xlabel("Predicted Grade")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of All Predictions (Your Grade Highlighted)")
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{int(height)}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom')
    
    st.pyplot(fig)
    
    # Visualization 4: Performance summary
    st.subheader("Performance Summary")
    performance_data = pd.DataFrame({
        "Metric": ["Your Predicted Grade", "Dataset Average Grade"],
        "Value": [prediction, mean_grade]
    })
    st.table(performance_data)
    
    # Show input values
    st.subheader("Your Input Values")
    input_data = pd.DataFrame({
        "Metric": ["Internal Marks (Raw)", "Preboard Marks (Raw)"],
        "Value": [internal_raw, preboard_raw]
    })
    st.table(input_data)
    
    # Show how many predictions have been made
    st.caption(f"Total predictions made: {len(st.session_state.predictions)}")
