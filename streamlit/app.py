import streamlit as st
import numpy as np
import joblib
from tensorflow.keras.models import load_model
import pandas as pd
import os

import matplotlib.pyplot as plt
import seaborn as sns


from ui_utils import (
    load_eeg_from_streamlit,
    extract_features,
    EMOTION_MAP
)

# page config
st.set_page_config(page_title="EEG Emotion Detection", layout="wide", initial_sidebar_state="expanded")

st.title(" EEG Emotion Detection ")

# Sidebar settings
st.sidebar.title(" Settings")
model_choice = st.sidebar.selectbox(
    "Choose Model:",
    ["Deep Neural Network (DNN)", "Support Vector Machine (SVM)", "Random Forest (RF)"]
)

scaler = joblib.load("models/scaler.save")


if model_choice == "Deep Neural Network (DNN)":
    model = load_model("models/final_model.keras")
elif model_choice == "Support Vector Machine (SVM)":
    model = joblib.load("models/svm_model.pkl")
else:
    model = joblib.load("models/rf_model.pkl")   



# Tabs
tab1, tab2 = st.tabs([" Emotion Prediction", " Model Comparison"])

# ----------------------------------------------------
# TAB 1 — EMOTION PREDICTION SECTION
# ----------------------------------------------------
with tab1:
    st.header(" Upload EEG CSV File")

    uploaded = st.file_uploader("Upload Neuphony EEG CSV", type=["csv"])

    if uploaded:
        st.success("File uploaded successfully!")

        # Extract EEG
        arr = load_eeg_from_streamlit(uploaded)
        feats = extract_features(arr)

        # Scale
        feats_scaled = scaler.transform(feats)



        # ---------------- PREDICTION ----------------
        if model_choice == "Support Vector Machine (SVM)":
            window_probs = model.predict_proba(feats_scaled)

        elif model_choice == "Random Forest (RF)":
            window_probs = model.predict_proba(feats_scaled)

        else:  # DNN
            window_probs = model.predict(feats_scaled)

        # Average probabilities
        probs = np.mean(window_probs, axis=0)
        final_label = int(np.argmax(probs))


        emotion = EMOTION_MAP[final_label]
        st.subheader(f" Predicted Emotion: **{emotion.upper()}**")

        if probs is not None:
            st.write("### Probability Distribution")
            # st.bar_chart(probs)
           

            df = pd.DataFrame({
                "Emotion": [EMOTION_MAP[i] for i in range(len(probs))],
                "Probability": probs
            })

            st.bar_chart(df, x="Emotion", y="Probability")


        st.write("###  Feature Extraction Complete")
        st.write("Extracted feature shape:", feats.shape)

        # =======================================================
        # 1️⃣ RAW EEG SIGNAL PLOT (6 CHANNELS)
        # =======================================================
        st.write("---")
        st.write("##  Raw EEG Signals (All 6 Channels)")

        import matplotlib.pyplot as plt

        fig_raw, ax_raw = plt.subplots(figsize=(10, 4))

        for i, ch in enumerate(["Fp1","Fp2","F3","F4","Fz","Pz"]):
            ax_raw.plot(arr[i], label=ch)

        ax_raw.set_title("Raw EEG Signals (6 Channels)")
        ax_raw.set_xlabel("Time (samples)")
        ax_raw.set_ylabel("Amplitude")
        ax_raw.legend(loc="upper right")

        st.pyplot(fig_raw)


        # =======================================================
        # 2️⃣ ENHANCED BAND POWER GRAPH (Option C)
        # =======================================================
        st.write("---")
        st.write("## Band-wise Comparison Plots")
        
        bp = feats[:, :30]           # (windows, 30)
        bp_avg = np.mean(bp, axis=0) # (30,)
        bp_matrix = bp_avg.reshape(6, 5)  # (6 channels × 5 bands)

        bands = ["delta", "theta", "alpha", "beta", "gamma"]
        channels = ["Fp1", "Fp2", "F3", "F4", "Fz", "Pz"]

        bp_plot = bp_matrix.copy()
      


        # ---- Dominant Band Summary ----
        band_sums = bp_matrix.sum(axis=0)       # sum power per band
        dominant_band = bands[np.argmax(band_sums)]

        st.info(f"###  Dominant Frequency Band: **{dominant_band.upper()}**")

        # ---- Band-wise plots ----
        import matplotlib.pyplot as plt

        fig, axs = plt.subplots(2, 3, figsize=(18, 8))
        axs = axs.flatten()

        for i, band in enumerate(bands):
            ax = axs[i]
            values = bp_matrix[:, i]  # all 6 channels for this band

            ax.bar(channels, values)
            ax.set_title(f"{band.upper()} Band Power", fontsize=14)
            ax.set_xlabel("Channels", fontsize=11)
            ax.set_ylabel("Power", fontsize=11)
            ax.tick_params(axis="x", rotation=45)

        # Hide last subplot if unused
        axs[-1].axis("off")
        plt.tight_layout()

        st.pyplot(fig)

        # =======================================================
        # 3️⃣ WINDOW-WISE EMOTION PREDICTION GRAPH
        # =======================================================
        st.write("---")
        st.write("##  Emotion Prediction Over Time (Window-wise)")

        if model_choice == "Deep Neural Network (DNN)":
            window_pred_labels = np.argmax(window_probs, axis=1)
        else:
            window_pred_labels = np.argmax(window_probs, axis=1)

        fig_win, ax_win = plt.subplots(figsize=(10, 3))
        ax_win.plot(window_pred_labels, marker="o")
        ax_win.set_title("Window-wise Emotion Predictions")
        ax_win.set_xlabel("Window Index")
        ax_win.set_ylabel("Predicted Label (0=happy,1=stressed,2=calm,3=focused)")
        ax_win.grid(True)

        st.pyplot(fig_win)



        # suggestion cards
        st.write("---")
        st.write("## Suggested Activities")

        if emotion == "happy":
            st.image("streamlit/assets/HAPPY.png", width=180)
            # st.write(os.path.exists("streamlit/assets/happy.jpg"))
            st.success("You're doing great! Keep enjoying your day ")
            st.write("- Keep doing uplifting activities")
            st.write("- Socialize, enjoy music, continue the flow")

        elif emotion == "calm":
            st.image("streamlit/assets/calm.png", width=180)
            st.info("You seem calm and relaxed ")
            st.write("- Continue mindfulness")
            st.write("- Go for a walk or have tea")

        elif emotion == "stressed":
            st.image("streamlit/assets/stressed.png", width=180)
            st.warning("Stress detected ")
            st.write("- Try 4-7-8 breathing technique")
            st.write("- Take a short break")
            st.write("- Do light stretching")

        elif emotion == "focused":
            st.image("streamlit/assets/focused.png", width=180)
            st.success("You are highly focused 🎯")
            st.write("- Continue your productivity")
            st.write("- Stay hydrated")

# ----------------------------------------------------
# TAB 2 — MODEL COMPARISON SECTION
# ----------------------------------------------------
with tab2:
    st.header(" Model Comparison ")

    # Load dataset
    X_full = np.load("data/features.npy")
    y_full = np.load("data/labels.npy")

    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, f1_score
    import time

    X_train, X_test, y_train, y_test = train_test_split(
        X_full, y_full, test_size=0.2, stratify=y_full, random_state=42
    )

    X_test_scaled = scaler.transform(X_test)

    # Load all three models
    dnn_model = load_model("models/final_model.keras")
    svm_model = joblib.load("models/svm_model.pkl")
    rf_model = joblib.load("models/rf_model.pkl")

    # ----------------------------
    # DNN PREDICTION
    # ----------------------------
    dnn_probs = dnn_model.predict(X_test_scaled)
    dnn_preds = np.argmax(dnn_probs, axis=1)
    dnn_acc = accuracy_score(y_test, dnn_preds)
    dnn_cm = confusion_matrix(y_test, dnn_preds)
    dnn_report = classification_report(y_test, dnn_preds, output_dict=True)
    dnn_macro_f1 = dnn_report["macro avg"]["f1-score"]
    dnn_confidence = np.mean(np.max(dnn_probs, axis=1))

    # ----------------------------
    # SVM PREDICTION
    # ----------------------------
    svm_probs = svm_model.predict_proba(X_test_scaled)
    svm_preds = np.argmax(svm_probs, axis=1)
    svm_acc = accuracy_score(y_test, svm_preds)
    svm_cm = confusion_matrix(y_test, svm_preds)
    svm_report = classification_report(y_test, svm_preds, output_dict=True)
    svm_macro_f1 = svm_report["macro avg"]["f1-score"]
    svm_confidence = np.mean(np.max(svm_probs, axis=1))

    # ----------------------------
    # RF PREDICTION
    # ----------------------------
    rf_probs = rf_model.predict_proba(X_test_scaled)
    rf_preds = np.argmax(rf_probs, axis=1)
    rf_acc = accuracy_score(y_test, rf_preds)
    rf_cm = confusion_matrix(y_test, rf_preds)
    rf_report = classification_report(y_test, rf_preds, output_dict=True)
    rf_macro_f1 = rf_report["macro avg"]["f1-score"]
    rf_confidence = np.mean(np.max(rf_probs, axis=1))

    # ----------------------------
    # 1️ Accuracy Comparison
    # ----------------------------
    st.subheader(" Accuracy ")
    c1, c2, c3 = st.columns(3)
    c1.metric("DNN ", f"{dnn_acc*100:.2f}%")
    c2.metric("SVM ", f"{svm_acc*100:.2f}%")
    c3.metric("RF ", f"{rf_acc*100:.2f}%")

    st.write("---")

    # ----------------------------
    # Bar Chart Race - Metric Comparison
    # ----------------------------
    st.subheader(" Model Performance Comparison")

    # Create comparison data
    metrics_data = {
        'Model': ['DNN', 'SVM', 'RF'],
        'Accuracy': [dnn_acc, svm_acc, rf_acc],
        'Precision': [dnn_report['weighted avg']['precision'], 
                     svm_report['weighted avg']['precision'], 
                     rf_report['weighted avg']['precision']],
        'Recall': [dnn_report['weighted avg']['recall'], 
                  svm_report['weighted avg']['recall'], 
                  rf_report['weighted avg']['recall']],
        'F1-Score': [dnn_report['weighted avg']['f1-score'], 
                    svm_report['weighted avg']['f1-score'], 
                    rf_report['weighted avg']['f1-score']]
    }
    
    df_metrics = pd.DataFrame(metrics_data)
    
    # Melt for plotting
    df_melted = df_metrics.melt(id_vars=['Model'], 
                               value_vars=['Accuracy', 'Precision', 'Recall', 'F1-Score'],
                               var_name='Metric', 
                               value_name='Score')

    # Create the bar chart
    fig_bar = plt.figure(figsize=(5, 2))
    sns.barplot(data=df_melted, x='Metric', y='Score', hue='Model', 
               palette=['#1f77b4', '#2ca02c', '#ff7f0e'])
    plt.title('Model Performance Across Different Metrics')
    plt.ylim(0, 1)
    plt.legend(title='Models')
    plt.grid(axis='y', alpha=0.3)

    st.pyplot(fig_bar)

    st.write("---")   
    # ----------------------------
    # 2️ Confusion Matrices (side-by-side)
    # ----------------------------
    st.subheader(" Confusion Matrices")

    colA, colB, colC = st.columns(3)

    # DNN
    fig_dnn, ax_dnn = plt.subplots(figsize=(3.5, 3))
    sns.heatmap(dnn_cm, annot=True, cmap="Blues", fmt="d", ax=ax_dnn)
    ax_dnn.set_title("DNN")
    colA.pyplot(fig_dnn)

    # SVM
    fig_svm, ax_svm = plt.subplots(figsize=(3.5, 3))
    sns.heatmap(svm_cm, annot=True, cmap="Greens", fmt="d", ax=ax_svm)
    ax_svm.set_title("SVM")
    colB.pyplot(fig_svm)

    # RF
    fig_rf, ax_rf = plt.subplots(figsize=(3.5, 3))
    sns.heatmap(rf_cm, annot=True, cmap="Oranges", fmt="d", ax=ax_rf)
    ax_rf.set_title("Random Forest")
    colC.pyplot(fig_rf)

    st.write("---")

    # ----------------------------
    # 4️ Model Confidence Comparison
    # ----------------------------
    st.subheader(" Model Confidence")

    conf_df = pd.DataFrame({
        "Model": ["DNN", "SVM", "Random Forest"],
        "Avg Confidence": [dnn_confidence, svm_confidence, rf_confidence]
    })

    st.bar_chart(conf_df, x="Model", y="Avg Confidence")

    st.write("---")

    # ----------------------------
    # 5️ Prediction Latency Comparison
    # ----------------------------
    st.subheader(" Prediction Latency (Speed Test)")

    def measure_latency(model, data, model_type):
        start = time.time()
        if model_type == "dnn":
            model.predict(data)
        else:
            model.predict_proba(data)
        end = time.time()
        return (end - start)

    # time for one sample
    one_sample = X_test_scaled[0].reshape(1, -1)

    dnn_t1 = measure_latency(dnn_model, one_sample, "dnn")
    svm_t1 = measure_latency(svm_model, one_sample, "svm")
    rf_t1 = measure_latency(rf_model, one_sample, "rf")

    # time for full batch
    dnn_tb = measure_latency(dnn_model, X_test_scaled, "dnn")
    svm_tb = measure_latency(svm_model, X_test_scaled, "svm")
    rf_tb = measure_latency(rf_model, X_test_scaled, "rf")

    lat_df = pd.DataFrame({
        "Model": ["DNN", "SVM", "Random Forest"],
        "1 Sample (sec)": [dnn_t1, svm_t1, rf_t1],
        "Full Batch (sec)": [dnn_tb, svm_tb, rf_tb]
    })

    st.dataframe(lat_df)
    
    


    



    
    




























































