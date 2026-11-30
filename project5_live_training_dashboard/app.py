import joblib
import pandas as pd
import streamlit as st

from training import build_model, evaluate_model, load_hospital_data, train_one_epoch

st.set_page_config(page_title="City Hospital | Live Training", page_icon="H", layout="wide")
data = load_hospital_data()

st.title("City Hospital · Live Training Dashboard")
st.caption("Breast-cancer Wisconsin benchmark · educational decision support only · no patient records")
st.warning("This dashboard is not a medical device and must not be used for diagnosis or treatment decisions.")

with st.sidebar:
    st.header("Training controls")
    hidden_layers = st.text_input("Hidden layers", "32,16")
    activation = st.selectbox("Activation", ["relu", "tanh", "logistic"])
    alpha = st.select_slider("L2 regularization (alpha)", [0.0001, 0.001, 0.01, 0.1, 1.0], 0.001)
    learning_rate = st.select_slider("Learning rate", [0.0005, 0.001, 0.003, 0.01], 0.001)
    epochs_per_click = st.slider("Epochs per click", 1, 25, 5)
    seed = st.number_input("Random seed", 1, 9999, 42)

state = st.session_state
if "model" not in state:
    state.model = None
    state.history = []
    state.signature = None

signature = (hidden_layers, activation, alpha, learning_rate, seed)
if state.signature != signature:
    state.model = None
    state.history = []
    state.signature = signature

left, right = st.columns([1, 1])
with left:
    st.subheader("1 · Train and watch the curves")
    col1, col2 = st.columns(2)
    with col1:
        start = st.button("Initialize model", width="stretch")
    with col2:
        train = st.button(f"Train {epochs_per_click} epoch(s)", type="primary", width="stretch")
    reset = st.button("Reset run", width="stretch")

    if reset:
        state.model = None
        state.history = []
    if start or (train and state.model is None):
        state.model = build_model(hidden_layers, activation, alpha, learning_rate, seed)
        state.history = []
        st.success("Model initialized. Scaling was fitted on training rows only.")
    if train and state.model is not None:
        progress = st.progress(0)
        chart_placeholder = st.empty()
        for index in range(epochs_per_click):
            row = train_one_epoch(state.model, data, len(state.history) + 1)
            state.history.append(row)
            frame = pd.DataFrame(state.history)
            chart_placeholder.line_chart(frame.set_index("epoch")[["train_loss", "validation_loss"]])
            progress.progress((index + 1) / epochs_per_click)
        progress.empty()

    if state.history:
        history = pd.DataFrame(state.history)
        latest = history.iloc[-1]
        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("Epoch", int(latest["epoch"]))
        metric2.metric("Validation accuracy", f"{latest['validation_accuracy']:.1%}")
        metric3.metric("Validation loss", f"{latest['validation_loss']:.4f}")
        st.line_chart(history.set_index("epoch")[["train_accuracy", "validation_accuracy"]])
        st.dataframe(history.tail(8), width="stretch", hide_index=True)

with right:
    st.subheader("2 · Held-out test evaluation")
    if state.model is None or not state.history:
        st.info("Initialize and train the model to unlock the untouched test-set evaluation.")
    else:
        results = evaluate_model(state.model, data)
        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("Test accuracy", f"{results['accuracy']:.1%}")
        metric2.metric("ROC AUC", f"{results['roc_auc']:.3f}")
        metric3.metric("Test log loss", f"{results['test_loss']:.4f}")
        st.write("Confusion matrix (rows = actual, columns = predicted)")
        st.dataframe(pd.DataFrame(results["confusion_matrix"], index=data.target_names, columns=data.target_names))
        st.write("Class mapping: 0 = malignant, 1 = benign")
        if st.button("Download trained model"):
            model_bytes = joblib.dumps(state.model)
            st.download_button("model.joblib", model_bytes, file_name="hospital_model.joblib")

st.divider()
st.subheader("3 · Screen a benchmark patient record")
if state.model is None or not state.history:
    st.info("Train a model before using the screening form.")
else:
    selected = ["mean radius", "mean texture", "mean perimeter", "mean area", "mean compactness"]
    raw = pd.DataFrame([data.scaler.mean_], columns=data.feature_names)
    inputs = st.columns(5)
    for column, feature in zip(inputs, selected):
        position = data.feature_names.index(feature)
        low, high = data.feature_min[position], data.feature_max[position]
        raw[feature] = column.number_input(feature, float(low), float(high), float(data.scaler.mean_[position]))
    scaled = data.scaler.transform(raw)
    malignant_probability = float(state.model.predict_proba(scaled)[0, 0])
    st.metric("Model-estimated malignant probability", f"{malignant_probability:.1%}")
    st.caption("A benchmark-model estimate only. A clinician must verify measurements, prevalence, calibration and all other evidence.")

st.divider()
with st.expander("Data and protocol"):
    st.write(f"Rows: {len(data.y_train) + len(data.y_valid) + len(data.y_test)} | Features: {len(data.feature_names)}")
    st.write(f"Train / validation / test: {len(data.y_train)} / {len(data.y_valid)} / {len(data.y_test)}")
    st.write("Stratified 70/15/15 split, random_state=42. StandardScaler is fitted only on training data.")
    st.write("The test set is scored only after training. One partial_fit call equals one epoch.")
