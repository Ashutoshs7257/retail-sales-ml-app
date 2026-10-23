import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# =========================================================
# 1. CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parent / "m5_processed_base.csv"

st.set_page_config(
    page_title="Retail AI | Sales Intelligence",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# 2. UI STYLING
# =========================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: #0b1120;
        color: #e5e7eb;
    }

    [data-testid="stSidebar"] {
        background: #101a2e;
        border-right: 1px solid #25334a;
    }

    .hero {
        padding: 30px;
        border-radius: 20px;
        background: linear-gradient(120deg, #142d50, #164e63);
        border: 1px solid #315575;
        margin-bottom: 22px;
    }

    .hero-label {
        color: #67e8f9;
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 2px;
    }

    .hero h1 {
        color: white;
        font-size: 34px;
        font-weight: 800;
        margin: 10px 0;
    }

    .hero p {
        color: #cbd5e1;
        font-size: 15px;
        margin-bottom: 0;
    }

    .metric-card {
        background: linear-gradient(145deg, #17243a, #111c30);
        border: 1px solid #293b54;
        border-radius: 16px;
        padding: 20px;
        min-height: 125px;
        margin-bottom: 12px;
    }

    .metric-title {
        color: #9db1c9;
        font-size: 12px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .metric-value {
        color: #ffffff;
        font-size: 26px;
        font-weight: 800;
        margin-top: 12px;
        overflow-wrap: anywhere;
    }

    .metric-note {
        color: #67e8f9;
        font-size: 12px;
        margin-top: 5px;
    }

    .section-title {
        color: #f8fafc;
        font-size: 24px;
        font-weight: 800;
        margin: 10px 0 5px;
    }

    .section-caption {
        color: #9db1c9;
        font-size: 13px;
        margin-bottom: 18px;
    }

    div[data-testid="stMetric"] {
        background: #14243a;
        border: 1px solid #293b54;
        border-radius: 13px;
        padding: 15px;
    }

    div.stButton > button {
        background: linear-gradient(90deg, #2563eb, #0891b2);
        color: white;
        border: 1px solid #3b82f6;
        border-radius: 10px;
        min-height: 42px;
        font-weight: 700;
    }

    .footer {
        text-align: center;
        color: #8193aa;
        font-size: 12px;
        padding: 28px 0 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 3. LOAD MODELS
# =========================================================

@st.cache_resource
def load_models():
    classifier = joblib.load(BASE_DIR / "zero_sales_classifier.pkl")
    regressor = joblib.load(BASE_DIR / "positive_sales_regressor.pkl")

    with open(BASE_DIR / "model_config.json", "r", encoding="utf-8") as f:
        config = json.load(f)

    with open(BASE_DIR / "category_options.json", "r", encoding="utf-8") as f:
        options = json.load(f)

    return classifier, regressor, config, options


try:
    classifier, regressor, config, options = load_models()
except Exception as exc:
    st.error("Unable to load the trained models.")
    st.exception(exc)
    st.stop()


FEATURES = config["feature_cols"]
CAT_COLS = config["categorical_cols"]
NUM_COLS = config["numerical_cols"]


# =========================================================
# 4. LOAD DATASET
# =========================================================

@st.cache_data(show_spinner=False)
def load_dataset():
    if not DATA_PATH.exists():
        return None

    df = pd.read_csv(DATA_PATH, low_memory=False)

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

    for col in ["sales", "sell_price"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


try:
    dataset = load_dataset()
except Exception as exc:
    dataset = None
    st.warning(f"Dataset could not be loaded: {exc}")


# =========================================================
# 5. HELPER FUNCTIONS
# =========================================================

def metric_card(title, value, note=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">{title}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def prepare_input(data):
    data = data.copy()

    # 1. Check required features
    missing = [col for col in FEATURES if col not in data.columns]

    if missing:
        raise ValueError(f"Missing required features: {missing}")

    # 2. Keep features in the correct order
    data = data[FEATURES].copy()

    # 3. Handle categorical features
    for col in CAT_COLS:
        data[col] = data[col].fillna("Unknown").astype(str)

    # 4. Convert numerical columns and handle missing/infinite values
    for col in NUM_COLS:
        data[col] = pd.to_numeric(data[col], errors="coerce")
        data[col] = data[col].replace([np.inf, -np.inf], np.nan)
        data[col] = data[col].fillna(0)

    # 5. Final validation
    if data[NUM_COLS].isna().any().any():
        raise ValueError("Numerical features contain missing values.")

    if not np.isfinite(data[NUM_COLS].to_numpy(dtype=float)).all():
        raise ValueError("Numerical features contain infinite values.")

    return data


def predict_sales(data, threshold=0.40):
    data = prepare_input(data)

    model = classifier.named_steps.get("model", classifier)
    classes = list(model.classes_)

    if 0 not in classes or 1 not in classes:
        raise ValueError(
            f"Unexpected classifier classes: {classes}. "
            "Expected 0 = zero sales and 1 = positive sales."
        )

    probabilities = classifier.predict_proba(data)
    positive_probability = probabilities[:, classes.index(1)]

    positive_mask = positive_probability >= threshold
    predictions = np.zeros(len(data), dtype=float)

    if positive_mask.any():
        predictions[positive_mask] = regressor.predict(
            data.loc[positive_mask]
        )

    predictions = np.maximum(predictions, 0)

    results = data.copy()
    results["positive_sales_probability"] = positive_probability
    results["predicted_sales"] = predictions
    results["predicted_status"] = np.where(
        positive_mask, "Positive Sales", "Zero Sales"
    )

    return results


def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    valid = np.isfinite(actual) & np.isfinite(predicted)
    actual = actual[valid]
    predicted = predicted[valid]

    if len(actual) == 0:
        return None

    mae = float(np.mean(np.abs(actual - predicted)))
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))

    ss_total = float(np.sum((actual - np.mean(actual)) ** 2))
    ss_residual = float(np.sum((actual - predicted) ** 2))

    r2 = (
        1 - ss_residual / ss_total
        if ss_total > 0
        else np.nan
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Rows": len(actual),
    }


def get_product_column(df):
    for col in ["item_id", "product_id", "product", "item"]:
        if col in df.columns:
            return col
    return None


# =========================================================
# 6. SIDEBAR
# =========================================================

with st.sidebar:
    st.markdown("## 🛍️ Retail AI")
    st.success("Trained models loaded")

    st.markdown("---")
    st.markdown("### Prediction Settings")

    threshold = st.slider(
        "Positive-sales threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.40,
        step=0.05,
    )

    st.caption(
        "Higher threshold means the classifier requires a higher "
        "positive-sales probability before predicting positive sales."
    )

    st.markdown("---")
    st.markdown("### ML Architecture")
    st.write("**Stage 1:** Zero-sales classification")
    st.write("**Stage 2:** Positive-sales regression")

    st.markdown("---")
    st.markdown("### Model Inputs")
    st.write(f"Features: **{len(FEATURES)}**")
    st.write(f"Categorical: **{len(CAT_COLS)}**")
    st.write(f"Numerical: **{len(NUM_COLS)}**")


# =========================================================
# 7. HEADER
# =========================================================

st.markdown(
    """
    <div class="hero">
        <div class="hero-label">SUPERVISED MACHINE LEARNING</div>
        <h1>Retail Sales Intelligence</h1>
        <p>
            Interactive retail analytics, product performance,
            sales prediction and price scenario simulation.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 8. NAVIGATION
# =========================================================

tab_overview, tab_analytics, tab_products, tab_predict, tab_batch, tab_evaluation, tab_scenario = st.tabs(
    [
        "🏠 Overview",
        "📊 Data Analytics",
        "🏆 Product Performance",
        "🤖 Sales Prediction",
        "📁 Batch Prediction",
        "🎯 Model Evaluation",
        "💰 Price Simulator",
    ]
)


# =========================================================
# 9. OVERVIEW / KPI DASHBOARD
# =========================================================

with tab_overview:
    st.markdown(
        '<div class="section-title">Executive KPI Dashboard</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-caption">'
        'A business overview of retail sales and the ML application.'
        '</div>',
        unsafe_allow_html=True,
    )

    if dataset is not None and "sales" in dataset.columns:
        sales = dataset["sales"].dropna()

        total_rows = len(dataset)
        total_sales = float(sales.sum())
        avg_sales = float(sales.mean()) if len(sales) else 0
        zero_share = float(sales.eq(0).mean() * 100) if len(sales) else 0
        positive_share = float(sales.gt(0).mean() * 100) if len(sales) else 0

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            metric_card("Dataset Rows", f"{total_rows:,}", "Observations loaded")

        with c2:
            metric_card("Total Units Sold", f"{total_sales:,.0f}", "Sum of recorded sales")

        with c3:
            metric_card("Average Sales", f"{avg_sales:,.2f}", "Units per observation")

        with c4:
            metric_card("Zero-Sales Share", f"{zero_share:.1f}%", "Rows with no sales")

        c5, c6, c7, c8 = st.columns(4)

        with c5:
            metric_card("Positive-Sales Share", f"{positive_share:.1f}%", "Rows with sales above zero")

        with c6:
            metric_card("Product IDs", f"{dataset['item_id'].nunique():,}" if "item_id" in dataset.columns else "N/A")

        with c7:
            metric_card("Stores", f"{dataset['store_id'].nunique():,}" if "store_id" in dataset.columns else "N/A")

        with c8:
            metric_card("Categories", f"{dataset['cat_id'].nunique():,}" if "cat_id" in dataset.columns else "N/A")

        st.markdown("### Sales status distribution")

        status_df = pd.DataFrame({
            "Sales status": ["Zero sales", "Positive sales"],
            "Observations": [
                int(sales.eq(0).sum()),
                int(sales.gt(0).sum()),
            ],
        }).set_index("Sales status")

        st.bar_chart(status_df)

        st.download_button(
            "⬇️ Download KPI Summary",
            data=pd.DataFrame([{
                "dataset_rows": total_rows,
                "total_units_sold": total_sales,
                "average_sales": avg_sales,
                "zero_sales_share_percent": zero_share,
                "positive_sales_share_percent": positive_share,
            }]).to_csv(index=False).encode("utf-8"),
            file_name="retail_kpi_summary.csv",
            mime="text/csv",
        )

    else:
        st.warning(
            f"Dataset not found at {DATA_PATH}. "
            "Model predictions remain available, but data KPIs require the CSV."
        )

    st.markdown("---")
    st.markdown("### How the system works")

    left, right = st.columns(2)

    with left:
        st.markdown(
            """
            **1. Product inputs**  
            Select product, store, price and calendar features.

            **2. Classification**  
            Estimate the probability of positive sales.

            **3. Regression**  
            Predict the sales quantity for rows classified as positive.

            **4. Results**  
            Review and download predictions.
            """
        )

    with right:
        st.markdown(
            """
            **Application features**

            - Business KPI dashboard
            - Product and store performance
            - Single and batch predictions
            - Model evaluation using actual test data
            - Price scenario simulation
            - Downloadable CSV reports
            """
        )


# =========================================================
# 10. DATA ANALYTICS
# =========================================================

with tab_analytics:
    st.markdown(
        '<div class="section-title">Retail Data Analytics</div>',
        unsafe_allow_html=True,
    )

    if dataset is None or "sales" not in dataset.columns:
        st.warning("Load m5_processed_base.csv to view analytics.")
    else:
        group_options = [
            col for col in ["cat_id", "dept_id", "store_id", "state_id"]
            if col in dataset.columns
        ]

        if group_options:
            selected_group = st.selectbox(
                "Analyze sales by",
                group_options,
                key="analytics_group",
            )

            grouped = (
                dataset.groupby(selected_group, dropna=False)["sales"]
                .agg(["sum", "mean", "count"])
                .sort_values("sum", ascending=False)
            )

            left, right = st.columns(2)

            with left:
                st.markdown("### Total sales")
                st.bar_chart(grouped[["sum"]].rename(columns={"sum": "Total sales"}))

            with right:
                st.markdown("### Average sales")
                st.bar_chart(grouped[["mean"]].rename(columns={"mean": "Average sales"}))

            st.dataframe(
                grouped.rename(columns={
                    "sum": "Total Sales",
                    "mean": "Average Sales",
                    "count": "Observations",
                }),
                use_container_width=True,
            )

            st.download_button(
                "Download grouped analytics",
                data=grouped.to_csv().encode("utf-8"),
                file_name="retail_grouped_analytics.csv",
                mime="text/csv",
            )

        if "sell_price" in dataset.columns:
            st.markdown("---")
            st.markdown("### Selling price vs actual sales")

            scatter_df = dataset[["sell_price", "sales"]].dropna()

            if len(scatter_df) > 3000:
                scatter_df = scatter_df.sample(3000, random_state=42)

            st.scatter_chart(
                scatter_df,
                x="sell_price",
                y="sales",
            )

            st.caption(
                "This chart shows association, not proof that price changes cause sales changes."
            )

        if "date" in dataset.columns and dataset["date"].notna().any():
            st.markdown("---")
            st.markdown("### Monthly sales")

            monthly_df = dataset.dropna(subset=["date", "sales"]).copy()
            monthly_df["Month"] = monthly_df["date"].dt.to_period("M").astype(str)

            monthly = (
                monthly_df.groupby("Month")["sales"]
                .sum()
                .sort_index()
                .to_frame("Total sales")
            )

            st.line_chart(monthly)


# =========================================================
# 11. TOP / BOTTOM PRODUCT PERFORMANCE
# =========================================================

with tab_products:
    st.markdown(
        '<div class="section-title">Product Performance Centre</div>',
        unsafe_allow_html=True,
    )

    if dataset is None or "sales" not in dataset.columns:
        st.warning("Dataset required for product performance analysis.")
    else:
        product_col = get_product_column(dataset)

        if product_col is None:
            st.warning("No product identifier column was found.")
        else:
            top_n = st.slider(
                "Number of products",
                min_value=5,
                max_value=30,
                value=10,
                key="top_bottom_n",
            )

            product_sales = (
                dataset.groupby(product_col, dropna=False)["sales"]
                .agg(["sum", "mean", "count"])
                .rename(columns={
                    "sum": "Total Sales",
                    "mean": "Average Sales",
                    "count": "Observations",
                })
            )

            product_sales = product_sales.sort_values(
                "Total Sales",
                ascending=False,
            )

            top_products = product_sales.head(top_n)
            bottom_products = product_sales.tail(top_n).sort_values("Total Sales")

            left, right = st.columns(2)

            with left:
                st.markdown("### 🏆 Top-performing products")
                st.bar_chart(top_products[["Total Sales"]])
                st.dataframe(top_products, use_container_width=True)

            with right:
                st.markdown("### ⚠️ Lowest-performing products")
                st.bar_chart(bottom_products[["Total Sales"]])
                st.dataframe(bottom_products, use_container_width=True)

            st.download_button(
                "Download product performance report",
                data=product_sales.to_csv().encode("utf-8"),
                file_name="retail_product_performance.csv",
                mime="text/csv",
            )

            if "store_id" in dataset.columns:
                st.markdown("---")
                st.markdown("### Store performance")

                store_sales = (
                    dataset.groupby("store_id")["sales"]
                    .sum()
                    .sort_values(ascending=False)
                    .to_frame("Total Sales")
                )

                st.bar_chart(store_sales)
                st.dataframe(store_sales, use_container_width=True)


# =========================================================
# 12. SINGLE SALES PREDICTION
# =========================================================

with tab_predict:
    st.markdown(
        '<div class="section-title">Sales Prediction Studio</div>',
        unsafe_allow_html=True,
    )

    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            item_id = st.selectbox("Item ID", options["item_id"])
            dept_id = st.selectbox("Department", options["dept_id"])
            cat_id = st.selectbox("Category", options["cat_id"])
            store_id = st.selectbox("Store", options["store_id"])

        with c2:
            weekday = st.selectbox("Weekday", options["weekday"])

            sell_price = st.number_input(
                "Selling price",
                min_value=0.0,
                value=5.0,
                step=0.5,
            )

            month = st.selectbox("Month", list(range(1, 13)), index=0)
            year = st.selectbox("Year", [2011, 2012, 2013, 2014, 2015, 2016], index=5)

        with c3:
            st.markdown("#### SNAP indicators")
            snap_CA = st.selectbox("California SNAP", [0, 1])
            snap_TX = st.selectbox("Texas SNAP", [0, 1])
            snap_WI = st.selectbox("Wisconsin SNAP", [0, 1])

        submitted = st.form_submit_button(
            "Generate Sales Prediction",
            use_container_width=True,
        )

    if submitted:
        row = {
            "item_id": str(item_id),
            "dept_id": str(dept_id),
            "cat_id": str(cat_id),
            "store_id": str(store_id),
            "weekday": str(weekday),
            "sell_price": sell_price,
            "month": month,
            "year": year,
            "snap_CA": snap_CA,
            "snap_TX": snap_TX,
            "snap_WI": snap_WI,
        }

        input_df = pd.DataFrame([row], columns=FEATURES)

        try:
            with st.spinner("Running the ML pipeline..."):
                result = predict_sales(input_df, threshold)

            predicted_sales = float(result["predicted_sales"].iloc[0])
            probability = float(result["positive_sales_probability"].iloc[0])
            status = result["predicted_status"].iloc[0]

            st.markdown("---")
            st.markdown("### Prediction results")

            r1, r2, r3 = st.columns(3)

            r1.metric("Predicted sales", f"{predicted_sales:.2f} units")
            r2.metric("Positive-sales probability", f"{probability:.1%}")
            r3.metric("Predicted status", status)

            st.progress(
                min(max(probability, 0.0), 1.0),
                text="Probability of positive sales",
            )

            st.dataframe(result, use_container_width=True)

            st.download_button(
                "Download prediction",
                data=result.to_csv(index=False).encode("utf-8"),
                file_name="retail_prediction.csv",
                mime="text/csv",
            )

        except Exception as exc:
            st.error("Prediction failed.")
            st.exception(exc)


# =========================================================
# 13. BATCH PREDICTION
# =========================================================

with tab_batch:
    st.markdown(
        '<div class="section-title">Batch Prediction Centre</div>',
        unsafe_allow_html=True,
    )

    sample = pd.DataFrame(columns=FEATURES)

    sample.loc[0] = [
        options["item_id"][0],
        options["dept_id"][0],
        options["cat_id"][0],
        options["store_id"][0],
        options["weekday"][0],
        5.0,
        1,
        2016,
        0,
        0,
        0,
    ]

    st.download_button(
        "Download CSV template",
        data=sample.to_csv(index=False).encode("utf-8"),
        file_name="retail_input_template.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload input CSV", type=["csv"])

    if uploaded is not None:
        try:
            batch = pd.read_csv(uploaded)

            st.markdown("### Input preview")
            st.dataframe(batch.head(10), use_container_width=True)

            missing = [col for col in FEATURES if col not in batch.columns]

            if missing:
                st.error(f"Missing required columns: {missing}")
            elif batch.empty:
                st.warning("The uploaded CSV has no rows.")
            elif len(batch) > 50000:
                st.warning("For this demo, upload at most 50,000 rows.")
            elif st.button("Predict all rows", use_container_width=True):
                with st.spinner("Generating predictions..."):
                    results = predict_sales(batch, threshold)

                b1, b2, b3 = st.columns(3)

                b1.metric(
                    "Predicted units",
                    f"{results['predicted_sales'].sum():,.2f}",
                )

                positive_rows = int(
                    results["predicted_status"].eq("Positive Sales").sum()
                )

                b2.metric("Positive-sales rows", f"{positive_rows:,}")
                b3.metric("Zero-sales rows", f"{len(results) - positive_rows:,}")

                st.markdown("### Prediction results")
                st.dataframe(results, use_container_width=True)

                st.markdown("### Predicted sales distribution")

                clipped = results["predicted_sales"].clip(
                    upper=results["predicted_sales"].quantile(0.99)
                )

                st.bar_chart(clipped.reset_index(drop=True))

                st.download_button(
                    "Download all predictions",
                    data=results.to_csv(index=False).encode("utf-8"),
                    file_name="retail_batch_predictions.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

        except Exception as exc:
            st.error("Unable to process the uploaded CSV.")
            st.exception(exc)


# =========================================================
# 14. ACTUAL VS PREDICTED MODEL EVALUATION
# =========================================================

with tab_evaluation:
    st.markdown(
        '<div class="section-title">Model Evaluation Centre</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        "Evaluate the saved models against actual sales observations "
        "from the processed dataset."
    )

    st.warning(
        "The evaluation below uses available dataset rows as a proxy test "
        "set unless you supply a separate held-out test CSV. For a rigorous "
        "final report, use the exact untouched test split from training."
    )

    if dataset is None or "sales" not in dataset.columns:
        st.warning("Dataset with actual sales is required for evaluation.")
    else:
        eval_df = dataset.dropna(subset=["sales"]).copy()

        missing_features = [col for col in FEATURES if col not in eval_df.columns]

        if missing_features:
            st.error(f"Evaluation dataset is missing features: {missing_features}")
        else:
            max_eval_rows = min(5000, len(eval_df))

            eval_rows = st.slider(
                "Evaluation sample size",
                min_value=min(100, max_eval_rows),
                max_value=max_eval_rows,
                value=min(1000, max_eval_rows),
                step=100 if max_eval_rows >= 1000 else 1,
            )

            if st.button("Evaluate saved models", use_container_width=True):
                try:
                    with st.spinner("Evaluating model predictions..."):
                        eval_sample = eval_df.sample(
                            n=eval_rows,
                            random_state=42,
                        ).copy()

                        actual = eval_sample["sales"].to_numpy(dtype=float)
                        eval_predictions = predict_sales(
                            eval_sample[FEATURES],
                            threshold,
                        )

                        predicted = eval_predictions["predicted_sales"].to_numpy(
                            dtype=float
                        )

                        metrics = calculate_metrics(actual, predicted)

                        eval_output = eval_sample[FEATURES].copy()
                        eval_output["actual_sales"] = actual
                        eval_output["predicted_sales"] = predicted
                        eval_output["absolute_error"] = np.abs(actual - predicted)

                    if metrics:
                        e1, e2, e3, e4 = st.columns(4)

                        e1.metric("MAE", f"{metrics['MAE']:.3f}")
                        e2.metric("RMSE", f"{metrics['RMSE']:.3f}")
                        e3.metric(
                            "R²",
                            f"{metrics['R2']:.3f}"
                            if np.isfinite(metrics["R2"])
                            else "N/A",
                        )
                        e4.metric("Rows evaluated", f"{metrics['Rows']:,}")

                        st.markdown("### Actual vs predicted sales")

                        chart_df = eval_output[
                            ["actual_sales", "predicted_sales"]
                        ].head(300).reset_index(drop=True)

                        chart_df.index.name = "Observation"
                        st.line_chart(chart_df)

                        st.markdown("### Prediction error distribution")

                        error_df = eval_output[["absolute_error"]].copy()
                        error_df["absolute_error"] = error_df[
                            "absolute_error"
                        ].clip(upper=error_df["absolute_error"].quantile(0.99))

                        st.bar_chart(error_df.head(100).reset_index(drop=True))

                        st.markdown("### Evaluation predictions")
                        st.dataframe(eval_output.head(100), use_container_width=True)

                        st.download_button(
                            "Download evaluation results",
                            data=eval_output.to_csv(index=False).encode("utf-8"),
                            file_name="retail_model_evaluation.csv",
                            mime="text/csv",
                        )

                except Exception as exc:
                    st.error("Model evaluation failed.")
                    st.exception(exc)

    st.markdown("---")
    st.markdown("### Metric definitions")

    st.markdown(
        """
        - **MAE:** Average absolute difference between actual and predicted sales.
        - **RMSE:** Penalizes large prediction errors more heavily.
        - **R²:** Measures model fit relative to a mean-prediction baseline.
        """
    )


# =========================================================
# 15. PRICE SCENARIO SIMULATOR
# =========================================================

with tab_scenario:
    st.markdown(
        '<div class="section-title">Price Scenario Simulator</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        "Compare the model's sales estimate at the current price "
        "against a user-selected alternative price."
    )

    st.info(
        "This is a model-based scenario comparison, not proof of the "
        "causal effect of changing prices."
    )

    with st.form("scenario_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            scenario_item = st.selectbox(
                "Product",
                options["item_id"],
                key="scenario_item",
            )

            scenario_dept = st.selectbox(
                "Department",
                options["dept_id"],
                key="scenario_dept",
            )

            scenario_cat = st.selectbox(
                "Category",
                options["cat_id"],
                key="scenario_cat",
            )

            scenario_store = st.selectbox(
                "Store",
                options["store_id"],
                key="scenario_store",
            )

        with c2:
            scenario_weekday = st.selectbox(
                "Weekday",
                options["weekday"],
                key="scenario_weekday",
            )

            current_price = st.number_input(
                "Current price",
                min_value=0.0,
                value=5.0,
                step=0.5,
                key="current_price",
            )

            new_price = st.number_input(
                "Scenario price",
                min_value=0.0,
                value=6.0,
                step=0.5,
                key="new_price",
            )

        with c3:
            scenario_month = st.selectbox(
                "Month",
                list(range(1, 13)),
                key="scenario_month",
            )

            scenario_year = st.selectbox(
                "Year",
                [2011, 2012, 2013, 2014, 2015, 2016],
                index=5,
                key="scenario_year",
            )

            scenario_snap_ca = st.selectbox(
                "California SNAP",
                [0, 1],
                key="scenario_snap_ca",
            )

            scenario_snap_tx = st.selectbox(
                "Texas SNAP",
                [0, 1],
                key="scenario_snap_tx",
            )

            scenario_snap_wi = st.selectbox(
                "Wisconsin SNAP",
                [0, 1],
                key="scenario_snap_wi",
            )

        simulate = st.form_submit_button(
            "Compare Price Scenarios",
            use_container_width=True,
        )

    if simulate:
        base_row = {
            "item_id": str(scenario_item),
            "dept_id": str(scenario_dept),
            "cat_id": str(scenario_cat),
            "store_id": str(scenario_store),
            "weekday": str(scenario_weekday),
            "sell_price": current_price,
            "month": scenario_month,
            "year": scenario_year,
            "snap_CA": scenario_snap_ca,
            "snap_TX": scenario_snap_tx,
            "snap_WI": scenario_snap_wi,
        }

        scenario_row = base_row.copy()
        scenario_row["sell_price"] = new_price

        scenario_df = pd.DataFrame(
            [base_row, scenario_row],
            columns=FEATURES,
        )

        try:
            with st.spinner("Comparing price scenarios..."):
                scenario_results = predict_sales(
                    scenario_df,
                    threshold,
                )

            current_sales = float(
                scenario_results["predicted_sales"].iloc[0]
            )

            scenario_sales = float(
                scenario_results["predicted_sales"].iloc[1]
            )

            current_revenue = current_price * current_sales
            scenario_revenue = new_price * scenario_sales

            sales_change = scenario_sales - current_sales
            revenue_change = scenario_revenue - current_revenue

            sales_change_pct = (
                sales_change / current_sales * 100
                if current_sales != 0
                else np.nan
            )

            revenue_change_pct = (
                revenue_change / current_revenue * 100
                if current_revenue != 0
                else np.nan
            )

            st.markdown("---")
            st.markdown("### Scenario comparison")

            s1, s2, s3 = st.columns(3)

            s1.metric(
                "Current estimated sales",
                f"{current_sales:.2f} units",
            )

            s2.metric(
                "Scenario estimated sales",
                f"{scenario_sales:.2f} units",
                delta=f"{sales_change:+.2f} units",
            )

            s3.metric(
                "Sales change",
                f"{sales_change_pct:+.2f}%"
                if np.isfinite(sales_change_pct)
                else "N/A",
            )

            st.markdown("### Estimated revenue comparison")

            r1, r2, r3 = st.columns(3)

            r1.metric(
                "Current estimated revenue",
                f"{current_revenue:.2f}",
            )

            r2.metric(
                "Scenario estimated revenue",
                f"{scenario_revenue:.2f}",
                delta=f"{revenue_change:+.2f}",
            )

            r3.metric(
                "Revenue change",
                f"{revenue_change_pct:+.2f}%"
                if np.isfinite(revenue_change_pct)
                else "N/A",
            )

            comparison_df = pd.DataFrame({
                "Scenario": ["Current price", "Alternative price"],
                "Price": [current_price, new_price],
                "Predicted sales": [current_sales, scenario_sales],
                "Estimated revenue": [current_revenue, scenario_revenue],
            })

            st.markdown("### Visual comparison")

            st.bar_chart(
                comparison_df.set_index("Scenario")[["Predicted sales"]]
            )

            st.bar_chart(
                comparison_df.set_index("Scenario")[["Estimated revenue"]]
            )

            st.dataframe(comparison_df, use_container_width=True)

            st.download_button(
                "Download price scenario report",
                data=comparison_df.to_csv(index=False).encode("utf-8"),
                file_name="retail_price_scenario.csv",
                mime="text/csv",
            )

        except Exception as exc:
            st.error("Scenario simulation failed.")
            st.exception(exc)


# =========================================================
# 16. FOOTER
# =========================================================

st.markdown(
    """
    <div class="footer">
        RETAIL AI • SALES INTELLIGENCE PLATFORM<br>
        Supervised Machine Learning | Retail Analytics | Model Evaluation
    </div>
    """,
    unsafe_allow_html=True,
)