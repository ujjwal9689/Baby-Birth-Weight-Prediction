
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Baby Birth Weight Analytics",
    page_icon="👶",
    layout="wide"
)

st.title("👶 Baby Birth Weight Prediction")
st.caption("Healthcare Data Analytics | Machine Learning Dashboard")

st.markdown("""
<style>
.stApp {
    background-color: #f5f7fb;
}
[data-testid="stMetric"] {
    background-color: white;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD DATA ----------------

@st.cache_data
def load_data(file):
    return pd.read_csv(file)

uploaded_file = st.sidebar.file_uploader(
    "Upload Baby Weight CSV",
    type=["csv"]
)

if uploaded_file is not None:
    df = load_data(uploaded_file)
else:
    try:
        df = pd.read_csv("baby-weights-dataset.csv")
    except FileNotFoundError:
        st.warning("Please upload baby-weights-dataset.csv")
        st.stop()

# ---------------- SIDEBAR ----------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Section",
    [
        "Dashboard Overview",
        "Data Exploration",
        "Missing Values",
        "Outlier Analysis",
        "Birth Weight Analysis",
        "Correlation Analysis",
        "Machine Learning",
        "Prediction"
    ]
)

# ---------------- DATA PREPARATION ----------------

if "ID" in df.columns:
    duplicate_ids = df["ID"].duplicated().sum()
else:
    duplicate_ids = 0

df = df.drop_duplicates(subset=["ID"]).copy() if "ID" in df.columns else df.drop_duplicates().copy()

if "ID" in df.columns:
    df = df.drop(columns=["ID"])

if "BWEIGHT" not in df.columns:
    st.error("BWEIGHT target column is missing!")
    st.stop()

# Categorical variables that may contain numerical codes
categorical_cols = [
    "SEX", "MARITAL", "LOUTCOME",
    "RACEMOM", "RACEDAD", "HISPMOM", "HISPDAD"
]

categorical_cols = [
    c for c in categorical_cols if c in df.columns
]

# ---------------- OVERVIEW ----------------

if page == "Dashboard Overview":

    st.header("📊 Dataset Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Records", f"{len(df):,}")
    c2.metric("Total Features", len(df.columns) - 1)
    c3.metric("Missing Values", int(df.isnull().sum().sum()))
    c4.metric("Duplicate IDs", duplicate_ids)

    st.divider()

    st.subheader("Dataset Preview")

    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Statistical Summary")

    st.dataframe(
        df.describe(include="all").T,
        use_container_width=True
    )

    st.subheader("Dataset Information")

    col1, col2 = st.columns(2)

    with col1:
        st.write("Numerical columns")
        st.write(df.select_dtypes(include=np.number).columns.tolist())

    with col2:
        st.write("Categorical columns")
        st.write(categorical_cols)

# ---------------- DATA EXPLORATION ----------------

elif page == "Data Exploration":

    st.header("🔍 Data Exploration")

    st.subheader("Column Selection")

    selected_column = st.selectbox(
        "Choose a column",
        df.columns
    )

    st.write("Column information")

    st.write(df[selected_column].describe())

    st.subheader("Value Distribution")

    if df[selected_column].nunique() <= 15:
        fig = px.histogram(
            df,
            x=selected_column,
            color=selected_column,
            title=f"Distribution of {selected_column}"
        )
    else:
        fig = px.histogram(
            df,
            x=selected_column,
            title=f"Distribution of {selected_column}"
        )

    st.plotly_chart(fig, use_container_width=True)

# ---------------- MISSING VALUES ----------------

elif page == "Missing Values":

    st.header("🔎 Missing Value Analysis")

    missing = df.isnull().sum()

    missing_df = pd.DataFrame({
        "Column": missing.index,
        "Missing Values": missing.values
    })

    missing_df["Missing Percentage"] = (
        missing_df["Missing Values"] / len(df) * 100
    ).round(2)

    missing_df = missing_df[
        missing_df["Missing Values"] > 0
    ].sort_values("Missing Values", ascending=False)

    if missing_df.empty:
        st.success("No missing values found!")
    else:
        st.dataframe(missing_df, use_container_width=True)

        fig = px.bar(
            missing_df,
            x="Column",
            y="Missing Values",
            title="Missing Values by Column"
        )

        st.plotly_chart(fig, use_container_width=True)

# ---------------- OUTLIER ANALYSIS ----------------

elif page == "Outlier Analysis":

    st.header("📦 Outlier Analysis")

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    selected = st.selectbox(
        "Select numerical column",
        numeric_columns
    )

    Q1 = df[selected].quantile(0.25)
    Q3 = df[selected].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = df[
        (df[selected] < lower) |
        (df[selected] > upper)
    ]

    c1, c2, c3 = st.columns(3)

    c1.metric("Lower Limit", round(lower, 2))
    c2.metric("Upper Limit", round(upper, 2))
    c3.metric("Outliers", len(outliers))

    fig = px.box(
        df,
        y=selected,
        title=f"Boxplot of {selected}"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Outlier Records")

    st.dataframe(outliers, use_container_width=True)

    st.info(
        "Outliers are statistical flags, not necessarily incorrect "
        "observations. Investigate them before removal."
    )

# ---------------- BIRTH WEIGHT ANALYSIS ----------------

elif page == "Birth Weight Analysis":

    st.header("👶 Birth Weight Analysis")

    weight = df["BWEIGHT"].dropna()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Average Weight", f"{weight.mean():.2f} lbs")
    c2.metric("Minimum", f"{weight.min():.2f} lbs")
    c3.metric("Maximum", f"{weight.max():.2f} lbs")
    c4.metric("Median", f"{weight.median():.2f} lbs")

    st.subheader("Birth Weight Distribution")

    fig = px.histogram(
        df,
        x="BWEIGHT",
        nbins=40,
        marginal="box",
        title="Distribution of Baby Birth Weight"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Birth Weight Boxplot")

    fig = px.box(
        df,
        y="BWEIGHT",
        title="Birth Weight Outlier Detection"
    )

    st.plotly_chart(fig, use_container_width=True)

# ---------------- CORRELATION ----------------

elif page == "Correlation Analysis":

    st.header("📈 Correlation Analysis")

    numeric_df = df.select_dtypes(include=np.number)

    corr = numeric_df.corr()

    fig = px.imshow(
        corr,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu_r",
        title="Feature Correlation Heatmap"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Correlation with Birth Weight")

    target_corr = (
        corr["BWEIGHT"]
        .drop("BWEIGHT")
        .sort_values(ascending=False)
    )

    fig = px.bar(
        x=target_corr.values,
        y=target_corr.index,
        orientation="h",
        title="Feature Correlation with Birth Weight"
    )

    st.plotly_chart(fig, use_container_width=True)

# ---------------- MACHINE LEARNING ----------------

elif page == "Machine Learning":

    st.header("🤖 Machine Learning Model Comparison")

    st.write(
        "Compare different regression algorithms "
        "to predict baby birth weight."
    )

    test_size = st.slider(
        "Testing Data Percentage",
        10, 40, 20
    )

    random_state = 42

    X = df.drop(columns=["BWEIGHT"]).copy()
    y = pd.to_numeric(df["BWEIGHT"], errors="coerce")

    valid = y.notna()
    X = X.loc[valid].copy()
    y = y.loc[valid]

    # Convert categorical variables to strings
    for col in categorical_cols:
        if col in X.columns:
            X[col] = X[col].astype("string")

    cat_features = categorical_cols.copy()

    num_features = [
        c for c in X.columns if c not in cat_features
    ]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size / 100,
        random_state=random_state
    )

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, num_features),
        ("cat", categorical_transformer, cat_features)
    ])

    models = {
        "Linear Regression": LinearRegression(),

        "Ridge Regression": Ridge(alpha=1.0),

        "Random Forest": RandomForestRegressor(
            n_estimators=150,
            random_state=42,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100,
            random_state=42
        )
    }

    if st.button("🚀 Train All Models"):

        results = []
        trained_models = {}

        progress = st.progress(0)

        for i, (name, model) in enumerate(models.items()):

            pipeline = Pipeline([
                ("preprocessing", preprocessor),
                ("model", model)
            ])

            pipeline.fit(X_train, y_train)

            predictions = pipeline.predict(X_test)

            r2 = r2_score(y_test, predictions)
            mae = mean_absolute_error(y_test, predictions)
            rmse = np.sqrt(
                mean_squared_error(y_test, predictions)
            )

            results.append({
                "Model": name,
                "R2 Score": r2,
                "MAE": mae,
                "RMSE": rmse
            })

            trained_models[name] = pipeline

            progress.progress((i + 1) / len(models))

        results_df = pd.DataFrame(results)

        st.session_state["results"] = results_df
        st.session_state["models"] = trained_models
        st.session_state["best_model"] = trained_models[
            results_df.sort_values("RMSE").iloc[0]["Model"]
        ]
        st.session_state["feature_columns"] = X.columns.tolist()

        st.success("All models trained successfully!")

    if "results" in st.session_state:

        results_df = st.session_state["results"]

        st.subheader("Model Performance")

        st.dataframe(
            results_df.sort_values("RMSE"),
            use_container_width=True
        )

        best = results_df.loc[
            results_df["RMSE"].idxmin()
        ]

        st.success(
            f"Best model based on RMSE: {best['Model']}"
        )

        fig = px.bar(
            results_df,
            x="Model",
            y="R2 Score",
            title="Model R2 Comparison",
            text_auto=".3f"
        )

        st.plotly_chart(fig, use_container_width=True)

        fig = px.bar(
            results_df,
            x="Model",
            y="RMSE",
            title="Model RMSE Comparison",
            text_auto=".2f"
        )

        st.plotly_chart(fig, use_container_width=True)

# ---------------- PREDICTION ----------------

elif page == "Prediction":

    st.header("🔮 Predict Baby Birth Weight")

    if "best_model" not in st.session_state:

        st.warning(
            "First go to Machine Learning and train the models."
        )

    else:

        model = st.session_state["best_model"]
        features = st.session_state["feature_columns"]

        st.write("Enter pregnancy and parent information.")

        input_data = {}

        for col in features:

            if col in categorical_cols:

                choices = (
                    df[col]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                choices = sorted(choices)

                if choices:
                    input_data[col] = st.selectbox(
                        col,
                        choices,
                        key=f"prediction_{col}"
                    )
                else:
                    input_data[col] = ""

            else:

                median_value = pd.to_numeric(
                    df[col], errors="coerce"
                ).median()

                input_data[col] = st.number_input(
                    col,
                    value=float(
                        median_value if pd.notna(median_value) else 0
                    ),
                    key=f"prediction_{col}"
                )

        if st.button("Predict Birth Weight"):

            input_df = pd.DataFrame(
                [input_data],
                columns=features
            )

            prediction = model.predict(input_df)[0]

            st.success(
                f"Predicted Birth Weight: {prediction:.2f} lbs"
            )

            st.info(
                f"Approximately {prediction * 0.453592:.2f} kg"
            )

# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "Baby Birth Weight Prediction | Healthcare Data Science Project"
)
