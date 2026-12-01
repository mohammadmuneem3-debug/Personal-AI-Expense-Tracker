import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
from pathlib import Path
from datetime import date

st.set_page_config(
    page_title="AI Expense Tracker",
    page_icon="💰",
    layout="wide"
)

MODEL_PATH = Path("models/expense_category_model.pkl")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not MODEL_PATH.exists():
    st.error("Model file not found. Please put it inside the models folder.")
    st.stop()

try:
    package = load_model()
    model = package["model"]
    preprocessor = package["preprocessor"]
    feature_columns = package["feature_columns"]
    categories = package["categories"]
except Exception as e:
    st.error(f"Could not load model: {e}")
    st.stop()

st.markdown("""
<style>
.stApp { background-color: #0b1020; color: #f8fafc; }
[data-testid="stSidebar"] { background-color: #111a30; }
h1, h2, h3 { color: #ffffff; }
div[data-testid="stMetric"] {
    background: #17233d;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #293957;
}
.stButton button {
    background: #6d5dfc;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
}
</style>
""", unsafe_allow_html=True)

if "transactions" not in st.session_state:
    st.session_state.transactions = pd.DataFrame(columns=[
        "Date", "Description", "Amount", "PaymentMethod",
        "Location", "AccountType", "MerchantType",
        "TimeOfDay", "MonthNumber", "IsWeekend", "Category"
    ])

st.sidebar.title("💰 Expense AI")
page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Predict Expense", "Transaction History", "Analytics", "About Model"]
)

st.sidebar.markdown("---")
st.sidebar.caption("Personal AI Expense Tracker")
st.sidebar.caption("Powered by Machine Learning")

df = st.session_state.transactions.copy()
df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")

if page == "Dashboard":
    st.title("💰 Personal AI Expense Tracker")
    st.write("Your intelligent assistant for understanding and managing expenses.")

    total = df["Amount"].sum() if not df.empty else 0
    count = len(df)
    average = total / count if count else 0
    top_category = (
        df.groupby("Category")["Amount"].sum().idxmax()
        if not df.empty else "No data"
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Expenses", f"₹{total:,.2f}")
    c2.metric("Transactions", count)
    c3.metric("Average Expense", f"₹{average:,.2f}")
    c4.metric("Top Category", top_category)

    st.subheader("Recent Transactions")
    if df.empty:
        st.info("No transactions yet. Go to Predict Expense to add your first transaction.")
    else:
        st.dataframe(
            df[["Date", "Description", "Amount", "Category"]].tail(10),
            use_container_width=True,
            hide_index=True
        )

    if not df.empty:
        st.subheader("Expense Distribution")
        category_data = df.groupby("Category", as_index=False)["Amount"].sum()
        fig = px.pie(
            category_data,
            names="Category",
            values="Amount",
            hole=0.55,
            template="plotly_dark"
        )
        st.plotly_chart(fig, use_container_width=True)

elif page == "Predict Expense":
    st.title("🤖 AI Expense Prediction")
    st.write("Enter transaction details and let the trained machine learning model predict the expense category.")

    with st.form("expense_form"):
        col1, col2 = st.columns(2)

        with col1:
            description = st.text_input("Transaction Description", placeholder="e.g. Grocery shopping")
            amount = st.number_input("Amount (₹)", min_value=0.01, value=100.0, step=10.0)
            payment = st.selectbox("Payment Method", ["UPI", "Cash", "Credit Card", "Debit Card", "Net Banking"])
            location = st.selectbox("Location", ["Online", "Local", "Mall", "Restaurant", "Other"])
            account = st.selectbox("Account Type", ["Savings", "Current", "Credit"])

        with col2:
            merchant = st.selectbox("Merchant Type", ["Retail", "Grocery", "Restaurant", "Transport", "Online", "Other"])
            time_of_day = st.selectbox("Time of Day", ["Morning", "Afternoon", "Evening", "Night"])
            transaction_date = st.date_input("Transaction Date", value=date.today())

        submitted = st.form_submit_button("Predict Expense Category", use_container_width=True)

    if submitted:
        if not description.strip():
            st.warning("Please enter a transaction description.")
        else:
            month_number = transaction_date.month
            is_weekend = int(transaction_date.weekday() >= 5)

            input_data = pd.DataFrame([{
                "Description": description,
                "Amount": amount,
                "PaymentMethod": payment,
                "Location": location,
                "AccountType": account,
                "MerchantType": merchant,
                "TimeOfDay": time_of_day,
                "MonthNumber": month_number,
                "IsWeekend": is_weekend
            }])

            try:
                input_data = input_data[feature_columns]
                transformed = preprocessor.transform(input_data)
                prediction = model.predict(transformed)[0]

                confidence = None
                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(transformed)[0]
                    confidence = float(max(probabilities) * 100)

                st.success(f"Predicted Category: {prediction}")
                if confidence is not None:
                    st.metric("Model Confidence", f"{confidence:.2f}%")

                if st.button("Save Transaction"):
                    new_transaction = {
                        "Date": transaction_date.isoformat(),
                        "Description": description,
                        "Amount": amount,
                        "PaymentMethod": payment,
                        "Location": location,
                        "AccountType": account,
                        "MerchantType": merchant,
                        "TimeOfDay": time_of_day,
                        "MonthNumber": month_number,
                        "IsWeekend": is_weekend,
                        "Category": prediction
                    }

                    st.session_state.transactions = pd.concat(
                        [st.session_state.transactions, pd.DataFrame([new_transaction])],
                        ignore_index=True
                    )
                    st.success("Transaction saved to this session's history.")

            except Exception as e:
                st.error(f"Prediction failed: {e}")
                st.info("Check that the input options match the categories used when training your model.")

elif page == "Transaction History":
    st.title("📋 Transaction History")
    if df.empty:
        st.info("No saved transactions yet.")
    else:
        st.dataframe(df, use_container_width=True, hide_index=True)
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Transaction History (CSV)",
            data=csv,
            file_name="expense_transactions.csv",
            mime="text/csv"
        )
        if st.button("Clear Transaction History"):
            st.session_state.transactions = st.session_state.transactions.iloc[0:0]
            st.rerun()

elif page == "Analytics":
    st.title("📊 Expense Analytics")
    if df.empty:
        st.info("Add transactions to see your analytics.")
    else:
        category_data = df.groupby("Category", as_index=False)["Amount"].sum()
        fig1 = px.bar(
            category_data,
            x="Category",
            y="Amount",
            color="Category",
            title="Expenses by Category",
            template="plotly_dark"
        )
        st.plotly_chart(fig1, use_container_width=True)

        df["Date"] = pd.to_datetime(df["Date"])
        daily = df.groupby("Date", as_index=False)["Amount"].sum()
        fig2 = px.line(
            daily,
            x="Date",
            y="Amount",
            markers=True,
            title="Expense Trend",
            template="plotly_dark"
        )
        st.plotly_chart(fig2, use_container_width=True)

elif page == "About Model":
    st.title("🧠 About the Machine Learning Model")
    st.write("This application uses your trained Logistic Regression model to classify transaction expenses.")

    st.metric("Algorithm", type(model).__name__)
    st.metric("Number of Categories", len(categories))
    st.metric("Number of Input Features", len(feature_columns))

    st.subheader("Expense Categories")
    st.write(", ".join(categories))

    st.subheader("Input Features")
    st.write(", ".join(feature_columns))

    st.info("The model predicts one of the trained expense categories from the transaction details.")
    st.caption("Transaction history is stored in the current Streamlit session. It is not a permanent database.")
