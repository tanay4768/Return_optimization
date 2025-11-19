import streamlit as st
from naive_bayes import predict_accept_return

st.title("Return Manager Dashboard")

# Define inputs (same keys as expected by predict_accept_return)
item_category = st.selectbox("Item Category", ['Sports', 'Toys', 'Appliances', 'Apparel', 'Furniture',
       'Electronics', 'Groceries', 'Books'])
return_reason = st.selectbox("Return Reason", ['ChangedMind', 'NoReason', 'Expired', 'FunctionalIssue',
       'NotAsDescribed', 'WrongSize', 'Damaged', 'QualityIssue'])
used = st.selectbox("Used", ["Yes", "No"])
original_packaging = st.selectbox("Original Packaging", ["Yes", "No"])
days_since_purchase = st.number_input("Days Since Purchase", min_value=0, max_value=365, value=10)
original_price = st.number_input("Original Price", min_value=0.0, value=10000.0)
previous_returns = st.number_input("Previous Returns", min_value=0, value=0)

input_features = {
    'ItemCategory': item_category,
    'ReturnReason': return_reason,
    'Used': used,
    'OriginalPackaging': original_packaging,
    'DaysSincePurchase': days_since_purchase,
    'OriginalPrice': original_price,
    'PreviousReturns': previous_returns
}

if st.button("Predict AcceptReturn"):
    result = predict_accept_return(input_features)
    st.json(result)
    prediction = max(result, key=result.get)
    st.success(f"Predicted decision: {prediction}")
