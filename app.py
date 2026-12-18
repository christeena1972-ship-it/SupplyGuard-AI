"""SupplyGuard AI — local decision support demonstration."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import plotly.express as px

BASE = Path(__file__).resolve().parent
OUT, MODELS = BASE / "outputs", BASE / "models"
TARGET = "Late_delivery_risk"
DATE = "order date (DateOrders)"
st.set_page_config(page_title="SupplyGuard AI", page_icon="📦", layout="wide")

st.markdown("""<style>
.block-container {max-width: 1240px; padding-top: 2.2rem;}
[data-testid="stMetric"] {background-color: #f0f6f5; border: 1px solid #cbdedb; padding: 14px; border-radius: 10px;}
[data-testid="stMetric"] label, [data-testid="stMetricValue"] {color:#143a36;}
</style>""",unsafe_allow_html=True)

@st.cache_resource
def load_model():
    with open(MODELS/"metadata.json",encoding="utf-8") as f:
        metadata=json.load(f)
    return joblib.load(MODELS/"best_model.joblib"),metadata

@st.cache_data
def read_table(filename):
    return pd.read_csv(OUT/filename)

try:
    model,meta=load_model()
    df=read_table("processed_orders.csv")
except (FileNotFoundError, ModuleNotFoundError) as exc:
    st.error("Run all notebook cells first, using the same Python environment as Streamlit. Model and analytical outputs must be present.")
    st.code("python -m streamlit run app.py")
    st.stop()
st.sidebar.title("SupplyGuard AI")
st.sidebar.caption("Supply chain risk decision support")
page=st.sidebar.radio("Navigate",["Executive dashboard","Order risk prediction","Explainable AI","Business cost analysis","Model evaluation","About"])
st.sidebar.divider()
st.sidebar.write("Selected ML model")
st.sidebar.success(meta["best_model"])
st.sidebar.caption("M516 • Historical research prototype")

def chart(fig):
    fig.update_layout(template="plotly_white",margin=dict(l=10,r=10,t=50,b=20),font=dict(size=13),showlegend=False)
    st.plotly_chart(fig,use_container_width=True)

def percent_summary(sub,column):
    temp=sub.groupby(column)[TARGET].agg(["size","mean"]).reset_index()
    temp.columns=[column,"Orders","Risk rate"]
    temp["Risk rate"]*=100
    return temp

if page=="Executive dashboard":
    st.title("Supply chain risk overview")
    st.caption("Historical order-level analysis. Filters apply to all displayed charts and metrics.")
    markets=st.multiselect("Markets",sorted(df["Market"].dropna().unique()),default=sorted(df["Market"].dropna().unique()))
    filtered=df[df["Market"].isin(markets)].copy()
    if filtered.empty:
        st.warning("Select at least one market.")
        st.stop()
    a,b,c,d=st.columns(4)
    a.metric("Orders",f"{len(filtered):,}")
    b.metric("Late-risk orders",f"{int(filtered[TARGET].sum()):,}")
    c.metric("Historical risk rate",f"{filtered[TARGET].mean():.1%}")
    d.metric("Markets",filtered["Market"].nunique())
    a,b=st.columns(2)
    with a:
        q=percent_summary(filtered,"Shipping Mode")
        chart(px.bar(q.sort_values("Risk rate"),x="Risk rate",y="Shipping Mode",orientation="h",text_auto=".1f",hover_data=["Orders"],title="Risk by shipping mode",color_discrete_sequence=["#287D8E"]))
    with b:
        q=percent_summary(filtered,"Market")
        chart(px.bar(q.sort_values("Risk rate"),x="Risk rate",y="Market",orientation="h",text_auto=".1f",hover_data=["Orders"],title="Risk by market",color_discrete_sequence=["#E76F51"]))
    filtered["Month"]=pd.to_datetime(filtered[DATE]).dt.to_period("M").astype(str)
    q=percent_summary(filtered,"Month")
    chart(px.line(q,x="Month",y="Risk rate",markers=True,title="Monthly historical risk",color_discrete_sequence=["#264653"]))
    st.caption("Rates describe the recorded historical outcome, not confirmed final-mile delivery.")

elif page=="Order risk prediction":
    st.title("Order risk prediction")
    st.write("Enter order-time features to estimate recorded late-risk probability. The intervention threshold was selected on validation data under fixed cost assumptions.")
    values={}
    c1,c2,c3=st.columns(3)
    with c1:
        values["Market"]=st.selectbox("Market",meta["categories"]["Market"])
        market=df[df["Market"]==values["Market"]]
        regions=sorted(set(market["Order Region"].dropna())&set(meta["categories"]["Order Region"])) or meta["categories"]["Order Region"]
        values["Order Region"]=st.selectbox("Order region",regions)
        region=market[market["Order Region"]==values["Order Region"]]
        countries=sorted(set(region["Order Country"].dropna())&set(meta["categories"]["Order Country"])) or meta["categories"]["Order Country"]
        values["Order Country"]=st.selectbox("Order country",countries)
    with c2:
        values["Shipping Mode"]=st.selectbox("Shipping mode",meta["categories"]["Shipping Mode"])
        default_sched=int(df.loc[df["Shipping Mode"]==values["Shipping Mode"],"Days for shipment (scheduled)"].median())
        values["Days for shipment (scheduled)"]=st.number_input("Scheduled shipment days",min_value=0,max_value=30,value=default_sched,key=f"sched_{values['Shipping Mode']}")
        values["Type"]=st.selectbox("Transaction type",meta["categories"]["Type"])
    with c3:
        values["Category Name"]=st.selectbox("First item category",meta["categories"]["Category Name"])
        values["Customer Segment"]=st.selectbox("Customer segment",meta["categories"]["Customer Segment"])
        values["Order_Line_Count"]=st.number_input("Number of order lines",min_value=1,value=max(1,int(meta["numeric_defaults"]["Order_Line_Count"])),step=1)
    c1,c2,c3=st.columns(3)
    with c1:
        values["Order Item Quantity"]=st.number_input("Total item quantity",min_value=values["Order_Line_Count"],value=max(values["Order_Line_Count"],int(meta["numeric_defaults"]["Order Item Quantity"])),step=1)
        values["Order Item Product Price"]=st.number_input("Mean item price (dataset currency)",min_value=0.0,value=float(meta["numeric_defaults"]["Order Item Product Price"]))
    with c2:
        values["Order Item Discount Rate"]=st.slider("Mean discount rate",0.,1.,float(np.clip(meta["numeric_defaults"]["Order Item Discount Rate"],0,1)),step=.01)
        values["Order_Month"]=st.slider("Order month",1,12,int(meta["numeric_defaults"]["Order_Month"]))
    with c3:
        values["Order_DayOfWeek"]=st.slider("Weekday (Monday = 0)",0,6,int(meta["numeric_defaults"]["Order_DayOfWeek"]))
        values["Order_Hour"]=st.slider("Order hour",0,23,int(meta["numeric_defaults"]["Order_Hour"]))
    if st.button("Estimate shipment risk",type="primary"):
        inp=pd.DataFrame([values])[meta["features"]]
        p=float(model.predict_proba(inp)[0,1])
        threshold=meta["threshold"]
        net=p*meta["delay_cost"]*meta["effectiveness"]-meta["intervention_cost"]
        a,b,c=st.columns(3)
        a.metric("Estimated late-risk probability",f"{p:.1%}")
        b.metric("Policy threshold",f"{threshold:.0%}" if threshold<=1 else "No intervention")
        c.metric("Hypothetical net benefit",f"€{net:,.2f}")
        if p>=threshold:
            st.warning("Flag for manager review under the validation-selected policy.")
        else:
            st.success("Routine monitoring under the validation-selected policy.")
        st.progress(float(np.clip(p,0,1)))
        st.caption("Probability estimates are not explicitly calibrated. Expected benefit uses assumed costs and effectiveness, not measured savings. The optimized policy and theoretical individual benefit can disagree.")
        if (MODELS/"shap_background.joblib").exists():
            try:
                import shap
                pre=model.named_steps["preprocessor"]
                clf=model.named_steps["classifier"]
                transformed=pre.transform(inp)
                if meta["best_model"]=="Logistic Regression":
                    explainer=shap.LinearExplainer(clf,joblib.load(MODELS/"shap_background.joblib"))
                else:
                    explainer=shap.TreeExplainer(clf)
                vals=explainer(transformed).values
                if vals.ndim==3: vals=vals[:,:,1]
                local=pd.DataFrame({"Feature":pre.get_feature_names_out(),"Contribution":vals[0]})
                local["Magnitude"]=local["Contribution"].abs()
                local=local.nlargest(10,"Magnitude").sort_values("Contribution")
                chart(px.bar(local,x="Contribution",y="Feature",orientation="h",color="Contribution",color_continuous_scale="RdBu",title="Local SHAP model contributions"))
                st.caption("SHAP contributions are model-output units and describe associations, not causal effects.")
            except Exception as exc:
                st.info("Local SHAP explanation unavailable; see the global explainability page.")
        else:
            st.info("SHAP artifacts unavailable. See permutation importance in Explainable AI.")

elif page=="Explainable AI":
    st.title("Why the model predicts risk")
    st.write("Interpret model associations rather than causal effects. Related features may share predictive importance.")
    importance=read_table("permutation_importance.csv")
    chart(px.bar(importance.sort_values("Mean_AUC_drop"),x="Mean_AUC_drop",y="Feature",orientation="h",error_x="Std",title="Original-feature permutation importance",color_discrete_sequence=["#287D8E"]))
    if (OUT/"shap_importance.csv").exists():
        shap_df=read_table("shap_importance.csv").head(15)
        chart(px.bar(shap_df.sort_values("Mean_Absolute_SHAP"),x="Mean_Absolute_SHAP",y="Feature",orientation="h",title="Global SHAP contributions",color_discrete_sequence=["#E76F51"]))
    else:
        st.warning("SHAP results were not generated. The permutation analysis remains available.")
    st.caption(meta["shap_status"])

elif page=="Business cost analysis":
    st.title("Decision cost and scenario analysis")
    st.caption("All costs and intervention effectiveness are hypothetical. Historical labels are used only to simulate policies.")
    costs=read_table("business_cost_comparison.csv")
    chart(px.bar(costs,x="Strategy",y="Estimated_Cost",text_auto=".2s",color_discrete_sequence=["#287D8E"],title="Test-set simulated costs (€)"))
    st.dataframe(costs,use_container_width=True,hide_index=True)
    thresholds=read_table("threshold_analysis.csv")
    fig=px.line(thresholds,x="Threshold",y="Estimated_Cost",title="Validation threshold search")
    fig.add_vline(x=meta["threshold"],line_dash="dash",line_color="#E76F51")
    chart(fig)
    st.subheader("Explore a hypothetical intervention")
    a,b=st.columns(2)
    with a:
        risk=st.slider("Estimated late-risk probability (%)",0,100,70)/100
        loss=st.number_input("Loss per late order (€)",min_value=0.,value=150.)
    with b:
        cost=st.number_input("Intervention cost (€)",min_value=0.,value=25.)
        efficacy=st.slider("Assumed intervention effectiveness (%)",0,100,50)/100
    net=risk*loss*efficacy-cost
    a,b=st.columns(2)
    a.metric("Expected delay loss",f"€{risk*loss:,.2f}")
    b.metric("Expected net benefit",f"€{net:,.2f}")
    if net>0:
        st.success("Intervention review may be economically beneficial under these assumptions.")
    else:
        st.info("Routine monitoring may be more economical under these assumptions.")
    st.subheader("Fixed-policy sensitivity analysis")
    st.dataframe(read_table("sensitivity_analysis.csv").round(2),use_container_width=True,hide_index=True)

elif page=="Model evaluation":
    st.title("Model evaluation")
    st.caption("Models selected using validation ROC-AUC. Test set held out for evaluation.")
    results=read_table("model_comparison.csv")
    st.dataframe(results.round(4),use_container_width=True,hide_index=True)
    metrics=st.multiselect("Comparison metrics",["Accuracy","Precision","Recall","F1","ROC_AUC","Average_Precision","Brier_Score"],default=["F1","ROC_AUC","Average_Precision"])
    if metrics:
        melted=results.melt(id_vars="Model",value_vars=metrics,var_name="Metric",value_name="Score")
        fig=px.bar(melted,x="Model",y="Score",color="Metric",barmode="group",title="Test performance")
        st.plotly_chart(fig,use_container_width=True)
    a,b=st.columns(2)
    with a: st.image(str(OUT/"08_roc_comparison.png"),caption="ROC comparison")
    with b: st.image(str(OUT/"11_confusion_matrix.png"),caption="Selected cost-sensitive policy")
    st.image(str(OUT/"10_calibration.png"),caption="Probability reliability")
    st.subheader("Validation feature ablation")
    st.dataframe(read_table("ablation.csv").round(4),use_container_width=True,hide_index=True)
    st.caption("Brier score measures probability error; lower is better. If complex models barely beat the shipping-mode baseline, report that honestly.")

else:
    st.title("About SupplyGuard AI")
    st.markdown("""
### Purpose
A master's-level proof-of-concept for identifying recorded shipment-delay risk and supporting cost-sensitive review.

### Method
Order-level aggregation; leakage-aware feature whitelist; chronological train, validation and test split with time gaps; shipping-mode baseline; logistic regression, random forest, gradient boosting; global feature importance; validation-based threshold search and scenario analysis.

### Limitations
Historical data may not generalize to current operations. Cancelled shipments are included as non-late labels. First-item categorization simplifies multi-product orders. Some inputs require confirmation that they are known before dispatch. No independent arrival timestamps, intervention trial, measured costs or explicit probability calibration are available. The tool should not make autonomous allocation decisions.

### Source
[DataCo SMART Supply Chain for Big Data Analysis, Mendeley Data V5 (2019)](https://data.mendeley.com/datasets/8gx2fvg2k6/5)

Academic project • M516 Business Project in Big Data & AI
""")
