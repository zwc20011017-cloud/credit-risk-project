"""
Credit Default Risk Predictor – Streamlit app
Run:  streamlit run app.py
(Run `python train_model.py` first to create model/credit_model.joblib)
"""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import credit_utils as cu  # needed so joblib can unpickle the feature function

BASE = Path(__file__).parent
st.set_page_config(page_title="Credit Default Risk Predictor", page_icon="💳", layout="wide")


def chart_area():
    """Center charts at 60% of the available width, preserving their aspect ratio."""
    return st.columns([2, 6, 2], gap=None)[1]


@st.cache_resource
def load_model():
    return joblib.load(BASE / "model" / "credit_model.joblib")


@st.cache_data
def load_meta():
    with open(BASE / "model" / "metrics.json") as f:
        meta = json.load(f)
    comp = pd.read_csv(BASE / "model" / "model_comparison.csv")
    return meta, comp


@st.cache_data
def load_data_summary():
    # Aggregate statistics only; the public app does not need borrower-level data.
    with open(BASE / "model" / "data_summary.json") as f:
        return json.load(f)


try:
    model = load_model()
    meta, comp = load_meta()
except FileNotFoundError:
    st.error("Model files not found. Run `python train_model.py` first.")
    st.stop()

st.title("💳 Credit Default Risk Predictor")
st.caption(f"Model: **{meta['best_model']}** · hold-out ROC-AUC "
           f"**{meta['best_metrics']['ROC-AUC']:.3f}** · trained on {meta['train_rows']:,} records")

tab_pred, tab_perf, tab_eda = st.tabs(["🔮 Predict", "📊 Model performance", "🔍 Data insights"])

# Shared definitions keep both explanation pages consistent.
ORIGINAL_FEATURES = [
    ("rev_util", "Revolving credit utilisation: outstanding revolving balances divided by credit limits.", "Ratio: 0.40 = 40%; 1.00 = 100%", "Retained"),
    ("age", "Age of the borrower.", "Years", "Retained"),
    ("late_30_59", "Historical number of times a payment was 30–59 days past due, but not worse.", "Count", "Retained"),
    ("debt_ratio", "Monthly debt obligations divided by monthly income; a measure of debt burden.", "Ratio: 0.35 = 35%", "Retained"),
    ("monthly_inc", "Reported monthly income of the borrower.", "US dollars per month", "Retained"),
    ("open_credit", "Number of open revolving credit lines and installment loans.", "Count of accounts / loans", "Retained"),
    ("late_90", "Historical number of times a payment was at least 90 days past due.", "Count", "Retained"),
    ("real_estate", "Number of real-estate loans or credit lines, including mortgages and home-equity lines.", "Count", "Excluded from the final model"),
    ("late_60_89", "Historical number of times a payment was 60–89 days past due, but not worse.", "Count", "Retained"),
    ("dependents", "Number of people supported by the borrower, excluding the borrower.", "Count of dependents", "Retained"),
]

ENGINEERED_FEATURES = [
    ("total_late", "late_30_59 + late_60_89 + late_90, after processing", "Summarises historical delinquency across the three severity categories; not a verified count of distinct events."),
    ("income_per_person", "Processed monthly_inc ÷ (dependents + 1)", "Income adjusted for the number of people supported. Example: 6,000 USD ÷ (2 + 1) = 2,000 USD. This is a proxy, not verified household per-capita income."),
    ("income_missing", "1 if reported monthly_inc ≤ 0; otherwise 0", "Flags zero / non-positive reported income. A value of 1 does not by itself establish that the original cell was blank."),
    ("late_code_flag", "1 if any original late-payment count equals 96 or 98; otherwise 0", "Preserves the presence of a suspected special code when that count is set to 0. Treating 96/98 as special codes is a project modeling assumption."),
]

# ------------------------------------------------------------------ PREDICT TAB
with tab_pred:
    st.subheader("Enter the applicant's details")
    left, right = st.columns([1.1, 1])

    with left:
        c1, c2 = st.columns(2)
        age = c1.number_input("Age (years)", 18, 100, 40)
        income = c2.number_input("Monthly income ($)", 0, 250000, 5000, step=250,
                                 help="Enter 0 if unknown / unemployed")
        dependents = c1.number_input("Number of dependents", 0, 15, 0)
        open_credit = c2.number_input("Open credit lines & loans", 0, 60, 8)
        real_estate = c1.number_input("Real-estate loans / lines", 0, 30, 1)
        rev_util = c2.slider("Revolving credit utilisation (balance ÷ limit)", 0.0, 2.0, 0.40, 0.01,
                             help="1.0 = fully maxed out cards; >1 means over the limit")
        debt_ratio = st.slider("Debt-to-income ratio (monthly debt payments ÷ income)", 0.0, 5.0, 0.35, 0.01)

        st.markdown("**Payment history (last 2 years)**")
        p1, p2, p3 = st.columns(3)
        late_30 = p1.number_input("Times 30–59 days late", 0, 20, 0)
        late_60 = p2.number_input("Times 60–89 days late", 0, 20, 0)
        late_90 = p3.number_input("Times 90+ days late", 0, 20, 0)

        threshold = st.slider("Decision threshold (flag as 'at risk' when probability ≥)", 0.10, 0.90, 0.50, 0.05,
                              help="Lower = catch more defaulters but more false alarms. "
                                   "The dataset is 50/50 balanced, so 0.50 is the natural default.")
        go = st.button("Predict risk", type="primary", use_container_width=True)

    with right:
        if go:
            row = pd.DataFrame([{
                "rev_util": rev_util, "age": age, "late_30_59": late_30, "debt_ratio": debt_ratio,
                "monthly_inc": income, "open_credit": open_credit, "late_90": late_90,
                "real_estate": real_estate, "late_60_89": late_60, "dependents": dependents,
            }])[cu.RAW_FEATURES]
            prob = float(model.predict_proba(row)[0, 1])
            at_risk = prob >= threshold

            if prob >= 0.75:
                band, colour = "VERY HIGH", "#c1121f"
            elif prob >= 0.55:
                band, colour = "HIGH", "#e76f51"
            elif prob >= 0.35:
                band, colour = "MODERATE", "#f4a261"
            else:
                band, colour = "LOW", "#2a9d8f"

            st.subheader("Result")
            if at_risk:
                st.error("⚠️ **AT RISK of credit default**")
            else:
                st.success("✅ **NOT at risk of default**")
            m1, m2 = st.columns(2)
            m1.metric("Default probability", f"{prob:.1%}")
            m2.metric("Risk band", band)
            st.progress(min(max(prob, 0.0), 1.0))

            # Gauge-style bar
            fig, ax = plt.subplots(figsize=(6, 1.1))
            ax.barh([0], [1], color="#e9ecef")
            ax.barh([0], [prob], color=colour)
            ax.axvline(threshold, color="black", ls="--", lw=1.5)
            ax.set_xlim(0, 1)
            ax.set_yticks([])
            ax.set_xlabel("Predicted default probability (dashed line = threshold)")
            with chart_area():
                st.pyplot(fig, width="stretch")

            # Plain-language risk factors
            st.markdown("**Key factors in this profile**")
            notes = []
            if rev_util > 0.9:
                notes.append("🔺 Credit cards are close to / over their limit.")
            elif rev_util < 0.3:
                notes.append("🔻 Low credit utilisation (good sign).")
            if late_30 + late_60 + late_90 > 0:
                notes.append(f"🔺 {late_30 + late_60 + late_90} late payment(s) on record"
                             + (" including 90+ days late (strongest warning sign)." if late_90 else "."))
            else:
                notes.append("🔻 No late payments on record (good sign).")
            if age < 30:
                notes.append("🔺 Younger borrowers default more often in this dataset.")
            elif age >= 60:
                notes.append("🔻 Older borrowers default less often in this dataset.")
            if income == 0:
                notes.append("🔺 No income reported; debt-ratio is treated as unknown.")
            if debt_ratio > 1:
                notes.append("🔺 Debt payments exceed income.")
            for n in notes:
                st.write(n)

            st.caption("⚠️ Decision-support only. The training data is a balanced benchmark sample "
                       "(50% defaulters), so absolute probabilities read higher than real-world default "
                       "rates (~7%). Use the result for ranking/relative risk, not as a final lending decision.")
        else:
            st.info("Fill in the form and click **Predict risk**.")

# ------------------------------------------------------------------ PERFORMANCE TAB
with tab_perf:
    st.subheader("Evaluation overview")
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Training records", f"{meta['train_rows']:,}")
    p2.metric("Hold-out records", f"{meta['test_rows']:,}")
    p3.metric("Gradient Boosting ROC-AUC", f"{meta['best_metrics']['ROC-AUC']:.4f}")
    p4.metric("Gradient Boosting accuracy", f"{meta['best_metrics']['Accuracy']:.1%}")
    st.info("**What is predicted?** `dlq_2yrs`: **0 = no serious delinquency**; "
            "**1 = serious delinquency (90+ days past due) within the next two years**. "
            "'Default' in the figures is shorthand for this outcome, not necessarily bankruptcy. "
            "For classification results below, a predicted probability **≥ 0.50 is labelled 1**; "
            "a probability **< 0.50 is labelled 0**.")

    with st.expander("How the evaluation was performed"):
        st.write(f"The {meta['clean_rows']:,} retained records were split into "
                 f"**{meta['train_rows']:,} training records (80%)** and "
                 f"**{meta['test_rows']:,} hold-out records (20%)**, preserving the class proportions "
                 "with a stratified split (random seed 42). Five-fold stratified cross-validation "
                 "runs inside the training portion: each round fits on four folds and evaluates on the remaining fold.")
        st.write("The comparison contains **seven classifier types plus two tuned configurations**. "
                 "For tuned rows, CV AUC is the best setting's score from the parameter search; "
                 "it is not a separate nested cross-validation estimate. All hold-out classification "
                 "metrics use a threshold of 0.50; ROC-AUC uses the continuous risk scores.")
        st.write("The saved workflow ranked the models by hold-out ROC-AUC, so this hold-out "
                 "comparison influenced model selection. These are internal benchmark results; "
                 "a new untouched sample would provide independent confirmation. Small differences "
                 "between models do not establish a statistically reliable advantage.")
        st.caption("The benchmark is approximately 50/50 balanced. Its precision, accuracy and "
                   "predicted probabilities should not be assumed to transfer unchanged to a lending "
                   "population with a different event rate. No external Freddie Mac validation is shown here.")

    st.subheader("Metric definitions")
    st.caption("Rows define the measures used in the table and figures. Except for the CV statistics, "
               "the reported results use the hold-out records. A metric is an evaluation measure; "
               "a feature is an input such as income or payment history.")
    metric_definitions = [
        ("ROC-AUC", "Area under the ROC curve: how well the scores rank event records above non-event records across thresholds.", "0.50 = no ranking ability; 1.00 = perfect ranking on this sample. AUC 0.859 is not 85.9% classification accuracy."),
        ("CV AUC (mean)", "Average ROC-AUC over the five validation folds within the training portion.", "Higher is better for ranking on these folds. It is the same AUC measure, evaluated with a different sampling procedure."),
        ("CV AUC (std)", "Standard deviation of the five fold AUC scores.", "A smaller value means less variation across these folds. It is not a confidence interval or a guarantee of future stability."),
        ("Accuracy", "Correct predictions, for both classes, divided by all evaluated records.", "At threshold 0.50, 0.777 means about 77.7% of these records were classified correctly."),
        ("Precision", "Actual event records divided by all records flagged as class 1.", "Of the records flagged as high risk, how many actually had the event? Higher means fewer false alarms among flagged records."),
        ("Recall / sensitivity", "Event records correctly flagged divided by all actual event records.", "Of the records that had serious delinquency, how many did the model catch? Higher means fewer missed events."),
        ("F1", "Harmonic mean of precision and recall: 2 × precision × recall ÷ (precision + recall).", "Balances these two measures equally. It does not use true negatives or the financial cost of mistakes."),
        ("Decision threshold", "Cut-off used to turn a predicted event probability into class 0 or class 1.", "At 0.50, a score of 0.60 is flagged and 0.40 is not. Changing the cut-off changes classification metrics, not the ROC-AUC of the same scores."),
    ]
    st.table(pd.DataFrame(metric_definitions, columns=["Metric / term", "Definition", "How to interpret it"]))

    st.subheader("Model comparison (hold-out test set)")
    st.caption("Rows = model configurations. Columns = the metrics defined above. "
               "CV columns summarise training-fold validation; the other metrics use the hold-out portion. "
               "Rows are ordered by hold-out ROC-AUC. In the shaded columns, darker blue means a "
               "higher score within that column; colour does not represent outcome class 0 or 1.")
    show = comp.drop(columns=["Train time (s)"]).round(4)
    st.dataframe(show.style.background_gradient(cmap="YlGnBu", subset=["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]),
                 width="stretch", hide_index=True)
    with st.expander("What do the model names mean?"):
        model_definitions = [
            ("Logistic Regression", "Fits an additive relationship between the input features and the log-odds of the event; a useful conventional statistical reference."),
            ("K-Nearest Neighbors", "Estimates risk using nearby training records in the scaled feature space."),
            ("Decision Tree", "Uses a sequence of feature-based splitting rules to divide records into risk groups."),
            ("Random Forest", "Fits many randomised trees on bootstrap samples and averages their probability predictions."),
            ("Extra Trees", "Averages many trees with more randomised split thresholds; this configuration uses the full training sample for each tree."),
            ("Gradient Boosting", "Adds trees sequentially, with each new tree working to reduce the current model's loss."),
            ("Hist Gradient Boosting", "Uses histogram-based feature bins to make tree boosting more computationally efficient."),
            ("(tuned)", "A parameter-search configuration of the named classifier, selected using five-fold CV on the training portion; not a new classifier family."),
        ]
        st.table(pd.DataFrame(model_definitions, columns=["Name", "Meaning"]))

    st.divider()
    st.subheader("Charts and reading guides")
    st.caption("Colours have a different meaning in each figure. Each guide explains the axes, "
               "legend and numbers for that particular chart.")
    performance_guides = [
        ("06_model_comparison_bar", "1. Comparing models across metrics", """
**X-axis:** model configurations, ordered by hold-out ROC-AUC. Each group contains five bars for the same model.  
**Y-axis:** metric score. The display starts at **0.50**, so small differences can look larger than they are.  
**Colours:** purple = accuracy; blue = precision; teal = recall; green = F1; yellow = ROC-AUC. These colours identify metrics, not outcome classes.  
**How to read it:** compare bars of the **same colour** across models. Gradient Boosting has AUC about **0.859** and accuracy about **0.777**. A higher yellow bar than purple bar does not mean AUC and accuracy measure the same thing; there is no single model that leads on every metric.
"""),
        ("08_roc_curves", "2. ROC curves: ranking ability", """
**X-axis:** false positive rate = false alarms ÷ all actual class-0 records.  
**Y-axis:** true positive rate (recall) = caught events ÷ all actual class-1 records. Each point corresponds to a different decision threshold.  
**Colours:** each coloured line represents the model named in the legend. The **black dashed diagonal** represents no ranking ability (AUC = 0.50); it is a reference line, not a fitted baseline model.  
**How to read it:** a curve closer to the top-left gives more recall for a given false positive rate. A point at **X = 0.20, Y = 0.75** means catching 75% of actual events while falsely flagging 20% of actual non-events. The models' curves overlap substantially.  
**What AUC means:** about **0.859** means an event record receives a higher score than a non-event record in about **85.9% of randomly selected event/non-event pairs**, with ties counted as half. It does not show whether the predicted probabilities are calibrated.
"""),
        ("07_model_metric_heatmap", "3. Model × metric heatmap", """
**X-axis:** accuracy, precision, recall, F1 and ROC-AUC. **Y-axis:** model configurations.  
**Each cell:** the row model's hold-out value for the column metric, rounded to three decimal places. For example, **0.768 recall** means about 76.8% of actual events were caught at threshold 0.50.  
**Colours:** pale yellow/green = lower scores; dark blue = higher scores, using the common scale beside the chart. These colours do not indicate class 0/1, and this is **not a feature-correlation heatmap**.  
**How to read it:** compare down a single metric column. Several AUC cells round to **0.859**, so consult the four-decimal table for small numerical differences; rounding and small score differences do not establish that one model is reliably superior.
"""),
        ("11_feature_importance", "4. Permutation importance: which inputs the saved pipeline relies on", """
**Y-axis:** original input features, using the friendly names defined below. **X-axis:** average **drop in hold-out ROC-AUC** after randomly shuffling one raw input column while keeping the fitted pipeline unchanged.  
**Colours / marks:** orange bars = mean AUC drop across **10 shuffles**; black error bars = **± one standard deviation** across those shuffles. They are not confidence intervals or cross-validation error bars.  
**How to read it:** a utilisation bar near **0.077** means the AUC falls by about **0.077 AUC units** when utilisation is shuffled (roughly 0.859 to 0.782 on average). It does not mean utilisation explains 7.7% of defaults. Longer bars indicate greater reliance in this particular pipeline, not causation or whether increasing a feature raises risk.  
**Important detail:** shuffling a raw input also changes derived features calculated from it. For example, shuffling income also changes `income_per_person` and may change `income_missing`. The four derived features are therefore **not ranked separately** in this figure. Correlated inputs can share predictive information.  
**Why is real estate zero?** `real_estate` is removed inside the saved pipeline, so shuffling it cannot affect predictions. Its zero bar is a consequence of that exclusion and does not prove the feature is intrinsically uninformative.
"""),
        ("09_confusion_matrix", "5. Confusion matrix: correct decisions and errors", """
**X-axis:** predicted label. **Y-axis:** observed (true) label. In both axes, **No default = 0** and **Default = 1** refer to the serious-delinquency target defined above. The decision threshold is **0.50**.  
**Colours / numbers:** darker blue means a larger **record count**. The numbers are counts, not percentages or predicted probabilities.  
**Read the four cells:** **1,313 true negatives** = correctly unflagged non-events (top-left); **359 false positives** = non-events incorrectly flagged (top-right); **387 false negatives** = actual events missed (bottom-left); **1,284 true positives** = actual events caught (bottom-right).  
**How to read it:** the diagonal contains correct classifications. Accuracy is **(1,313 + 1,284) ÷ 3,343 ≈ 77.7%**. Precision is **1,284 ÷ (1,284 + 359) ≈ 78.1%**; recall is **1,284 ÷ (1,284 + 387) ≈ 76.8%**. Whether false alarms or missed events matter more depends on the lending decision and its costs.
"""),
        ("12_threshold_tradeoff", "6. Decision threshold: precision–recall trade-off", """
**X-axis:** decision threshold, from **0.10 to 0.90**. A record is flagged as class 1 when its score is at least this cut-off. **Y-axis:** the metric value, expressed between 0 and 1; this display starts around 0.25.  
**Colours:** blue = precision; orange = recall; green = F1. The **black dashed vertical line at 0.50** marks the threshold used for the comparison table and confusion matrix.  
**How to read it:** lowering the threshold flags more records, increasing recall while also allowing more false alarms; precision can decrease. Raising it flags fewer records, reducing recall and often increasing precision. At **0.50**, precision is about **0.781**, recall **0.768** and F1 **0.775**.  
**Choosing a cut-off:** this figure is a descriptive sweep on the hold-out sample, not evidence of a validated optimal threshold. Select any operational threshold using training-fold validation or a separate validation set, considering missed-event costs and review capacity, then evaluate it on new untouched data. Changing the threshold does not change the ROC-AUC of the existing risk scores.
"""),
    ]
    for img, title, guide in performance_guides:
        st.subheader(title)
        st.markdown(guide)
        if img == "11_feature_importance":
            with st.expander("Feature definitions: chart labels, original inputs and added features"):
                st.caption("Rows map the chart's friendly labels to the original columns. "
                           "Ratios use decimal units: utilisation 0.40 = 40%; debt ratio 0.35 = 35%. "
                           "Historical late counts describe past payment behaviour, not future outcomes.")
                feature_rows = [(cu.LABELS[name], name, meaning, unit)
                                for name, meaning, unit, _ in ORIGINAL_FEATURES]
                st.table(pd.DataFrame(feature_rows, columns=["Chart label", "Original feature", "Definition", "Unit / example"]))
                st.write("**Added features inside the pipeline:** the final classifier receives "
                         "**10 original − 1 excluded + 4 added = 13 inputs**. These added features "
                         "are included in predictions but have no separate bars in this raw-input permutation chart.")
                st.table(pd.DataFrame(ENGINEERED_FEATURES, columns=["Added feature", "Definition / formula", "Interpretation"]))
                st.caption("For `income_missing` and `late_code_flag`, 1 means the stated condition "
                           "is present and 0 means it is absent. These are input flags, not the outcome label.")
        p = BASE / "charts" / f"{img}.png"
        if p.exists():
            with chart_area():
                st.image(str(p), width="stretch")

    st.divider()
    st.subheader("Project conclusion")
    st.markdown(f"""
**What we achieved.** We built a complete benchmark workflow to predict serious delinquency
(90+ days past due) within the next two years. Using **{meta['clean_rows']:,} retained records**,
we connected data cleaning and feature engineering with a comparison of **{len(comp)} model configurations**.
The interactive website brings together data insights, model evaluation and a prediction demonstration.

**Model findings.** **{meta['best_model']}** achieved the highest observed hold-out ROC-AUC
(**{meta['best_metrics']['ROC-AUC']:.3f}**), with a five-fold CV AUC of
**{meta['best_metrics']['CV AUC (mean)']:.3f}**. At the **0.50 decision threshold**, hold-out accuracy
was **{meta['best_metrics']['Accuracy']:.1%}** and recall was **{meta['best_metrics']['Recall']:.1%}**.
Several model configurations performed very similarly, so the small AUC differences do not establish
a reliably superior model.

**Risk insights and decisions.** Permutation importance showed that the saved pipeline relied most
on revolving credit utilisation and historical late-payment records. These findings describe predictive
information in this benchmark, rather than causal effects. The threshold analysis also showed the
trade-off between missed high-risk cases and false alarms; 0.50 is an evaluation setting, not a validated
optimal lending cut-off.

**Limits of the evidence.** The approximately **50/50 class balance** does not represent a verified
real-world event rate, and the dataset's exact calendar period is unknown. The hold-out comparison
influenced model selection, so it provides internal benchmark evidence rather than independent external
confirmation. Fixed caps, the treatment of codes 96/98 and the 0.35 debt-ratio imputation remain
preprocessing assumptions. Absolute risk probabilities have not been calibrated for a representative
lending population.

**Next steps.** Validate on an independent, representative sample with compatible features and the
same outcome definition and prediction horizon. Then assess probability calibration, test sensitivity
to the preprocessing assumptions, and select a decision threshold using validation data and the costs
of missed events and false alarms.
""")

# ------------------------------------------------------------------ EDA TAB
with tab_eda:
    summary = load_data_summary()
    st.subheader("Dataset overview")
    st.write("We use a personal-credit benchmark to predict serious delinquency within the next "
             "two years from a borrower's financial profile and past payment history.")
    st.caption(f"Source: [{summary['source_name']}]({summary['source_url']}). "
               "One row is a borrower record. The CSV has no borrower ID or observation-date column, "
               "so the row count is not a verified count of unique people and does not define a calendar period.")

    overview = st.columns(4)
    overview[0].metric("Original records", f"{summary['raw_rows']:,}")
    overview[1].metric("Records after cleaning", f"{summary['clean_rows']:,}")
    overview[2].metric("Original features", len(summary["original_features"]))
    overview[3].metric("Final model inputs", len(summary["final_features"]))

    st.caption("Read this table: each row describes the sample or a data-preparation step. "
               "The target is separate from the input features.")
    st.table(pd.DataFrame([
        {"Item": "Original CSV structure", "Description": "16,714 records; 11 columns = 10 features + 1 target"},
        {"Item": "Cleaning", "Description": "2 exact duplicate records removed; 16,712 records retained"},
        {"Item": "Blank / null cells in the original CSV", "Description": f"{summary['null_cells_raw']:,}; zero values and special codes still require separate handling"},
        {"Item": "Training sample", "Description": f"{meta['train_rows']:,} records (approximately 80%); 5-fold stratified CV within this sample"},
        {"Item": "Hold-out test sample", "Description": f"{meta['test_rows']:,} records (approximately 20%)"},
        {"Item": "Observed outcome: 0", "Description": f"{summary['class_counts']['0']:,} records with no serious-delinquency event in the two-year outcome window"},
        {"Item": "Observed outcome: 1", "Description": f"{summary['class_counts']['1']:,} records with a serious-delinquency event in the two-year outcome window"},
    ]))

    st.info("**Target: `dlq_2yrs`** — **0 = no serious delinquency**; "
            "**1 = serious delinquency (90+ days past due) within the next two years**. "
            "The charts use 'default' as shorthand for this target; it does not necessarily mean bankruptcy. "
            "These are observed outcomes, not model predictions. The sample is approximately 50/50 balanced, "
            "so its event rates should not be read as population default rates.")

    st.subheader("Feature dictionary: 10 original features")
    st.caption("Rows are input features; columns explain their meaning, units and use in the saved model. "
               "The three historical late-payment features describe past behaviour; `dlq_2yrs` describes the future outcome.")
    st.table(pd.DataFrame(ORIGINAL_FEATURES, columns=["Feature", "Meaning", "Unit / example", "Model use"]))

    st.subheader("Feature engineering: 4 added features, 13 final inputs")
    st.write("The saved pipeline adds **4 features** and removes **1 original feature** (`real_estate`): "
             "**10 − 1 + 4 = 13 final model inputs**. The target is not included in this count.")
    st.caption("Rows are derived features. Formulas use the processed inputs: the three late counts are "
               "neutralised for codes 96/98 and capped at 15 each; monthly income is capped at $30,000.")
    st.table(pd.DataFrame(ENGINEERED_FEATURES, columns=["Added feature", "Definition / formula", "Interpretation"]))
    st.caption("For the two binary flags above, **1 means the condition is present** and **0 means it is absent**. "
               "These flag values are different from the outcome label 0/1.")

    with st.expander("Descriptive statistics and data-quality details"):
        st.write("**Before feature engineering** describes the 16,712 retained records, before capping, "
                 "code replacement or imputation. **After feature engineering** describes the 13 final input columns.")
        stage = st.radio("Summary stage", ["Before feature engineering", "After feature engineering"], horizontal=True)
        summary_key = "original_summary" if stage == "Before feature engineering" else "processed_summary"
        st.caption("Rows = features. Count = non-null observations; Mean = average; Std. dev. = standard deviation; "
                   "Min / Max = smallest / largest value; 25%, Median and 75% = quartiles. Units follow the feature dictionary. "
                   "The outcome target is excluded from this table.")
        desc = pd.DataFrame(summary[summary_key]).set_index("Feature")
        formats = {c: "{:,.2f}" for c in desc.columns}
        formats["Count"] = "{:,.0f}"
        st.dataframe(desc.style.format(formats), width="stretch", height=540)
        st.caption("The before-processing maximum can include extreme values and suspected codes 96/98. "
                   "It is not a statement that those values are valid late-payment counts.")
        st.write(f"After duplicate removal, **{summary['special_code_records_clean']:,} records** contain a 96/98 code "
                 f"in at least one late-payment column (**{summary['special_code_records_raw']:,} before deduplication**). "
                 f"There are **{summary['zero_or_negative_income_records_clean']:,} records** with zero / non-positive income. "
                 "For those income records, the pipeline replaces the debt ratio with 0.35 and preserves an income flag. "
                 "Fixed caps are 2.0 for utilisation, 5.0 for debt ratio, $30,000 for monthly income and 15 for each late count. "
                 "Capping changes values; it does not remove records.")

    st.divider()
    st.subheader("Charts and reading guides")
    st.caption("These charts describe the retained benchmark sample. Each guide explains that figure's own axes "
               "and colours; the colour meanings are not the same in every figure.")
    chart_guides = [
        ("01_class_balance", "1. Target distribution", """
**X-axis:** the observed outcome classes: **0 = no serious delinquency**, **1 = serious delinquency within two years**.  
**Y-axis:** number of borrower records in each class.  
**Colours:** teal = class 0; orange = class 1. The labels above the bars are record counts.  
**How to read it:** 8,357 versus 8,355 records shows an approximately balanced benchmark, not the natural default rate in a lending population.
"""),
        ("03_default_rate_drivers", "2. Observed event rates by payment history and age", """
**X-axis:** past 30–59-day late-payment counts (left), past 90+-day late-payment counts (middle), and age bands (right). **5+** groups counts of five or more. Here, **0 on a count axis means no recorded past late payments**, not outcome class 0.  
**Y-axis:** percentage of records in each group with **dlq_2yrs = 1**: event records ÷ all records in the group × 100.  
**Colours:** orange identifies the two payment-history panels; dark blue identifies the age panel. The colours do not split class 0 and class 1 in this figure.  
**How to read it:** a bar at 80% means 80% of that group's records have the future event. This is a sample association, not an individual prediction or evidence of causation.
"""),
        ("02_feature_distributions", "3. Feature distributions by observed outcome", """
**X-axis:** the feature named above each panel: utilisation and debt ratio are ratios, age is in years, monthly income is in dollars, and credit accounts and dependents are counts. Values are shown after processing and capping.  
**Y-axis:** probability **density**, not record counts or the probability of default. Each class is normalised separately so its histogram has total area 1; a density height can exceed 1.  
**Colours / legend:** teal **0** = no future serious delinquency; orange **1** = future serious delinquency. Overlap means the two groups share similar feature values.  
**How to read it:** compare where each group's distribution is concentrated. A taller orange bar does not directly give P(event | feature value).
"""),
        ("04_correlation_heatmap", "4. Correlation between features and the target", """
**X-axis and Y-axis:** the same list of processed features plus **DEFAULT (target)**, which is dlq_2yrs. Each cell compares its row variable with its column variable.  
**Colours:** red = positive Pearson correlation; blue = negative correlation; near-white = correlation close to zero. Darker shades indicate a larger magnitude; the colour bar provides the scale.  
**Numbers:** coefficients range from −1 to +1. The diagonal is 1 because a variable is perfectly correlated with itself. These coefficients are not class labels 0/1 or predicted probabilities.  
**How to read it:** use the target row or column to inspect association with the future event. Correlation does not measure causality or the full importance of a feature in a nonlinear model.
"""),
        ("05_outlier_capping", "5. Values before and after outlier handling", """
**X-axis:** **Raw** = retained records before feature engineering; **Capped** = values after the saved pipeline's processing.  
**Y-axis:** a base-10 log display: log10(value + 0.001) for utilisation and debt ratio; log10(income + 1) for monthly income. It is not the original ratio / dollar scale, and a negative log value does not mean negative income or debt.  
**Colours:** grey = Raw; teal = Capped. These colours do not represent outcome classes. The middle line is the median, the box spans the 25th–75th percentiles, and circles are observations beyond the box-plot whiskers.  
**How to read it:** caps reduce the influence of very large values without deleting records. Some circles can remain after capping. The debt-ratio comparison also includes replacement of the ratio for zero-income records, so it reflects more than capping alone.
"""),
    ]
    for img, title, guide in chart_guides:
        st.subheader(title)
        st.markdown(guide)
        p = BASE / "charts" / f"{img}.png"
        if p.exists():
            with chart_area():
                st.image(str(p), width="stretch")
