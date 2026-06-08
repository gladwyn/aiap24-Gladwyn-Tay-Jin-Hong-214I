# AIAP Technical Assessment — Decision Log

**Candidate name (as in NRIC):**
Gladwyn Tay Jin Hong

**Email (as used in your application):**
gladwyntayjinhong@gmail.com
---

## A note on this document

This decision log is the primary instrument by which we understand your thinking. The questions below cover the reasoning behind your work — from how you define the problem at the start to the decisions you made during the work itself. Do answer all five questions in your own words. 

You may use AI assistance freely on the technical deliverables (the EDA and the ML pipeline), but this Decision Log itself should be written by you — it is the record of your own thinking that we cross-check against your chat history.


---

## 1. Clarifying questions

What questions would you ask to better define and narrow the problem statement? For each question, briefly explain how the answer would meaningfully change your approach. 

Note: If it helps your decision-making, you may assume and list out the stakeholders' likely answers.



**Your answer:**




1. Do seasonal or event-driven demand spikes exist, and do we have historical labels for them?
if it is during peak session like christmas, 12.12 or 11.11 the rate of purchase will be high cause deliver to be  higher.
2. what did the customer complain abt?
customer complain about rough handle,impolite service generally will afects the rating
3. Is delivery quality measured as on-time rate, damage rate, or wrong-item rate?
Reassign the driver? Adjust route order? Without knowing the intervention, we cannot validate whether our output is actionable.if the deliveryman have high error.

---

## 2. Defining the Problem Statement

Restate, in your own words, the refined problem you decided to solve. List your key assumptions. Briefly note what other framings you considered, and what you deliberately left out or scoped down, and why.

**Problem Statement:**  
Given the features known at or before dispatch time, predict the customer rating a delivery will receive. Flag deliveries predicted to receive a rating below 3 as high-risk, so dispatchers can prioritise attention and intervention.
The Head of Operations said two things: (1) wants to see "how likely it is to run into trouble". (2) wants to know "how bad the trouble would be." 

I chose **customer rating** as the target because it is the directly stated business concern (ratings dropped from 4.4 to 3.9), it aggregates multiple complaint types (lateness, handling, driver behaviour), and it is the metric the e-commerce client is watching.

**key assumptions**
- based on metadata, the ways we handle missing value , we can also standardlisation based on it.

---

## 3. Key decisions during Solution Development

Walk through three key decisions you made during Solution Development. For each: what options did you consider, what did you choose, and why? These can be technical (modelling choices, feature handling, evaluation metrics) or about the work itself (what to prioritise, what to drop, how to spend your time).


**Your answer:**

**1. Regression over classification**  
Rating is an ordinal continuous variable (1–5). Treating it as regression preserves the order and magnitude of ratings, which matters for dispatchers who want to distinguish a predicted 2.1 from a predicted 1.3. I compared Linear Regression, Decision Tree, Gradient Boosting, and Random Forest using MAE as the primary metric.

**2. Feature engineering: delay_minutes and is_late**  
The strongest hypothesis from EDA was that late deliveries drive low ratings. I engineered `delay_minutes` (actual minus promised delivery time) and `is_late` (binary flag) from the datetime columns. This converts implicit timing information into an explicit predictive signal.

Note: these features use `delivery_datetime` which is post-delivery. For real-time dispatch, a predicted delay proxy would be needed. I kept them for the offline modelling task as they validate the hypothesis and establish an upper bound on predictive performance.

**3. Dropping recipient_postal_code**  
`recipient_postal_code` is anonymised and redundant with `branch` (depot origin). Including it would add noise without interpretable signal.

**4. Excluding  _id(s) columns**  
ID is anonymised and would cause bias if any id is involved in the data appear in both train and test. Feature importance from the final model should instead surface `driver_experience_months`, which is the interpretable proxy for driver quality.

**5. Imputation strategy**  
Mode imputation for categoricals (payment_method, vehicle_type) and mean imputation for numericals. Rationale: the dataset is operational data with values missing at random (not systematically), so simple imputation is adequate and avoids dropping rows.

**6. Configurable pipeline via config.json**  
All model types, hyperparameters, and preprocessing settings are externalised to config.json. This allows the operations team or a future engineer to experiment with different models without touching the source code.

**7. MAE as primary metric**  
MAE is interpretable in the target's native units (stars out of 5). "The model is off by 0.45 stars on average" is meaningful to a non-technical stakeholder. RMSE is reported as a secondary metric to surface large errors.


---

## 4. Use of the AI assistant

Where did you use the AI assistant in this work? Give three specific examples of something the assistant suggested that you changed, rejected, or significantly modified — and explain your reasoning.


**Your answer:**

- eda.ipynb use gemini to generate code for insight based on what i want the visualization and changed the design of it.


- the generate of standard ml pipeline using claude


---

## 5. Next Steps

If you had one more week to continue this project, what would you do next, and why? What signals from your current work make those the right next steps?


**Your answer:**
- investigate more visualization give deeper insight. like explore more bivariate or mutivariate visualizationb related to rating and other correlated factors.

- nlp to determin user complaint . A fine-tuned BERT classifier could extract sentiment and complaint categories to either enrich features or fill missing ratings.


---