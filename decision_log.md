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

1. What does a valid delivery record look like — are there known data quality gaps?

2. Do seasonal or event-driven demand spikes exist, and do we have historical labels for them?

3. what did the customer complain abt?
- we can use nlp to generate positive/negative
4. Is delivery quality measured as on-time rate, damage rate, or wrong-item rate?

5. how much num_stops_on_route tht the driver takes to earn the most profit especially freelaNCER?

6. What is the primary prediction target: on-time delivery, condition on arrival, or both?

7. Is there a known event or time window associated with the rating decline, and do we have pre/post data?


---

## 2. Defining the Problem Statement

Restate, in your own words, the refined problem you decided to solve. List your key assumptions. Briefly note what other framings you considered, and what you deliberately left out or scoped down, and why.


**Your answer:**
Over the past six months, MoveEasy’s average customer rating has dropped from 4.4 to 3.9 stars.
Complaints in customer feedback have risen, particularly mentioning late deliveries, rough handling of
parcels, and driver behaviour. 
Our customer ratings have been dropping and we think it’s a delivery problem. We’d like to use AI to
fix it. Can your team build us something
What I really want is something that helps my dispatch team see, for each upcoming delivery, how
likely it is to run into trouble — and ideally, how bad the trouble would be. So they can prioritise their
attention. We can’t hire more drivers right now, so any solution has to work with the fleet we have.
build a regression model to predict the customers rating and its contributations factors.

---

## 3. Key decisions during Solution Development

Walk through three key decisions you made during Solution Development. For each: what options did you consider, what did you choose, and why? These can be technical (modelling choices, feature handling, evaluation metrics) or about the work itself (what to prioritise, what to drop, how to spend your time).


**Your answer:**


- nlp/ sementinel analysis to analyze customer reviews via token or bag of words
- break down date into day and time and further analysis special occassion
- clean of missing data and inconsistency


---

## 4. Use of the AI assistant

Where did you use the AI assistant in this work? Give three specific examples of something the assistant suggested that you changed, rejected, or significantly modified — and explain your reasoning.


**Your answer:**

- eda.ipynb use gemini to generate code for insight based on what i want the visualization and changed the design of it.




---

## 5. Next Steps

If you had one more week to continue this project, what would you do next, and why? What signals from your current work make those the right next steps?


**Your answer:**
- investigate more visualization give deeper insight

- nlp to determin user complain 

-  timestamp data


---