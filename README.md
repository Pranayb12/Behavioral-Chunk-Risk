Behavioral Churn Prediction using User Intent Trajectories
Project Overview

This project builds a machine learning pipeline to predict user churn risk based on behavioral intent trajectories rather than static user attributes.

Instead of training models directly on raw event logs, the system converts user activity into intent transitions, generates behavioral snapshots, labels trajectory outcomes, and trains ML models to detect users likely to decline in engagement.

The pipeline simulates how modern SaaS and e-commerce platforms monitor user behavioral evolution over time.

Problem Statement

Most churn prediction systems rely on static features like:
account age
number of purchases
subscription history

However, real churn signals appear in behavior progression.

For example:

Exploration → Commitment → Value Realization

If a user starts moving backward in this trajectory, churn risk increases.

This project models these behavioral trajectories and predicts whether a user is:
Improving
Stagnating
Declining


Dataset

The project uses a simulated user event log dataset containing behavioral actions.
Example structure:

user_id	time	event
U1	1	view
U1	2	search
U1	3	add_to_cart
U1	4	purchase

Events represent interactions with a digital product or platform.

Behavioral Intent Mapping

User actions are mapped to intent levels:

Event	Intent Level
view	Exploration
search	Exploration
add_to_cart	Commitment
remove_from_cart	Exploration
purchase	Value Realization

This abstraction allows the system to model user progression through intent stages.

Pipeline Architecture
Raw Event Logs
        ↓
Intent Mapping
        ↓
Intent Timeline
        ↓
Snapshot Generation
        ↓
Trajectory Labeling
        ↓
Training Dataset
        ↓
Machine Learning Models
Snapshot Generation

Snapshots capture transitions between intent states.

Example snapshot:

previous_intent	current_intent
Exploration	Commitment

Each snapshot represents a behavioral step in the user journey.

Trajectory Labeling

Snapshots are labeled by analyzing future user behavior.

Possible labels:

Label	Meaning
0	Declined
1	Stagnated
2	Improved

This converts behavioral sequences into a supervised learning problem.

Features Used for Training
Feature	Description
prev_intent_num	Previous intent level
curr_intent_num	Current intent level
intent_change	Direction of intent movement

These features capture behavior progression signals.

Models Trained

Three machine learning models were trained and evaluated:
Logistic Regression
Random Forest
XGBoost

Model performance was compared using accuracy.

Model Comparison
Model	Accuracy
Logistic Regression	~0.75
Random Forest	~0.83
XGBoost	~0.83

(Results may vary depending on dataset size)

Project Structure
behavioral-churn-prediction/

data/
    raw_events.csv
    labeled_snapshots.csv
    training_dataset.csv
    model_comparison.csv

src/
    intent_mapping.py
    snapshot_generation.py
    labelling.py
    build_training_dataset.py
    run_pipeline.py
    train_model.py

config/
    intent_config.yaml

README.md
How to Run the Project
1. Install dependencies
pip install pandas scikit-learn xgboost pyyaml
2. Run the pipeline
python -m src.run_pipeline

This generates:

intent_df
snapshots_df
labeled_snapshots
training_dataset
3. Train models
python -m src.train_model

This trains the models and produces a comparison table.

Key Learning Outcomes

This project demonstrates:

Behavioral feature engineering
Event log transformation
Trajectory-based labeling
End-to-end ML pipeline design
Model evaluation and comparison
Future Improvements

Possible extensions:
Real-world event datasets
Time-based behavioral features
Churn probability scoring
Real-time risk monitoring
Deployment as an API service

Author:
Pranay Bansal
Machine Learning Engineer (aspiring)