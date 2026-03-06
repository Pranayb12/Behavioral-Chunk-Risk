import pandas as pd
import yaml

# Loading Intent Configuration
with open("config/intent_config.yaml") as f:
    config = yaml.safe_load(f)

intent_order = config["intent_levels"]

# Building Training Dataset

def build_training_dataset(snapshots_df):

    df = snapshots_df.copy()
    # Converting intent into numerical
    df["prev_intent_num"] = df["previous_intent"].map(intent_order)
    df["curr_intent_num"] = df["current_intent"].map(intent_order)

    # Create intent change column
    df["intent_change"] = (df["curr_intent_num"] - df["prev_intent_num"])
    
    # Converting label into numerical
    label_map = {
        "declined":0,
        "stagnated":1,
        "improved":2
    } 
    df["label"] = df["label"].map(label_map)

    # Selecting final dataset

    training_df = df[
        [
            "prev_intent_num",
            "curr_intent_num",
            "intent_change",
            "label"
        ]
    ]

    return training_df
