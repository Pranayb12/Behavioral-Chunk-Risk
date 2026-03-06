import pandas as pd
from src.labelling import label_snapshot

def label_all_snapshots(user_intent_df, snapshots_df, intent_order):
    """
    Adds labels to each snapshot based on future intents.
    """

    labels = []

    for i in range(len(snapshots_df)):

        snapshot = snapshots_df.iloc[i]
        user_id = snapshot["user_id"]
        snapshot_time = snapshot["time"]

        # get future intents
        user_events = user_intent_df[user_intent_df["user_id"] == user_id]
        future_rows = user_intent_df[user_intent_df["time"] > snapshot_time]
        future_intents = future_rows["intent_level"].tolist()

        # label the snapshot
        label = label_snapshot(snapshot, future_intents, intent_order)

        labels.append(label)

    snapshots_df["label"] = labels

    return snapshots_df
