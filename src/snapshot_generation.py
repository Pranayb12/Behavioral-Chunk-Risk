import pandas as pd
import time

def generate_snapshots(user_intent_df):
    """ Generates intent snapshots for a single.
    user_intent_df : Datafrme with columns:
    -time , intent_level
    returns: 
    Dataframe with snapshots
    - time , previous_intent, current_intent """

    snapshots = []

    for i in range(1, len(user_intent_df)):
        # Time of Current Event
        current_time = user_intent_df.iloc[i]["time"]
        # Previous Intent Level
        previous_intent = user_intent_df.iloc[i-1]["intent_level"]
        # Current Intent Level
        current_intent = user_intent_df.iloc[i]["intent_level"]

        snapshot = {
            "time":current_time,
            "previous_intent": previous_intent,
            "current_intent" : current_intent
        }

        snapshots.append(snapshot)

        return pd.DataFrame(snapshots)

