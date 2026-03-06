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

    for user_id, user_data in user_intent_df.groupby("user_id"):

        user_data = user_data.sort_values("time")

        for i in range(1, len(user_data)):
            # Time of Current Event
            current_time = user_data.iloc[i]["time"]
            # Previous Intent Level
            previous_intent = user_data.iloc[i-1]["intent_level"]
            # Current Intent Level
            current_intent = user_data.iloc[i]["intent_level"]

            snapshots.append({
                "user_id":user_id,
                "time":current_time,
                "previous_intent": previous_intent,
                "current_intent" : current_intent
            })

    snapshots_df = pd.DataFrame(snapshots)

    return snapshots_df    

