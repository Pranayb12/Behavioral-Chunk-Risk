

def label_snapshot(snapshot_row, future_intents, intent_order):

    """
    Labels a snapshot based on future intent behavior.

    snapshot_row:
        A single row from snapshot DataFrame

    future_intents:
        List of intent levels after the snapshot time

    intent_order:
        Dictionary mapping intent -> rank
        Example: {"Exploration": 1, "Commitment": 2, "Value_Realization": 3}

    Returns:
        One of: "improved", "stagnated", "declined"
    """
    current_intent = snapshot_row["current_intent"]
    current_rank = intent_order[current_intent]

    # If user has no future acttivity
    if  len(future_intents) == 0:
        return "declined"
    # converting future intent into numbers 
    future_ranks = [intent_order[i] for i in future_intents]
    # If user has improved?
    if max(future_ranks) > current_rank:
        return "improved"
    #if user declined?
    elif min(future_ranks) < current_rank:
        return "declined"
    # If nothing happens user stayed at same level
    else:
        return "stagnated"



    