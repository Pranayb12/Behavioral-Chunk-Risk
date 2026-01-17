import pandas as pd 

class IntentMapper:
    def __init__(self, mapping):
        # Mapping is a dictionary like:
        # {"view":"Exploration",....}
        self.mapping = mapping

    def transform(self, events):
        """ events: Pandas Series of event names
        returns : Dataframe with event & intent level"""

        df = pd.DataFrame()
        df["event_type"] = events

        # Mapping each level to its Intent Level
        df["intent_level"] = df["event_type"].map(self.mapping)

        # Events which are not mapping treating them like Exploration
        df["intent_level"] = df["intent_level"].fillna("Exploration")

        return df