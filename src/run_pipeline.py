import pandas as pd
import yaml

from src.intent_mapping import IntentMapper
from src.snapshot_generation import generate_snapshots
from src.label_snapshot import label_all_snapshots
from src.training_data_builder import build_training_dataset

events_df = pd.read_csv("data/raw_event.csv")

with open("config/intent_config.yaml") as f:
    config = yaml.safe_load(f)
intent_order = config["intent_levels"]

event_to_intent = {
    "view":"Exploration",
    "search":"Exploration",
    "add_to_cart":"Commitment",
    "remove_from_cart":"Exploration",
    "purchase":"Value_Realization"
}

mapper = IntentMapper(event_to_intent)
user_intent_df = mapper.transform(events_df["event"])

user_intent_df["time"] = events_df["time"]
user_intent_df["user_id"] = events_df["user_id"]


# Generate snapshots
snapshots_df = generate_snapshots(user_intent_df)


# Label snapshots
snapshots_df = label_all_snapshots(user_intent_df, snapshots_df, intent_order)

# Save labeled snapshots
snapshots_df.to_csv("data/labeled_snapshots.csv", index=False)

# print("\nLabeled Snapshots")
# print(snapshots_df.head())


# Build training dataset
training_df = build_training_dataset(snapshots_df)

# Save training dataset
training_df.to_csv("data/training_dataset.csv", index=False)

print("\nTraining Dataset")
print(training_df.head(20))
