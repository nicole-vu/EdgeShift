import csv
from collections import defaultdict

path = "results/request_results.csv"

groups = defaultdict(dict)

with open(path, newline="") as file:
    for row in csv.DictReader(file):
        key = (row["scenario"], row["seed"], row["request_id"])

        policy = row["policy"]

        input_data = (row["arrival_us"], row["deadline_us"], row["true_class"])

        assert policy not in groups[key], (f"Duplicate policy outcome: {key}, {policy}")

        groups[key][policy] = input_data

        if row["produced_prediction"] == "1":
            assert int(row["completion_us"]) <= int(row["deadline_us"])
            assert row["predicted_class"] != "NA"

        assert row["timely_correct"] in ("0", "1")
        assert row["correct"] in ("0", "1")
        assert row["on_time"] in ("0", "1")

        assert int(row["timely_correct"]) == (int(row["correct"]) & int(row["on_time"]))

expected_policies = {
    "FastOnly", "NeuralOnly", "ConfidenceOnly", "EdgeShift"
}

for key, policies in groups.items():
    assert set(policies) == expected_policies, (f"Missing or extra policy for {key}")

    assert len(set(policies.values())) == 1, (f"Different input data across policies: {key}")

print(f"Validated {len(groups)} common requests across four policies.")
print("All recorded deadline and fairness checks passed!")