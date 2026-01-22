
from _context import universaljson as json


# Load the report file using the new function for JSON buckets
with open("reports.log", "r") as f:
    reports = json.load_json_bucket(f)

# The data is a list of dictionaries
print(reports)

# You can now access the data as Python objects
print("\n--- Accessing data ---")
for i, event in enumerate(reports):
    print(f"Run {i+1}: {event['run']}")
    print(f"  Status: {event['status']}")
    if event['status'] == 'FAILED':
        print(f"  Error: {event['error']}")
    else:
        print(f"  Loss: {event['loss']}")


# Example of loading a well-formed JSON file
well_formed_json = """
[
    {
        "__type__": "numpy",
        "dtype": "int64",
        "shape": [3],
        "data": [1, 2, 3]
    },
    {
        "__type__": "pandas.DataFrame",
        "data": {
            "col1": {"row1": 1, "row2": 2},
            "col2": {"row1": 3, "row2": 4}
        }
    }
]
"""

print("\n--- Loading well-formed JSON ---")
data_well_formed = json.loads(well_formed_json)
print(data_well_formed)
