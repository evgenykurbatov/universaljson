<h1 align='center'>Universal JSON</h1>


A Python library for robust JSON serialization and deserialization, with enhanced support for scientific data types from libraries like NumPy, Pandas, PyTorch, TensorFlow, and JAX.

URL: https://github.com/evgenykurbatov/universaljson


## The Idea

The standard `json` library in Python is powerful, but it lacks built-in support for common data types used in scientific computing and data science. Trying to serialize a NumPy array or a Pandas DataFrame results in a `TypeError`.

**Universal JSON** extends the standard library's functionality to solve this problem. It acts as a drop-in replacement that "just works" with these complex types, preserving important metadata like `dtype` and `shape`.

Additionally, it provides a simple solution for a common data format issue: files containing sequences of JSON objects that are not formatted as a valid JSON array (we call this a "JSON bucket"). This is often seen in log files or data streams where JSON objects are appended one after another.


## Showcase & Features

*   **Seamless Serialization**: Effortlessly convert complex scientific objects into JSON.
*   **Metadata Preservation**: Keeps track of `dtype` and `shape` for accurate reconstruction.
*   **Drop-in Replacement**: For standard JSON files, you can use `universal_json` just like you would use `json`.
*   **JSON Bucket Support**: Easily read files with multiple, concatenated JSON objects.
*   **Graceful Fallbacks**: If a library like PyTorch or TensorFlow is not installed, the library will simply not handle their specific data types, without crashing.
*   **Supported Libraries**:
    *   NumPy
    *   Pandas
    *   PyTorch
    *   TensorFlow
    *   JAX

---


## Short Manual

### Installation

To use this library, simply place the `universaljson.py` file in your project and import it.

```python
import universaljson as json
```

### 1. Standard Usage with Scientific Types

You can use `json.dump(s)` and `json.load(s)` just like you would with the standard library. The library automatically handles the conversion of supported scientific types.

**Example:**

```python
import universaljson as json
import numpy as np
import pandas as pd

# Create a dictionary with complex data types
data = {
    "model_name": "MyClassifier",
    "version": 2,
    "learning_rate": 0.05,
    "feature_importances": np.array([0.8, 0.1, 0.1]),
    "validation_scores": pd.Series([0.98, 0.95, 0.97], name="scores")
}

# --- Serialization ---
# Serialize the object to a JSON string
# Note the custom metadata like "__type__" and "dtype"
json_string = json.dumps(data, indent=4)
print("--- Serialized JSON ---")
print(json_string)

# --- Deserialization ---
# Deserialize the string back into a Python object
reloaded_data = json.loads(json_string)

print("\n--- Reloaded Data ---")
# The NumPy array is fully restored
print(f"Feature Importances: {reloaded_data['feature_importances']}")
print(f"Type: {type(reloaded_data['feature_importances'])}")

# The Pandas Series is also restored
print(f"\nValidation Scores:\n{reloaded_data['validation_scores']}")
print(f"Type: {type(reloaded_data['validation_scores'])}")
```

### 2. Handling "JSON Buckets"

A "JSON bucket" is a file or string containing multiple JSON objects one after another, without commas and not enclosed in `[]`.

**Example `reports.log` file:**
```json
{"run": 1, "status": "SUCCESS", "loss": 0.12}
{"run": 2,
 "status": "SUCCESS", "loss": 0.10}
{
 "run": 3,
 "status": "FAILED",
 "error": "CUDA OOM"
}
```

To read this format, use the `load_json_bucket()` or `loads_json_bucket()` functions.

```python
import universaljson as json

# From a file
with open("reports.log", "r") as f:
    reports = json.load_json_bucket(f)
```

### API Summary

*   `dump(obj, fp, **kwargs)` & `dumps(obj, **kwargs)`
    *   Use for serializing Python objects. Behaves like the standard `json` library but supports scientific types.
*   `load(fp, **kwargs)` & `loads(s, **kwargs)`
    *   Use for deserializing **well-formed** JSON documents. Behaves like the standard `json` library but reconstructs scientific types.
*   `load_json_bucket(fp, **kwargs)` & `loads_json_bucket(s, **kwargs)`
    *   Use specifically for deserializing streams of concatenated JSON objects. Returns a list of Python objects.

For more details, please refer to the docstrings in the `universal_json.py` file or the official Python `json` library documentation, as the function signatures are compatible.


## Author

**Evgeny P. Kurbatov**

- <evgeny.p.kurbatov@gmail.com>


## References

- `json` &mdash; Python JSON encoder and decoder ([docs](https://docs.python.org/3/library/json.html))
