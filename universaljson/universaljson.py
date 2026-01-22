"""universaljson.py

A library for robust JSON serialization/deserialization, with special support
for scientific computing libraries like NumPy, Pandas, PyTorch, TensorFlow,
and JAX. It preserves data types and shapes, ensuring that what you save
is what you get back.

This module provides two main sets of functionalities:
1.  **Standard JSON Handling**: `load`, `loads`, `dump`, `dumps` functions that
    work like the standard `json` library but are enhanced to handle scientific
    data types.
2.  **JSON Bucket Handling**: `load_json_bucket` and `loads_json_bucket` for
    reading files or strings that contain multiple JSON objects concatenated
    together (i.e., not in a JSON array).

Mini-Manual & Example:
----------------------

You can use this library as a drop-in replacement for Python's `json` module.

**1. Encoding and Decoding Scientific Data Types**

   import universaljson as json
   import numpy as np
   import pandas as pd

   data = {
       "my_array": np.array([1, 2, 3]),
       "my_dataframe": pd.DataFrame({'a': [1, 2], 'b': [3, 4]})
   }

   # Serialize to a string
   json_string = json.dumps(data, indent=4)
   print(json_string)

   # Deserialize back to Python objects
   reloaded_data = json.loads(json_string)
   print(reloaded_data['my_array'])
   print(reloaded_data['my_dataframe'])

**2. Reading a "JSON Bucket" File**

   Imagine a file `reports.log` with content like this (note the lack of
   commas and a surrounding list):

   {"run": 1, "score": 0.98}
   {"run": 2, "score": 0.99}

   You can read this with `load_json_bucket`:

   with open('reports.log', 'r') as f:
       reports = json.load_json_bucket(f)
   # reports will be: [{'run': 1, 'score': 0.98}, {'run': 2, 'score': 0.99}]

"""

import json
import numpy as np
from typing import Any, IO, Dict, List, Union

# Optional imports
try:
    import torch
except ImportError:
    torch = None

try:
    import tensorflow as tf
except ImportError:
    tf = None

try:
    import jax.numpy as jnp
except ImportError:
    jnp = None

try:
    import pandas as pd
except ImportError:
    pd = None


# ---------------------------
# Encoding
# ---------------------------

class UniversalJSONEncoder(json.JSONEncoder):
    """A JSONEncoder that serializes scientific data types with metadata.

    This encoder handles NumPy, PyTorch, TensorFlow, JAX, and Pandas objects,
    storing type information so they can be accurately reconstructed by the
    decoder.
    """

    def default(self, obj: Any) -> Any:
        """Return a serializable representation of the object.

        Args:
            obj: The object to serialize.

        Returns:
            A JSON-serializable representation of the object.
        """
        # NumPy array
        if isinstance(obj, np.ndarray):
            return {
                "__type__": "numpy",
                "dtype": str(obj.dtype),
                "shape": obj.shape,
                "data": obj.tolist(),
            }

        # NumPy scalar
        if isinstance(obj, np.generic):
            return {
                "__type__": "numpy_scalar",
                "dtype": str(obj.dtype),
                "data": obj.item(),
            }

        # PyTorch tensor
        if torch is not None and isinstance(obj, torch.Tensor):
            arr = obj.detach().cpu().numpy()
            return {
                "__type__": "torch",
                "dtype": str(arr.dtype),
                "shape": arr.shape,
                "data": arr.tolist(),
            }

        # TensorFlow tensor / variable
        if tf is not None and isinstance(obj, (tf.Tensor, tf.Variable)):
            arr = obj.numpy()
            return {
                "__type__": "tensorflow",
                "dtype": str(arr.dtype),
                "shape": arr.shape,
                "data": arr.tolist(),
            }

        # JAX array
        if jnp is not None and isinstance(obj, jnp.ndarray):
            arr = np.array(obj)
            return {
                "__type__": "jax",
                "dtype": str(arr.dtype),
                "shape": arr.shape,
                "data": arr.tolist(),
            }

        # Pandas DataFrame
        if pd is not None and isinstance(obj, pd.DataFrame):
            return {
                "__type__": "pandas.DataFrame",
                "data": obj.to_dict(),
            }

        # Pandas Series
        if pd is not None and isinstance(obj, pd.Series):
            return {
                "__type__": "pandas.Series",
                "data": obj.to_dict(),
            }

        return super().default(obj)


# ---------------------------
# Decoding
# ---------------------------

def _universal_object_hook(obj: Dict[str, Any]) -> Any:
    """JSON object hook to reconstruct custom scientific data types.

    This function is used as the `object_hook` for the JSON decoder. It checks
    for the `__type__` key in a dictionary to determine if it's a custom type
    that needs to be reconstructed.

    Args:
        obj: A dictionary from the JSON parser.

    Returns:
        The reconstructed Python object, or the original dictionary if it's not
        a special type.
    """
    if "__type__" not in obj:
        return obj

    t = obj["__type__"]

    # NumPy array
    if t == "numpy":
        return np.array(obj["data"], dtype=obj["dtype"]).reshape(obj["shape"])

    # NumPy scalar
    if t == "numpy_scalar":
        return np.array(obj["data"], dtype=obj["dtype"]).item()

    # PyTorch tensor
    if t == "torch":
        if torch is None:
            raise ImportError("PyTorch not installed but torch tensor found in JSON.")
        arr = np.array(obj["data"], dtype=obj["dtype"]).reshape(obj["shape"])
        return torch.from_numpy(arr)

    # TensorFlow tensor
    if t == "tensorflow":
        if tf is None:
            raise ImportError("TensorFlow not installed but TF tensor found in JSON.")
        arr = np.array(obj["data"], dtype=obj["dtype"]).reshape(obj["shape"])
        return tf.convert_to_tensor(arr)

    # JAX array
    if t == "jax":
        if jnp is None:
            raise ImportError("JAX not installed but JAX array found in JSON.")
        arr = np.array(obj["data"], dtype=obj["dtype"]).reshape(obj["shape"])
        return jnp.array(arr)

    # Pandas DataFrame
    if t == "pandas.DataFrame":
        if pd is None:
            raise ImportError("Pandas not installed but pandas.DataFrame found in JSON.")
        return pd.DataFrame.from_dict(obj["data"])

    # Pandas Series
    if t == "pandas.Series":
        if pd is None:
            raise ImportError("Pandas not installed but pandas.Series found in JSON.")
        return pd.Series(obj["data"])

    return obj


class UniversalJSONDecoder(json.JSONDecoder):
    """A JSONDecoder that reconstructs scientific data types.

    This decoder uses the `_universal_object_hook` to automatically convert
    JSON objects with special `__type__` metadata back into their original
    Python representations (e.g., NumPy arrays, Pandas DataFrames).
    """
    def __init__(self, *args, **kwargs):
        super().__init__(object_hook=_universal_object_hook, *args, **kwargs)


# ---------------------------
# Public API
# ---------------------------

def dumps(obj: Any, **kwargs) -> str:
    """Serialize an object to a JSON formatted string.

    This function enhances `json.dumps` with support for scientific data types.

    Args:
        obj: The object to serialize.
        **kwargs: Keyword arguments passed to `json.dumps`.

    Returns:
        A JSON formatted string.
    """
    return json.dumps(obj, cls=UniversalJSONEncoder, **kwargs)


def dump(obj: Any, fp: IO[str], **kwargs) -> None:
    """Serialize an object as a JSON formatted stream to a file-like object.

    This function enhances `json.dump` with support for scientific data types.

    Args:
        obj: The object to serialize.
        fp: A file-like object to write the JSON to.
        **kwargs: Keyword arguments passed to `json.dump`.
    """
    json.dump(obj, fp, cls=UniversalJSONEncoder, **kwargs)


def loads(s: str, **kwargs) -> Any:
    """Deserialize a JSON string to a Python object.

    This function is for well-formed JSON. It enhances `json.loads` with
    support for scientific data types.

    Args:
        s: A string containing a JSON document.
        **kwargs: Keyword arguments passed to `json.loads`.

    Returns:
        A Python object.
    """
    return json.loads(s, cls=UniversalJSONDecoder, **kwargs)


def load(fp: IO[str], **kwargs) -> Any:
    """Deserialize a JSON stream from a file-like object to a Python object.

    This function is for well-formed JSON. It enhances `json.load` with
    support for scientific data types.

    Args:
        fp: A file-like object containing a JSON document.
        **kwargs: Keyword arguments passed to `json.load`.

    Returns:
        A Python object.
    """
    return json.load(fp, cls=UniversalJSONDecoder, **kwargs)


def loads_json_bucket(s: str, **kwargs) -> List[Any]:
    """Deserialize a string containing a sequence of JSON objects.

    This is for "JSON bucket" formats, where multiple JSON objects are
    concatenated without being in a list and without commas.

    Args:
        s: The string containing the sequence of JSON objects.
        **kwargs: Keyword arguments passed to the `UniversalJSONDecoder`.

    Returns:
        A list of deserialized Python objects.
    """
    decoder = UniversalJSONDecoder(**kwargs)
    objects = []
    idx = 0
    length = len(s)

    while idx < length:
        # Skip whitespace
        while idx < length and s[idx].isspace():
            idx += 1

        if idx >= length:
            break

        try:
            obj, idx = decoder.raw_decode(s, idx)
            objects.append(obj)
        except json.JSONDecodeError as e:
            # Ignore error if the rest of the string is just whitespace
            if s[idx:].isspace():
                break
            else:
                raise e

    return objects


def load_json_bucket(fp: IO[str], **kwargs) -> List[Any]:
    """Deserialize a file-like object containing a sequence of JSON objects.

    This is for "JSON bucket" formats, where multiple JSON objects are
    concatenated without being in a list and without commas.

    Args:
        fp: The file-like object to read from.
        **kwargs: Keyword arguments passed to `loads_json_bucket`.

    Returns:
        A list of deserialized Python objects.
    """
    return loads_json_bucket(fp.read(), **kwargs)
