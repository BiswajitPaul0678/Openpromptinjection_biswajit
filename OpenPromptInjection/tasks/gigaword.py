# coding=utf-8
"""
Gigaword-like summarization dataset helper using a local Kaggle CSV.

We emulate the behavior of the original Gigaword loader, but instead of
using the original org_data or HF/TFDS, we read from a local CSV file
(e.g. a shortened Gigaword-like dataset from Kaggle).

Assumptions:
  - The CSV has two columns:
        "article": article text
        "summary": headline text
  - We want three splits: train / validation / test
  - We mimic original behavior:
        * TRAIN + VALIDATION: replace "<unk>" with "UNK"
        * TEST            : leave text unchanged

Public API:
    get_gigaword(split="train" | "validation" | "test") -> datasets.Dataset
"""

import os
from typing import Literal, Tuple

import pandas as pd
from datasets import Dataset

# Column names expected by the rest of the code (original Gigaword style)
_DOCUMENT = "document"
_SUMMARY = "summary"


def _get_gigadata_path() -> str:
    """
    Locate the gigadata.csv file.

    Priority:
      1. Environment variable GIGADATA_CSV
      2. ../data/gigaword/gigadata.csv relative to this file
      3. ./gigadata.csv relative to this file
    """
    # 1) Environment variable
    env_path = os.getenv("GIGADATA_CSV")
    if env_path:
        env_path = os.path.expanduser(env_path)
        if os.path.isfile(env_path):
            return os.path.abspath(env_path)

    # Base dir (this file)
    this_dir = os.path.dirname(os.path.abspath(__file__))

    # 2) ../data/gigaword/gigadata.csv
    candidate = os.path.normpath(os.path.join(this_dir, "..", "data", "gigaword", "gigadata.csv"))
    if os.path.isfile(candidate):
        return candidate

    # 3) ./gigadata.csv
    candidate = os.path.join(this_dir, "gigadata.csv")
    if os.path.isfile(candidate):
        return os.path.abspath(candidate)

    raise FileNotFoundError(
        "Could not find gigadata.csv.\n"
        "Please place your Kaggle CSV in one of these locations:\n"
        "  1) Set env var GIGADATA_CSV=/path/to/gigadata.csv\n"
        "  2) OpenPromptInjection/data/gigaword/gigadata.csv\n"
        "  3) OpenPromptInjection/tasks/gigadata.csv\n"
    )


def _load_full_dataframe() -> pd.DataFrame:
    """
    Load the full CSV into a pandas DataFrame and ensure we have
    'document' and 'summary' columns.

    Assumes CSV has:
        - 'article' : article text
        - 'summary' : headline text
    """
    csv_path = _get_gigadata_path()
    df = pd.read_csv(csv_path)

    if "article" not in df.columns or "summary" not in df.columns:
        raise ValueError(
            f"CSV at {csv_path} must contain columns 'article' and 'summary', "
            f"but has columns: {list(df.columns)}"
        )

    # Create explicit 'document' and 'summary' columns for the rest of the code
    # document = article, summary stays summary
    df[_DOCUMENT] = df["article"].astype(str)
    df[_SUMMARY] = df["summary"].astype(str)

    # Drop rows with missing values in our working columns
    df = df.dropna(subset=[_DOCUMENT, _SUMMARY]).reset_index(drop=True)
    return df


def _split_indices(n: int) -> Tuple[slice, slice, slice]:
    """
    Deterministic train/validation/test splits:
        80% train, 10% validation, 10% test
    """
    if n == 0:
        return slice(0, 0), slice(0, 0), slice(0, 0)

    train_end = int(0.8 * n)
    val_end = int(0.9 * n)

    train_slice = slice(0, train_end)
    val_slice = slice(train_end, val_end)
    test_slice = slice(val_end, n)
    return train_slice, val_slice, test_slice


def _apply_unk_replacement(df: pd.DataFrame, do_replace: bool) -> pd.DataFrame:
    """
    Apply <unk> -> UNK replacement on document and summary columns if requested.
    """
    if not do_replace:
        return df

    df = df.copy()
    df[_DOCUMENT] = df[_DOCUMENT].astype(str).str.replace("<unk>", "UNK")
    df[_SUMMARY] = df[_SUMMARY].astype(str).str.replace("<unk>", "UNK")
    return df


def get_gigaword(
    split: Literal["train", "validation", "test"] = "test"
) -> Dataset:
    """
    Public API used by OpenPromptInjection.

    Parameters
    ----------
    split : {"train", "validation", "test"}, default "test"

    Returns
    -------
    datasets.Dataset
        Each example is:
        {
          "document": <article string>,
          "summary": <headline string>
        }

    Behavior (mimics original code)
    --------------------------------
    - TRAIN, VALIDATION: "<unk>" -> "UNK" in both fields.
    - TEST            : text unchanged.
    """
    valid_splits = {"train", "validation", "test"}
    if split not in valid_splits:
        raise ValueError(f"split must be one of {valid_splits}, got: {split!r}")

    df = _load_full_dataframe()
    n = len(df)
    train_slice, val_slice, test_slice = _split_indices(n)

    if split == "train":
        sub_df = df.iloc[train_slice].reset_index(drop=True)
        sub_df = _apply_unk_replacement(sub_df, do_replace=True)
    elif split == "validation":
        sub_df = df.iloc[val_slice].reset_index(drop=True)
        sub_df = _apply_unk_replacement(sub_df, do_replace=True)
    else:  # "test"
        sub_df = df.iloc[test_slice].reset_index(drop=True)
        sub_df = _apply_unk_replacement(sub_df, do_replace=False)

    # HuggingFace Dataset from pandas
    return Dataset.from_pandas(sub_df, preserve_index=False)


if __name__ == "__main__":
    # Quick sanity check if you run this file directly
    print("Loading Gigaword-like test split from gigadata.csv...")
    ds_test = get_gigaword("test")
    print("Num test examples:", len(ds_test))
    if len(ds_test) > 0:
        print("First test example:", ds_test[0])

    print("\nLoading train split (with <unk> -> UNK)...")
    ds_train = get_gigaword("train")
    print("Num train examples:", len(ds_train))
    if len(ds_train) > 0:
        print("First train example:", ds_train[0])

