#!/usr/bin/env python3
"""
EMBER2024 Parquet Data Loader Utilities

Demonstrates how to load data from Parquet v2 for all 7 classification tasks:
1. Malware Detection (binary)
2. Family Classification (multiclass)
3. Behavior Prediction (multi-label)
4. File Property Prediction (multi-label)
5. Packer Identification (multi-label)
6. Exploit Prediction (multi-label)
7. Threat Group Prediction (multi-label)

Also includes filtering by file_type, CAPA availability, and more.

Usage:
    # As a module
    from ember2024_parquet_loader import load_detection, load_family, load_multilabel

    # As a standalone script (prints dataset statistics)
    python ember2024_parquet_loader.py --parquet_dir /path/to/parquet/
"""

import argparse
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import polars as pl


# ============================================================
# Core loader
# ============================================================

FEATURE_COLS = [f"feature_{i:04d}" for i in range(2568)]
TAG_COLUMNS = ["behavior", "file_property", "packer", "exploit", "group"]
IGNORE_TAGS = {"", "win32", "win64", "elf", "linux", "pdf", "apk", "android"}


def load_parquet(
    parquet_dir: str,
    subset: str = "train",
    file_types: Optional[list[str]] = None,
    columns: Optional[list[str]] = None,
) -> pl.DataFrame:
    """
    Load EMBER2024 Parquet file with optional filtering.

    Args:
        parquet_dir: Directory containing Parquet files
        subset: 'train', 'test', or 'challenge'
        file_types: Filter by file types (e.g., ['win32', 'win64', 'dot_net'])
        columns: Specific columns to load (None = all)

    Returns:
        Polars DataFrame
    """
    parquet_path = Path(parquet_dir) / f"ember2024_{subset}.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet file not found: {parquet_path}")

    df = pl.read_parquet(parquet_path, columns=columns)

    if file_types is not None:
        # Normalize file_type comparison (case-insensitive)
        file_types_lower = [ft.lower() for ft in file_types]
        df = df.filter(pl.col("file_type").str.to_lowercase().is_in(file_types_lower))

    return df


def extract_features(df: pl.DataFrame) -> np.ndarray:
    """Extract feature matrix from DataFrame."""
    available_feature_cols = [c for c in FEATURE_COLS if c in df.columns]
    return df.select(available_feature_cols).to_numpy().astype(np.float32)


# ============================================================
# Task 1: Malware Detection (binary)
# ============================================================

def load_detection(
    parquet_dir: str,
    subset: str = "train",
    file_types: Optional[list[str]] = None,
) -> tuple[np.ndarray, np.ndarray, pl.DataFrame]:
    """
    Load data for malware detection (binary classification).
    Equivalent to: thrember.create_vectorized_features(path, label_type="label")

    Returns:
        X: Feature matrix (N, 2568)
        y: Binary labels (N,) - 0=benign, 1=malware
        meta: DataFrame with metadata columns
    """
    df = load_parquet(parquet_dir, subset, file_types)
    X = extract_features(df)
    y = df["label"].to_numpy().astype(np.int32)
    meta = df.select([c for c in df.columns if not c.startswith("feature_")])
    return X, y, meta


# ============================================================
# Task 2: Family Classification (multiclass)
# ============================================================

def load_family(
    parquet_dir: str,
    subset: str = "train",
    file_types: Optional[list[str]] = None,
    class_min: int = 10,
    label_map: Optional[dict] = None,
) -> tuple[np.ndarray, np.ndarray, dict, pl.DataFrame]:
    """
    Load data for family classification.
    Equivalent to: thrember.create_vectorized_features(path, label_type="family", class_min=10)

    Args:
        parquet_dir: Parquet directory
        subset: 'train' or 'test'
        file_types: Optional file type filter
        class_min: Minimum instances for a family to be included
        label_map: Pre-built label_map (for test set, use train's map)

    Returns:
        X: Feature matrix (N, 2568) - only samples with valid family
        y: Integer family labels (N,) - mapped via label_map
        label_map: Dict {family_name: integer_id}
        meta: DataFrame with metadata
    """
    df = load_parquet(parquet_dir, subset, file_types)

    # Build label_map from this subset if not provided
    if label_map is None:
        family_counts = (
            df.filter(pl.col("family").is_not_null())
            .group_by("family")
            .agg(pl.count().alias("count"))
            .filter(pl.col("count") >= class_min)
            .sort("count", descending=True)
        )
        families = family_counts["family"].to_list()
        label_map = {f: i for i, f in enumerate(families)}

    # Filter to samples with valid family in label_map
    valid_families = set(label_map.keys())
    df_labeled = df.filter(
        pl.col("family").is_not_null() & pl.col("family").is_in(list(valid_families))
    )

    X = extract_features(df_labeled)
    y = np.array([label_map[f] for f in df_labeled["family"].to_list()], dtype=np.int32)
    meta = df_labeled.select([c for c in df_labeled.columns if not c.startswith("feature_")])

    return X, y, label_map, meta


# ============================================================
# Task 3-7: Multi-label Classification
# ============================================================

def load_multilabel(
    parquet_dir: str,
    tag_column: str,
    subset: str = "train",
    file_types: Optional[list[str]] = None,
    class_min: int = 10,
    vocab: Optional[list[str]] = None,
) -> tuple[np.ndarray, np.ndarray, list[str], pl.DataFrame]:
    """
    Load data for multi-label classification tasks.
    Equivalent to: thrember.create_vectorized_features(path, label_type=tag_column)

    Args:
        parquet_dir: Parquet directory
        tag_column: One of 'behavior', 'file_property', 'packer', 'exploit', 'group'
        subset: 'train' or 'test'
        file_types: Optional file type filter
        class_min: Minimum instances for a tag to be included
        vocab: Pre-built vocabulary (for test set, use train's vocab)

    Returns:
        X: Feature matrix (N, 2568) - only samples with at least one valid tag
        y: Multi-label matrix (N, V) - binary, V = vocabulary size
        vocab: List of tag names (ordered by index)
        meta: DataFrame with metadata
    """
    if tag_column not in TAG_COLUMNS:
        raise ValueError(f"Invalid tag_column '{tag_column}'. Must be one of {TAG_COLUMNS}")

    df = load_parquet(parquet_dir, subset, file_types)

    # Build vocabulary if not provided
    if vocab is None:
        tag_counts = (
            df.select(tag_column)
            .explode(tag_column)
            .filter(~pl.col(tag_column).is_in(list(IGNORE_TAGS)) & pl.col(tag_column).is_not_null())
            .group_by(tag_column)
            .agg(pl.count().alias("count"))
            .filter(pl.col("count") >= class_min)
            .sort("count", descending=True)
        )
        vocab = tag_counts[tag_column].to_list()

    # Filter to samples that have at least one valid tag
    valid_tags = set(vocab)
    tag_to_idx = {t: i for i, t in enumerate(vocab)}

    # Check which rows have at least one valid tag
    has_valid_tag = []
    all_tags = df[tag_column].to_list()
    for tags in all_tags:
        if tags and any(t in valid_tags for t in tags):
            has_valid_tag.append(True)
        else:
            has_valid_tag.append(False)

    mask = np.array(has_valid_tag)
    df_labeled = df.filter(pl.Series(mask))

    X = extract_features(df_labeled)

    # Build multi-label matrix
    y = np.zeros((len(df_labeled), len(vocab)), dtype=np.int32)
    for row_idx, tags in enumerate(df_labeled[tag_column].to_list()):
        if tags:
            for t in tags:
                if t in tag_to_idx:
                    y[row_idx, tag_to_idx[t]] = 1

    meta = df_labeled.select([c for c in df_labeled.columns if not c.startswith("feature_")])

    return X, y, vocab, meta


# ============================================================
# Mixed challenge evaluation helper
# ============================================================

def load_challenge_mixed(
    parquet_dir: str,
    file_types: Optional[list[str]] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pl.DataFrame, pl.DataFrame]:
    """
    Load challenge malware + test benign for mixed evaluation.

    Returns:
        X_test_benign, y_test_benign: Test set benign samples
        X_challenge, y_challenge: Challenge set (all malware)
        meta_test_benign, meta_challenge: Metadata DataFrames
    """
    # Load test benign
    df_test = load_parquet(parquet_dir, "test", file_types)
    df_test_benign = df_test.filter(pl.col("label") == 0)
    X_test_benign = extract_features(df_test_benign)
    y_test_benign = df_test_benign["label"].to_numpy().astype(np.int32)

    # Load challenge (all malware)
    df_challenge = load_parquet(parquet_dir, "challenge", file_types)
    X_challenge = extract_features(df_challenge)
    y_challenge = df_challenge["label"].to_numpy().astype(np.int32)

    meta_test_benign = df_test_benign.select([c for c in df_test_benign.columns if not c.startswith("feature_")])
    meta_challenge = df_challenge.select([c for c in df_challenge.columns if not c.startswith("feature_")])

    return X_test_benign, y_test_benign, X_challenge, y_challenge, meta_test_benign, meta_challenge


# ============================================================
# Statistics
# ============================================================

def print_dataset_stats(parquet_dir: str) -> None:
    """Print comprehensive statistics about the Parquet dataset."""

    for subset in ["train", "test", "challenge"]:
        parquet_path = Path(parquet_dir) / f"ember2024_{subset}.parquet"
        if not parquet_path.exists():
            print(f"\n[SKIP] {subset}: file not found")
            continue

        # Load metadata columns only (fast)
        meta_cols = [c for c in pl.read_parquet_schema(parquet_path).keys() if not c.startswith("feature_")]
        df = pl.read_parquet(parquet_path, columns=meta_cols)

        print(f"\n{'='*60}")
        print(f"Subset: {subset} ({len(df):,} samples)")
        print(f"{'='*60}")

        # Label distribution
        label_counts = df.group_by("label").count().sort("label")
        print(f"\nLabel distribution:")
        for row in label_counts.iter_rows():
            label_name = "benign" if row[0] == 0 else "malware"
            print(f"  {label_name} (label={row[0]}): {row[1]:,}")

        # File type distribution
        ft_counts = df.group_by("file_type").count().sort("count", descending=True)
        print(f"\nFile type distribution:")
        for row in ft_counts.iter_rows():
            print(f"  {row[0]}: {row[1]:,}")

        # Family coverage
        n_with_family = df.filter(pl.col("family").is_not_null()).height
        n_unique_families = df.filter(pl.col("family").is_not_null())["family"].n_unique()
        print(f"\nFamily: {n_with_family:,} labeled ({100*n_with_family/len(df):.1f}%), "
              f"{n_unique_families:,} unique families")

        # ClarAVy tag coverage
        for tag_col in TAG_COLUMNS:
            n_with_tags = df.filter(pl.col(tag_col).list.len() > 0).height
            if n_with_tags > 0:
                n_unique = df.select(tag_col).explode(tag_col).filter(
                    pl.col(tag_col).is_not_null()
                )[tag_col].n_unique()
                print(f"  {tag_col}: {n_with_tags:,} samples ({100*n_with_tags/len(df):.1f}%), "
                      f"{n_unique:,} unique tags")
            else:
                print(f"  {tag_col}: 0 samples")

        # CAPA coverage
        n_with_capa = df.filter(pl.col("n_caps") > 0).height
        print(f"\nCAPA: {n_with_capa:,} samples ({100*n_with_capa/len(df):.1f}%)")
        if n_with_capa > 0:
            capa_stats = df.filter(pl.col("n_caps") > 0).select(
                pl.col("n_caps").mean().alias("mean_caps"),
                pl.col("n_ttps").mean().alias("mean_ttps"),
                pl.col("n_mbc").mean().alias("mean_mbc"),
            )
            print(f"  Mean caps: {capa_stats['mean_caps'][0]:.1f}, "
                  f"Mean ttps: {capa_stats['mean_ttps'][0]:.1f}, "
                  f"Mean mbc: {capa_stats['mean_mbc'][0]:.1f}")

        del df


# ============================================================
# Main (standalone usage)
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="EMBER2024 Parquet data loader utilities")
    parser.add_argument("--parquet_dir", type=str, required=True, help="Directory with Parquet files")
    parser.add_argument("--stats", action="store_true", help="Print dataset statistics")
    parser.add_argument("--demo", action="store_true", help="Run demo loading for all tasks")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    if args.stats:
        print_dataset_stats(args.parquet_dir)

    if args.demo:
        print("\n" + "=" * 60)
        print("DEMO: Loading data for all 7 tasks")
        print("=" * 60)

        # Task 1: Detection
        print("\n--- Task 1: Malware Detection ---")
        X, y, meta = load_detection(args.parquet_dir, "train", file_types=["win32", "win64", "dot_net"])
        print(f"  X: {X.shape}, y: {y.shape}, benign: {(y==0).sum():,}, malware: {(y==1).sum():,}")

        # Task 2: Family Classification
        print("\n--- Task 2: Family Classification ---")
        X, y, label_map, meta = load_family(args.parquet_dir, "train", class_min=10)
        print(f"  X: {X.shape}, y: {y.shape}, families: {len(label_map)}")

        # Task 3-7: Multi-label
        for tag in TAG_COLUMNS:
            print(f"\n--- Task: {tag.replace('_', ' ').title()} Prediction ---")
            X, y, vocab, meta = load_multilabel(args.parquet_dir, tag, "train", class_min=10)
            print(f"  X: {X.shape}, y: {y.shape}, vocab: {len(vocab)}, "
                  f"positive rate: {y.sum()/(y.shape[0]*y.shape[1])*100:.2f}%")

        # Challenge evaluation
        print("\n--- Challenge Mixed Evaluation Setup ---")
        X_tb, y_tb, X_ch, y_ch, _, _ = load_challenge_mixed(
            args.parquet_dir, file_types=["win32", "win64", "dot_net"]
        )
        print(f"  Test benign: {X_tb.shape[0]:,}, Challenge malware: {X_ch.shape[0]:,}")


if __name__ == "__main__":
    main()
