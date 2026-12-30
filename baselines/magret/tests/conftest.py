"""Tests that read the SICO texts are skipped until `python -m magret.download_data` has fetched them."""
import pytest

from magret.config import RAW_DIR

NEED_DATA = {"test_split_sizes", "test_ids_unique_and_stable", "test_squad_prompt_is_30_word_prefix", "test_generation_loop_is_resumable",
             "test_closed_models_are_disabled_and_test_split_is_capped", "test_training_pipeline_end_to_end", "test_features_and_analysis",
             "test_incomplete_model_is_excluded"}


def pytest_collection_modifyitems(items):
    if not (RAW_DIR / "squad" / "test.tsv").exists():
        for item in items:
            if item.originalname in NEED_DATA:
                item.add_marker(pytest.mark.skip(reason="needs `python -m magret.download_data`"))
