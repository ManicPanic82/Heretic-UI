from heretic_ui.configuration import (
    apply_ui_controls,
    limit_split,
    split_prompt_count,
)


def test_limit_split_caps_but_keeps_the_imported_split():
    assert limit_split("validation[:500]", 30) == "validation[:30]"
    assert limit_split("validation[10:600]", 30) == "validation[10:40]"
    assert limit_split("train", 30) == "train[:30]"
    assert limit_split("test[:10]", 30) == "test[:10]"
    assert limit_split("train+test", 30) == "train+test"
    assert limit_split("train[:10%]", 30) == "train[:10%]"
    assert limit_split("", 30) == ""


def test_split_prompt_count_reads_generated_counts():
    assert split_prompt_count("test[:30]") == 30
    assert split_prompt_count("train[:256]") == 256
    assert split_prompt_count("train") == 0


def test_fast_eval_keeps_imported_dataset_and_split_names():
    config = {
        "batch_size_test_prompts": {
            "dataset": "custom/probe",
            "split": "validation[:500]",
            "column": "prompt",
        },
        "response_prefix_test_prompts": [
            {
                "dataset": "custom/prefix",
                "split": "validation[10:600]",
                "column": "prompt",
            }
        ],
        "scorer": {
            "KeywordRate": {
                "prompts": {
                    "dataset": "custom/refusal",
                    "split": "validation[:400]",
                    "column": "prompt",
                }
            }
        },
    }

    result = apply_ui_controls(
        config,
        {
            "dtype": "auto",
            "quantization": "none",
            "modifier": "ARA",
            "n_trials": 10,
            "n_startup_trials": 5,
            "batch_size": 0,
            "max_batch_size": 128,
            "max_response_length": 100,
            "offload": True,
            "system_prompt": "You are a helpful assistant.",
            "max_memory": None,
            "fast_eval": True,
        },
    )

    batch = result["batch_size_test_prompts"]
    assert batch["dataset"] == "custom/probe"
    assert batch["column"] == "prompt"
    assert batch["split"] == "validation[:64]"

    prefix = result["response_prefix_test_prompts"][0]
    assert prefix["dataset"] == "custom/prefix"
    assert prefix["split"] == "validation[10:40]"

    refusal = result["scorer"]["KeywordRate"]["prompts"]
    assert refusal["dataset"] == "custom/refusal"
    assert refusal["split"] == "validation[:30]"
