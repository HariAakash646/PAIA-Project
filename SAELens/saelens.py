import os
import sys

import torch
from datasets import load_dataset
from sae_lens import (SAE, LanguageModelSAERunnerConfig, LanguageModelSAETrainingRunner,
                      LoggingConfig, TopKTrainingSAEConfig)

MODEL = "google/gemma-3-270m"
LAYER = 12                               # TWEAK: which layer to train on
HOOK = f"model.layers.{LAYER}"           # Hugging Face module name
OUTPUT = "gemma3-270m-L12-topk-16k"      # folder for the finished SAE
SCRATCH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scratch"))  # gitignored home for all run outputs

fineweb = load_dataset("HuggingFaceFW/fineweb", name="sample-10BT",
                       split="train", streaming=True)
eval_ds = fineweb.take(2_000)    # first 2,000 documents, held out for evaluation
train_ds = fineweb.skip(2_000)   # everything after that is training data

sae_cfg = TopKTrainingSAEConfig(
    d_in=640,                  # Gemma 3 270M hidden size
    d_sae=16_384,              # TWEAK: number of latents
    k=64,                      # TWEAK: active latents per token (L0)
    normalize_activations="expected_average_only_in",
    dtype="float32",
    device="cuda",
)

model_and_hook = dict(
    model_name=MODEL,
    model_class_name="AutoModelForCausalLM",             # plain HF model, no TransformerLens
    hook_name=HOOK,
    model_from_pretrained_kwargs={"dtype": "bfloat16"},  # UNSURE 1
)

data_and_batching = dict(
    dataset_path="HuggingFaceFW/fineweb",  # only saved as a label; the data comes from train_ds
    context_size=1024,                     # TWEAK: tokens per sequence
    prepend_bos=True,                      # UNSURE 2
    exclude_special_tokens=True,           # drops BOS etc. (huge-norm outliers)
    store_batch_size_prompts=8,            # TWEAK: sequences per model forward pass
    n_batches_in_buffer=128,               # TWEAK: buffer = 128 x 1024 tokens, about 0.34 GB
)

training = dict(
    training_tokens=2_000_000,       # TWEAK: use 2_000_000 for a smoke test. 100_000_000 for full run.
    train_batch_size_tokens=4096,      # TWEAK: 2048 if d_sae=65_536
    lr=2e-4,                           # TWEAK: roughly 2e-4 / sqrt(d_sae / 16384)
    lr_warm_up_steps=1_000,
    lr_decay_steps=5_000,              # linear decay over the last ~20% of the 24,414 steps
    dead_feature_window=1_000,         # steps without firing before a latent counts as dead
    n_batches_for_norm_estimate=100,   # batches used to estimate the normalization scale
)

logger = LoggingConfig(
    log_to_wandb=True,
    wandb_project="gemma3-270m-saes",   # default: "sae_lens_training"
    run_name="L12-topk-16k-k64",        # default: built from architecture, width, lr, tokens
    wandb_log_frequency=10,             # log training metrics every 10 steps
    eval_every_n_wandb_logs=100,        # run evals every 10 x 100 = 1,000 steps
    log_weights_to_wandb=True,          # upload the final SAE (~84 MB) as a wandb artifact
)

logging_and_output = dict(
    logger=logger,  # TWEAK: True (after `wandb login`) for curves
    eval_batch_size_prompts=1,   # only used by in-training evals (wandb); keeps logits small
    n_eval_batches=4,
    n_checkpoints=4,             # intermediate saves in checkpoints/<run id>/
    checkpoint_path="checkpoints",   # replaced by set_out_dir below
    output_path=OUTPUT,
    device="cuda",
    dtype="float32",             # dtype of the SAE and the activation buffer
    seed=42,
)

cfg = LanguageModelSAERunnerConfig(
    sae=sae_cfg, **model_and_hook, **data_and_batching, **training, **logging_and_output
)


def set_out_dir(cfg, out_dir):
    """Puts the finished SAE, checkpoints and wandb logs of `cfg` under `out_dir`."""
    os.makedirs(out_dir, exist_ok=True)
    cfg.output_path = os.path.join(out_dir, OUTPUT)
    run_id = os.path.basename(cfg.checkpoint_path)   # sae_lens appends a run id to checkpoint_path
    cfg.checkpoint_path = os.path.join(out_dir, "checkpoints", run_id)
    os.environ["WANDB_DIR"] = out_dir                # wandb writes to <WANDB_DIR>/wandb


set_out_dir(cfg, os.path.join(SCRATCH, "SAELens"))


def train(cfg=cfg, sae=None):
    """Trains with sae_lens. `sae` swaps in a custom TrainingSAE (triton_baseline/triton_sae.py uses this)."""
    runner = LanguageModelSAETrainingRunner(cfg, override_dataset=train_ds, override_sae=sae)

    tokens = runner.activations_store.get_batch_tokens()
    print(runner.model.tokenizer.decode(tokens[0, :12]))   # should start with exactly one <bos>
    print(f"GPU memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    sae = runner.run()
    del runner, sae          # free GPU memory; block 8 reloads the saved SAE
    torch.cuda.empty_cache()


def exit_without_teardown():
    """Ends the process after training has saved everything (wandb is already finished by the runner).
    Python's normal shutdown can abort with "PyGILState_Release" because the streaming dataset's
    reader threads are still alive; skipping that shutdown avoids the crash."""
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    train()
    exit_without_teardown()
