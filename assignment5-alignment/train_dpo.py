import logging
import os

import dotenv
import fire
import torch
from transformers import AutoModelForCausalLM

from cs336_alignment.algs import DPOTrainConfig, DPOTrainer
from cs336_alignment.utils import get_device, print_color, seed_everything
from cs336_alignment.vllm_utils import init_vllm


def main(
    train_config_path: str = "configs/dpo/train_config.json",
    dataset_name: str = "gsm8k",
):
    logging.getLogger("vllm").setLevel(logging.WARNING)
    dotenv.load_dotenv()

    train_config = DPOTrainConfig.from_json(train_config_path)
    train_config.dataset_name = dataset_name
    seed_everything(train_config.seed)

    # init vllm (for periodic eval/sampling)
    vllm_device = get_device(rank=1, verbose=False)
    vllm = init_vllm(
        model_id=train_config.model_name,
        device=str(vllm_device),
        gpu_memory_utilization=0.85,
        seed=train_config.seed,
    )
    print_color(f"Initialized VLLM on {str(vllm_device)}", color="cyan")

    model_device = get_device(rank=0, verbose=False)
    model = AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=train_config.model_name,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="cpu",
    )
    model.to(model_device)
    print_color(f"Loaded policy model to {str(model_device)}", color="cyan")

    reference_model_name = (
        train_config.reference_model_name if len(train_config.reference_model_name) > 0 else train_config.model_name
    )
    model_ref = AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=reference_model_name,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="cpu",
    )
    model_ref.to(model_device)
    print_color(f"Loaded reference model to {str(model_device)}", color="cyan")

    if train_config.wandb_logging:
        import wandb

        wandb_api = os.getenv("WANDB_API_KEY")
        if wandb_api is None:
            raise ValueError("WANDB_API_KEY not found in environment variables.")
        wandb.login(key=wandb_api)
        wandb.init(
            project=train_config.project_name,
            name=train_config.run_name,
            config={
                "train_config": train_config.to_dict(),
            },
        )

    dpo_trainer = DPOTrainer(
        model=model,
        model_ref=model_ref,
        train_config=train_config,
        device=model_device,
    )
    dpo_trainer.train(vllm=vllm)

    print_color("DPO training completed.", color="green")

    if train_config.wandb_logging:
        wandb.finish()


if __name__ == "__main__":
    fire.Fire(main)
