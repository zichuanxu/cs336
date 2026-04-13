import json
import os
import random
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb
from torch.utils.data import DataLoader, Dataset
from tqdm import trange
from transformers import AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase
from vllm import SamplingParams

from cs336_alignment.algs.utils import (
	REWARD_FN_MAP,
	get_response_log_probs,
	log_generation,
	masked_mean,
	tokenize_prompt_and_output,
)
from cs336_alignment.base_config import BaseConfig
from cs336_alignment.eval import evaluate_responses
from cs336_alignment.lr import update_learning_rate
from cs336_alignment.utils import (
	clear_memory,
	cycle_dataloader,
	get_ctx,
	load_dataset,
	print_color,
	print_rich_dict,
	to_float,
)
from cs336_alignment.vllm_utils import load_policy_into_vllm_instance


@dataclass
class DPOTrainConfig(BaseConfig):
	# Training hyperparameters
	total_training_steps: int = 500
	batch_size: int = 4
	gradient_accumulation_steps: int = 64

	# DPO hyperparameters
	beta: float = 0.1

	# Reference model
	reference_model_name: str = ""

	# Optimizer hyperparameters
	betas: tuple = field(default=(0.9, 0.98))
	weight_decay: float = 1e-5
	max_lr: float = 5e-6
	max_grad_norm: float = 1.0

	# Other training options
	mixed_precision_training: bool = True

	checkpoint_dir: str = "./checkpoints"
	eval_steps: int = 25
	seed: int = 42

	reward_fn: str = "r1_zero_reward_fn"

	# For VLLM sampling during evaluation and response sampling
	sampling_temperature: float = 1.0
	sampling_max_tokens: int = 1024
	sampling_top_p: float = 1.0
	sampling_stop_tokens: list[str] = field(default_factory=lambda: ["</answer>"])

	def __post_init__(self):
		self.run_name = (
			f"dpo_dataset({self.dataset_name})_prompt({self.prompt_template_path.split('/')[-1]})"
			f"_beta({self.beta})"
		)


def _extract_preference_row(
	row: dict,
	prompt_template: str | None = None,
) -> tuple[str, str, str]:
	if "prompt" in row and isinstance(row["prompt"], str):
		prompt = row["prompt"]
	elif "question" in row and isinstance(row["question"], str):
		question = row["question"]
		prompt = prompt_template.format(question=question) if prompt_template is not None else question
	else:
		raise ValueError("Preference row must contain either `prompt` or `question`.")

	chosen = row.get("chosen") or row.get("response_chosen") or row.get("preferred")
	rejected = row.get("rejected") or row.get("response_rejected") or row.get("dispreferred")

	if not isinstance(chosen, str) or not isinstance(rejected, str):
		raise ValueError("Preference row must contain string fields for chosen and rejected responses.")

	return prompt, chosen, rejected


class DPOPreferenceDataset(Dataset):
	def __init__(
		self,
		prompts: list[str],
		chosen_responses: list[str],
		rejected_responses: list[str],
	):
		assert len(prompts) == len(chosen_responses) == len(rejected_responses), (
			"prompts/chosen_responses/rejected_responses must have the same length"
		)
		self.prompts = prompts
		self.chosen_responses = chosen_responses
		self.rejected_responses = rejected_responses

	def __len__(self):
		return len(self.prompts)

	def __getitem__(self, idx: int):
		return self.prompts[idx], self.chosen_responses[idx], self.rejected_responses[idx]

	@classmethod
	def load_from_disk(cls, path: str, prompt_template_path: str | None = None) -> "DPOPreferenceDataset":
		prompt_template = None
		if prompt_template_path:
			with open(prompt_template_path, "r", encoding="utf-8") as f:
				prompt_template = f.read().strip()

		prompts: list[str] = []
		chosen_responses: list[str] = []
		rejected_responses: list[str] = []

		with open(path, "r", encoding="utf-8") as f:
			for line in f:
				row = json.loads(line)
				prompt, chosen, rejected = _extract_preference_row(row, prompt_template)
				prompts.append(prompt)
				chosen_responses.append(chosen)
				rejected_responses.append(rejected)

		return cls(
			prompts=prompts,
			chosen_responses=chosen_responses,
			rejected_responses=rejected_responses,
		)


def dpo_collate_fn(batch, tokenizer: PreTrainedTokenizerBase) -> dict[str, torch.Tensor]:
	prompts, chosen_responses, rejected_responses = zip(*batch)

	chosen = tokenize_prompt_and_output(
		prompt_strs=list(prompts),
		output_strs=list(chosen_responses),
		tokenizer=tokenizer,
	)
	rejected = tokenize_prompt_and_output(
		prompt_strs=list(prompts),
		output_strs=list(rejected_responses),
		tokenizer=tokenizer,
	)

	return {
		"chosen_input_ids": chosen["input_ids"],
		"chosen_labels": chosen["labels"],
		"chosen_response_mask": chosen["response_mask"],
		"rejected_input_ids": rejected["input_ids"],
		"rejected_labels": rejected["labels"],
		"rejected_response_mask": rejected["response_mask"],
	}


def _sequence_response_log_probs(log_probs: torch.Tensor, response_mask: torch.Tensor) -> torch.Tensor:
	mask_f = response_mask.type_as(log_probs)
	return (log_probs * mask_f).sum(dim=-1)


def compute_dpo_loss_from_log_probs(
	policy_chosen_log_probs: torch.Tensor,
	policy_rejected_log_probs: torch.Tensor,
	ref_chosen_log_probs: torch.Tensor,
	ref_rejected_log_probs: torch.Tensor,
	chosen_response_mask: torch.Tensor,
	rejected_response_mask: torch.Tensor,
	beta: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
	pi_chosen = _sequence_response_log_probs(policy_chosen_log_probs, chosen_response_mask)
	pi_rejected = _sequence_response_log_probs(policy_rejected_log_probs, rejected_response_mask)
	ref_chosen = _sequence_response_log_probs(ref_chosen_log_probs, chosen_response_mask)
	ref_rejected = _sequence_response_log_probs(ref_rejected_log_probs, rejected_response_mask)

	policy_logratios = pi_chosen - pi_rejected
	ref_logratios = ref_chosen - ref_rejected
	logits = beta * (policy_logratios - ref_logratios)

	# Per-example DPO loss: -log sigma(beta * ((log pi_c - log pi_r) - (log pi_ref_c - log pi_ref_r)))
	loss = -F.logsigmoid(logits)

	metadata = {
		"logits": logits.detach(),
		"policy_logratios": policy_logratios.detach(),
		"ref_logratios": ref_logratios.detach(),
		"chosen_rewards": (beta * (pi_chosen - ref_chosen)).detach(),
		"rejected_rewards": (beta * (pi_rejected - ref_rejected)).detach(),
	}
	return loss, metadata


def compute_per_instance_dpo_loss(
	lm: torch.nn.Module,
	lm_ref: torch.nn.Module,
	tokenizer: PreTrainedTokenizerBase,
	beta: float,
	prompt: str,
	response_chosen: str,
	response_rejected: str,
) -> torch.Tensor:
	device = next(lm.parameters()).device

	chosen_tok = tokenize_prompt_and_output(
		prompt_strs=[prompt],
		output_strs=[response_chosen],
		tokenizer=tokenizer,
	)
	rejected_tok = tokenize_prompt_and_output(
		prompt_strs=[prompt],
		output_strs=[response_rejected],
		tokenizer=tokenizer,
	)

	with torch.no_grad():
		pi_chosen = get_response_log_probs(
			lm,
			input_ids=chosen_tok["input_ids"].to(device),
			labels=chosen_tok["labels"].to(device),
			return_token_entropy=False,
		)["log_probs"]
		pi_rejected = get_response_log_probs(
			lm,
			input_ids=rejected_tok["input_ids"].to(device),
			labels=rejected_tok["labels"].to(device),
			return_token_entropy=False,
		)["log_probs"]
		ref_chosen = get_response_log_probs(
			lm_ref,
			input_ids=chosen_tok["input_ids"].to(device),
			labels=chosen_tok["labels"].to(device),
			return_token_entropy=False,
		)["log_probs"]
		ref_rejected = get_response_log_probs(
			lm_ref,
			input_ids=rejected_tok["input_ids"].to(device),
			labels=rejected_tok["labels"].to(device),
			return_token_entropy=False,
		)["log_probs"]

		loss, _ = compute_dpo_loss_from_log_probs(
			policy_chosen_log_probs=pi_chosen,
			policy_rejected_log_probs=pi_rejected,
			ref_chosen_log_probs=ref_chosen,
			ref_rejected_log_probs=ref_rejected,
			chosen_response_mask=chosen_tok["response_mask"].to(device),
			rejected_response_mask=rejected_tok["response_mask"].to(device),
			beta=beta,
		)

	return loss.squeeze(0).cpu()


def dpo_microbatch_train_step(
	policy_chosen_log_probs: torch.Tensor,
	policy_rejected_log_probs: torch.Tensor,
	ref_chosen_log_probs: torch.Tensor,
	ref_rejected_log_probs: torch.Tensor,
	chosen_response_mask: torch.Tensor,
	rejected_response_mask: torch.Tensor,
	beta: float,
	gradient_accumulation_steps: int,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
	loss, metadata = compute_dpo_loss_from_log_probs(
		policy_chosen_log_probs=policy_chosen_log_probs,
		policy_rejected_log_probs=policy_rejected_log_probs,
		ref_chosen_log_probs=ref_chosen_log_probs,
		ref_rejected_log_probs=ref_rejected_log_probs,
		chosen_response_mask=chosen_response_mask,
		rejected_response_mask=rejected_response_mask,
		beta=beta,
	)

	micro_loss = loss.mean() / gradient_accumulation_steps
	micro_loss.backward()

	return micro_loss.detach(), metadata


class DPOTrainer:
	def __init__(
		self,
		model: PreTrainedModel,
		model_ref: PreTrainedModel,
		train_config: DPOTrainConfig,
		device: torch.device,
		dataset_dir_base: str = "./data/pre-processed",
	):
		self.model = model
		self.model_ref = model_ref
		self.device = device
		self.train_config = train_config

		self.tokenizer = AutoTokenizer.from_pretrained(
			pretrained_model_name_or_path=train_config.model_name,
			use_fast=True,
		)

		self.optimizer = torch.optim.AdamW(
			self.model.parameters(),
			betas=train_config.betas,
			lr=self.train_config.max_lr,
			weight_decay=self.train_config.weight_decay,
		)

		self.ctx = get_ctx(
			use_mixed=self.train_config.mixed_precision_training,
			device=device,
		)

		dataset_dir = os.path.join(dataset_dir_base, train_config.dataset_name)
		train_path = os.path.join(dataset_dir, "train.jsonl")
		test_path = os.path.join(dataset_dir, "test.jsonl")

		train_dataset = DPOPreferenceDataset.load_from_disk(
			path=train_path,
			prompt_template_path=train_config.prompt_template_path,
		)

		self.train_dataloader = cycle_dataloader(
			DataLoader(
				train_dataset,
				batch_size=self.train_config.batch_size,
				shuffle=True,
				collate_fn=lambda b: dpo_collate_fn(b, self.tokenizer),
				drop_last=False,
			)
		)

		# Best-effort eval data loading.
		# If test.jsonl has question/cot/answer format, we can run existing evaluation flow.
		self.test_prompts: list[str] = []
		self.test_true_answers: list[str] = []
		if os.path.exists(test_path):
			try:
				test_prompts, _, test_answers = load_dataset(
					test_path,
					prompt_template_path=self.train_config.prompt_template_path,
				)
				self.test_prompts = test_prompts
				self.test_true_answers = test_answers
			except Exception:
				print_color(
					"DPO test split is not in QA format (question/cot/answer); skipping evaluate_responses.",
					color="yellow",
				)

		self.checkpoint_path = os.path.join(
			train_config.checkpoint_dir,
			f"dpo_{train_config.model_name.split('/')[-1]}_{train_config.dataset_name}",
		)
		os.makedirs(self.checkpoint_path, exist_ok=True)
		train_config.to_json(
			os.path.join(self.checkpoint_path, "train_config.json"),
		)

		self.sampling_params = SamplingParams(
			temperature=self.train_config.sampling_temperature,
			max_tokens=self.train_config.sampling_max_tokens,
			top_p=self.train_config.sampling_top_p,
			include_stop_str_in_output=True,
			stop=self.train_config.sampling_stop_tokens,
		)

		self.reward_fn = REWARD_FN_MAP[self.train_config.reward_fn]
		self.cur_step = 0

		self.model_ref.eval()
		for p in self.model_ref.parameters():
			p.requires_grad = False

	@torch.no_grad()
	def evaluate(self, vllm=None):
		if len(self.test_prompts) == 0:
			print_color("No QA-formatted test split found for DPO evaluation.", color="yellow")
			return {}

		print_color(f"Evaluating DPO model on test dataset at step {self.cur_step}", color="magenta")

		overview = evaluate_responses(
			vllm=vllm,
			prompts=self.test_prompts,
			answers=self.test_true_answers,
			sampling_params=self.sampling_params,
		)

		print_color("Evaluation Overview", color="magenta")
		print_rich_dict(overview)
		return overview

	@torch.no_grad()
	def sample_responses(self, vllm=None, num_samples: int = 5):
		if len(self.test_prompts) == 0:
			print_color("No QA-formatted test split found for DPO sampling.", color="yellow")
			return

		print_color(f"Sampling {num_samples} responses from DPO model...", color="cyan")
		index = random.sample(range(len(self.test_prompts)), k=min(num_samples, len(self.test_prompts)))
		prompts = [self.test_prompts[i] for i in index]
		true_answers = [self.test_true_answers[i] for i in index]

		out = log_generation(
			prompts=prompts,
			true_answers=true_answers,
			reward_fn=self.reward_fn,
			model=self.model,
			tokenizer=self.tokenizer,
			vllm=vllm,
			sampling_params=self.sampling_params,
		)
		print_rich_dict(out)

	def train_step(self) -> dict[str, float]:
		batch_loss = 0.0
		margin_avg = 0.0
		chosen_reward_avg = 0.0
		rejected_reward_avg = 0.0

		for _ in trange(
			self.train_config.gradient_accumulation_steps,
			desc="micro-batches",
			leave=False,
		):
			micro_batch = next(self.train_dataloader)
			chosen_input_ids = micro_batch["chosen_input_ids"].to(self.device, non_blocking=True)
			chosen_labels = micro_batch["chosen_labels"].to(self.device, non_blocking=True)
			chosen_mask = micro_batch["chosen_response_mask"].to(self.device, non_blocking=True)

			rejected_input_ids = micro_batch["rejected_input_ids"].to(self.device, non_blocking=True)
			rejected_labels = micro_batch["rejected_labels"].to(self.device, non_blocking=True)
			rejected_mask = micro_batch["rejected_response_mask"].to(self.device, non_blocking=True)

			with self.ctx:
				policy_chosen = get_response_log_probs(
					self.model,
					input_ids=chosen_input_ids,
					labels=chosen_labels,
					return_token_entropy=False,
				)["log_probs"]
				policy_rejected = get_response_log_probs(
					self.model,
					input_ids=rejected_input_ids,
					labels=rejected_labels,
					return_token_entropy=False,
				)["log_probs"]

			with torch.no_grad():
				ref_chosen = get_response_log_probs(
					self.model_ref,
					input_ids=chosen_input_ids,
					labels=chosen_labels,
					return_token_entropy=False,
				)["log_probs"]
				ref_rejected = get_response_log_probs(
					self.model_ref,
					input_ids=rejected_input_ids,
					labels=rejected_labels,
					return_token_entropy=False,
				)["log_probs"]

			micro_loss, metadata = dpo_microbatch_train_step(
				policy_chosen_log_probs=policy_chosen,
				policy_rejected_log_probs=policy_rejected,
				ref_chosen_log_probs=ref_chosen,
				ref_rejected_log_probs=ref_rejected,
				chosen_response_mask=chosen_mask,
				rejected_response_mask=rejected_mask,
				beta=self.train_config.beta,
				gradient_accumulation_steps=self.train_config.gradient_accumulation_steps,
			)

			batch_loss += to_float(micro_loss)
			margin_avg += to_float(metadata["logits"].mean()) / self.train_config.gradient_accumulation_steps
			chosen_reward_avg += (
				to_float(metadata["chosen_rewards"].mean()) / self.train_config.gradient_accumulation_steps
			)
			rejected_reward_avg += (
				to_float(metadata["rejected_rewards"].mean()) / self.train_config.gradient_accumulation_steps
			)

		grad_norm = nn.utils.clip_grad_norm_(self.model.parameters(), self.train_config.max_grad_norm)
		update_learning_rate(
			optimizer=self.optimizer,
			step=self.cur_step,
			total_steps=self.train_config.total_training_steps,
			max_lr=self.train_config.max_lr,
		)
		self.optimizer.step()
		self.optimizer.zero_grad(set_to_none=True)

		clear_memory()
		return {
			"train/loss": batch_loss,
			"train/reward_margin": margin_avg,
			"train/chosen_reward": chosen_reward_avg,
			"train/rejected_reward": rejected_reward_avg,
			"train/grad_norm": to_float(grad_norm),
		}

	def train(self, vllm=None):
		print_color("||" + "=" * 80, color="green")
		print_color("||Starting DPO training...", color="green")
		print_color("||Training on dataset: " + self.train_config.dataset_name, color="green")
		print_color(
			"||Total training steps: "
			+ str(self.train_config.total_training_steps)
			+ " | Batch size: "
			+ str(self.train_config.batch_size)
			+ " | Gradient accumulation steps: "
			+ str(self.train_config.gradient_accumulation_steps),
			color="green",
		)
		print_color("||" + "=" * 80, color="green")

		for step in range(self.train_config.total_training_steps):
			self.model.train()
			self.cur_step = step + 1

			print_color(
				f"Starting DPO step {self.cur_step}/{self.train_config.total_training_steps}",
				color="yellow",
			)

			log_dict = self.train_step()

			print_color(
				f"DPO step {self.cur_step}/{self.train_config.total_training_steps}, loss: {log_dict['train/loss']:.4f}",
				color="green",
			)

			if self.cur_step % self.train_config.eval_steps == 0 and vllm is not None:
				clear_memory()
				load_policy_into_vllm_instance(self.model, vllm)

				self.sample_responses(vllm=vllm, num_samples=3)
				out = self.evaluate(vllm=vllm)
				if len(out) > 0:
					log_dict["eval/answer_accuracy"] = out["answer_accuracy"]
					log_dict["eval/answer_correct"] = out["answer_correct"]
					log_dict["eval/format_correct"] = out["format_correct"]
					log_dict["eval/formatted_but_answer_wrong"] = out["formatted_but_answer_wrong"]
					log_dict["eval/reward_1"] = out["reward_1"]

			if self.train_config.wandb_logging:
				wandb.log(log_dict, step=self.cur_step)
