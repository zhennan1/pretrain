import os
import torch
from datasets import load_from_disk, load_dataset
from transformers import (
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen2TokenizerFast,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling
)
from accelerate import Accelerator, InitProcessGroupKwargs
from datetime import timedelta
import wandb

# --- Configuration ---
MODEL_CONFIG = {
    "vocab_size": 151936,
    "hidden_size": 896,
    "intermediate_size": 4864,
    "num_hidden_layers": 24,
    "num_attention_heads": 14,
    "num_key_value_heads": 2,
    "hidden_act": "silu",
    "max_position_embeddings": 1024,
    "initializer_range": 0.02,
    "rms_norm_eps": 1e-6,
    "use_cache": False,
    "tie_word_embeddings": True,
    "rope_theta": 1000000.0,
    "attention_dropout": 0.0,
    "sliding_window": None,
}

# 10B tokens / (1024 batch * 1024 seq) = ~9537 steps
MAX_STEPS = 9537
WARMUP_STEPS = 305
LEARNING_RATE = 3.0e-4

# Paths
RAW_DATA_PATH = "/gpfs-flash/junlab/wanzhennan21/fineweb/sample/10BT"
TOKENIZED_DATA_PATH = "/gpfs-flash/junlab/wanzhennan21/fineweb/sample/10BT_tokenized_qwen"

def main():
    # 0. Initialize Accelerator with a LONG timeout
    # We increase the timeout to 3 hours (10800 seconds) because data processing 
    # on Rank 0 takes ~30 mins, and we don't want Ranks 1-7 to time out waiting.
    timeout_kwargs = InitProcessGroupKwargs(timeout=timedelta(seconds=10800))
    
    accelerator = Accelerator(kwargs_handlers=[timeout_kwargs])

    # 1. Initialize Tokenizer
    try:
        tokenizer = Qwen2TokenizerFast.from_pretrained("/gpfs-flash/junlab/wanzhennan21/Qwen2-0.5B")
    except Exception:
        if accelerator.is_main_process:
            print("Warning: Could not download tokenizer. Ensure internet access or local path.")
        return

    tokenizer.pad_token = tokenizer.eos_token
    # Hack to silence the "Token indices sequence length is longer than..." warning
    tokenizer.model_max_length = 10**12

    # 2. Efficient Data Loading
    if os.path.exists(TOKENIZED_DATA_PATH):
        if accelerator.is_main_process:
            print(f"Loading pre-tokenized dataset from {TOKENIZED_DATA_PATH}...")
        lm_dataset = load_from_disk(TOKENIZED_DATA_PATH)
    else:
        # Only Main Process does the heavy lifting
        if accelerator.is_main_process:
            print(f"Tokenized data not found. Processing raw data from {RAW_DATA_PATH}...")
            print("NOTE: This might take 30+ minutes. Other GPUs will wait patiently.")
            try:
                raw_dataset = load_from_disk(RAW_DATA_PATH)
            except:
                raw_dataset = load_dataset("parquet", data_dir=RAW_DATA_PATH, split="train")

            block_size = 1024
            
            def tokenize_function(examples):
                return tokenizer(examples["text"], return_special_tokens_mask=True)

            def group_texts(examples):
                concatenated = {k: sum(examples[k], []) for k in examples.keys()}
                total_length = len(concatenated[list(examples.keys())[0]])
                if total_length >= block_size:
                    total_length = (total_length // block_size) * block_size
                result = {
                    k: [t[i : i + block_size] for i in range(0, total_length, block_size)]
                    for k, t in concatenated.items()
                }
                result["labels"] = result["input_ids"].copy()
                return result

            # Process
            print("Tokenizing...")
            tokenized = raw_dataset.map(
                tokenize_function, 
                batched=True, 
                remove_columns=raw_dataset.column_names,
                num_proc=os.cpu_count() // 2
            )
            print("Grouping...")
            lm_dataset = tokenized.map(
                group_texts, 
                batched=True, 
                num_proc=os.cpu_count() // 2
            )
            
            print(f"Saving to {TOKENIZED_DATA_PATH}...")
            lm_dataset.save_to_disk(TOKENIZED_DATA_PATH)
        
        # All other GPUs wait here. Thanks to InitProcessGroupKwargs, they won't timeout for 3 hours.
        accelerator.wait_for_everyone()
        
        lm_dataset = load_from_disk(TOKENIZED_DATA_PATH)

    # 3. Define Model
    config = Qwen2Config(**MODEL_CONFIG)
    config.attn_implementation = "flash_attention_2"
    model = Qwen2ForCausalLM(config)

    if accelerator.is_main_process:
        print(f"Model Parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    # 4. Training Arguments
    args = TrainingArguments(
        output_dir="./qwen2-10b-output",
        overwrite_output_dir=True,
        do_train=True,
        
        per_device_train_batch_size=4, 
        gradient_accumulation_steps=32,
        
        max_steps=MAX_STEPS,
        learning_rate=LEARNING_RATE,
        weight_decay=0.1,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_epsilon=1e-8,
        
        lr_scheduler_type="cosine",
        warmup_steps=WARMUP_STEPS,
        
        bf16=True,
        tf32=True,
        dataloader_num_workers=8,
        
        logging_steps=10,
        save_strategy="steps",
        save_steps=2000,
        save_total_limit=3,
        
        report_to="wandb",
        run_name="qwen2-0.5b-10B-tokens",
        ddp_find_unused_parameters=False,
    )

    # 5. Trainer
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=lm_dataset,
        tokenizer=tokenizer,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )

    # 6. Train
    if accelerator.is_main_process:
        print("Starting training...")
        
    trainer.train()
    
    trainer.save_model("./final_model")
    tokenizer.save_pretrained("./final_model")

if __name__ == "__main__":
    main()