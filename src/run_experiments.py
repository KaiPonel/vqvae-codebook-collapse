import os
import json
import argparse
import numpy as np
import torch
from train import train, set_seed

# --- CONFIGURATION ---
DATASETS = ['fashion_mnist', 'mnist'] 
SEEDS = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61] 

# Target training steps per dataset
TARGET_STEPS = {
    "mnist": 20000,
    "fashion_mnist": 20000
}

EXPERIMENTS = {
    "Exp1_Gradient_Baseline":   {"decay": 0.0,  "restart_threshold": None},
    "Exp2_Gradient_Restart":    {"decay": 0.0,  "restart_threshold": 1.0},
    "Exp3_EMA_Baseline":        {"decay": 0.99, "restart_threshold": None},
    "Exp4_EMA_Restart":         {"decay": 0.99, "restart_threshold": 1.0},
}

BASE_CONFIG = {
    "num_hiddens": 128,
    "num_residual_hiddens": 32,
    "num_residual_layers": 2,
    "embedding_dim": 64,
    "num_embeddings": 512,
    "batch_size": 128,
    "learning_rate": 1e-3,
    "optimizer": "adam",        
    "init_method": "kaiming",   
    "codebook_init": "uniform_small",
    "commitment_cost": 0.25,
    "data_variance": None 
}

def get_completed_steps(json_path):
    if not os.path.exists(json_path):
        return 0, None
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
        completed = len(data.get("results", {}).get("history_recon_error", []))
        return completed, data.get("results", {})
    except (json.JSONDecodeError, KeyError):
        return 0, None

def run_all():
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    
    for dataset in DATASETS:
        print(f"\n{'='*40}")
        print(f"STARTING DATASET: {dataset.upper()}")
        print(f"{'='*40}")
        
        for exp_name, exp_params in EXPERIMENTS.items():
            print(f"\n  --- Experiment: {exp_name} ---")
            
            output_dir = os.path.join("results", dataset, exp_name)
            os.makedirs(output_dir, exist_ok=True)
            
            for seed in SEEDS:
                json_path = os.path.join(output_dir, f"seed_{seed}.json")
                
                init_tag = exp_params.get("codebook_init", "uniform_small")
                ckpt_name = f"vqvae_{dataset}_vq512_d64_ema{exp_params['decay']}_reset{exp_params['restart_threshold']}_init{init_tag}_seed{seed}.pt"
                ckpt_path = os.path.join("checkpoints", ckpt_name)

                target_steps = TARGET_STEPS[dataset]
                completed_steps, existing_results = get_completed_steps(json_path)
                
                if completed_steps >= target_steps:
                    print(f"    > Seed {seed} complete ({completed_steps}/{target_steps} steps). Skipping.")
                    continue
                elif completed_steps > 0 and os.path.exists(ckpt_path):
                    # Resume from checkpoint
                    print(f"    > Resuming Seed {seed} from step {completed_steps}...", end="", flush=True)
                    resume_ckpt = ckpt_path
                    start_step = completed_steps
                else:
                    # Start fresh
                    reason = []
                    if not os.path.exists(json_path): reason.append("Missing JSON")
                    if not os.path.exists(ckpt_path): reason.append("Missing Checkpoint")
                    print(f"    > Running Seed {seed} ({', '.join(reason) if reason else 'New'})...", end="", flush=True)
                    resume_ckpt = None
                    start_step = 0
                    existing_results = None
                args_dict = BASE_CONFIG.copy()
                args_dict.update({
                    "dataset": dataset,
                    "seed": seed,
                    "decay": exp_params["decay"],
                    "restart_threshold": exp_params["restart_threshold"]
                })
                if "codebook_init" in exp_params:
                    args_dict["codebook_init"] = exp_params["codebook_init"]
                
                args = argparse.Namespace(**args_dict)
                set_seed(seed) 
                
                try:
                    results = train(args, checkpoint_path=resume_ckpt, start_step=start_step, existing_results=existing_results)
                    
                    torch.save(results['model_state'], ckpt_path) 

                    log_data = {
                        "experiment_name": exp_name,
                        "dataset": dataset,
                        "seed": seed,
                        "parameters": args_dict,
                        "results": {
                            "final_recon_error": results['final_recon'],
                            "final_active_codes_percent": results['final_usage'],
                            "history_recon_error": results['recon_error'],
                            "history_perplexity": results['perplexity'],
                            "history_usage": results['usage'],
                            "history_restarts": results['restarts'],
                            "total_restarts": results['total_restarts'],
                            
                            "val_steps": results['val_steps'],
                            "val_recon_error": results['val_recon_error'],
                            "val_perplexity": results['val_perplexity'],
                            "val_usage": results['val_usage']
                        }
                    }
                    with open(json_path, 'w') as f:
                        json.dump(log_data, f, indent=4) 
                        
                    print(f" [DONE] (Final Train Usage: {results['final_usage']:.1f}%)")
                    
                except Exception as e:
                    print(f" [FAILED: {e}]")
                    import traceback
                    traceback.print_exc()

if __name__ == "__main__":
    run_all()