import os
import sys
# Add project root to sys.path to allow importing from src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse
import random
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from src.model import VQVAE

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if torch.backends.mps.is_available():
        torch.manual_seed(seed) # re_evaluate.py


def evaluate_on_test_set(model, test_loader, device, data_variance, num_embeddings):
    model.eval()
    recon_errors = []
    perplexities = []
    all_indices = []

    with torch.no_grad():
        for data, _ in test_loader:
            data = data.to(device)
            vq_output = model(data)
            
            recon_error = F.mse_loss(vq_output['data_recon'], data) / data_variance
            recon_errors.append(recon_error.item())
            
            perplexities.append(vq_output['perplexity'].item())
            
            all_indices.append(vq_output['encoding_indices'].flatten())

    avg_recon = np.mean(recon_errors)
    avg_perplexity = np.mean(perplexities)
    
    all_indices = torch.cat(all_indices)
    unique_codes = torch.unique(all_indices)
    usage_percent = (len(unique_codes) / num_embeddings) * 100

    model.train()
    return avg_recon, avg_perplexity, usage_percent

def train(args, checkpoint_path=None, start_step=0, existing_results=None):
    device = get_device()
    
    use_pin_memory = device.type == 'cuda'

    if args.dataset == 'mnist':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
        train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
        test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
        input_channels = 1
        num_training_updates = 20000 

    elif args.dataset == 'fashion_mnist':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
        train_dataset = datasets.FashionMNIST(root='./data', train=True, download=True, transform=transform)
        test_dataset = datasets.FashionMNIST(root='./data', train=False, download=True, transform=transform)
        input_channels = 1
        num_training_updates = 20000 

    else:
        raise ValueError(f"Dataset {args.dataset} not implemented")

    if args.data_variance is None:
        temp_loader = DataLoader(train_dataset, batch_size=1000, shuffle=False)
        data_sample, _ = next(iter(temp_loader))
        args.data_variance = np.var(data_sample.numpy())

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, 
                              shuffle=True, num_workers=0, pin_memory=use_pin_memory)
    test_loader = DataLoader(test_dataset, batch_size=256, 
                             shuffle=False, num_workers=0, pin_memory=use_pin_memory)

    model = VQVAE(num_hiddens=args.num_hiddens, 
                  num_residual_layers=args.num_residual_layers,
                  num_residual_hiddens=args.num_residual_hiddens,
                  num_embeddings=args.num_embeddings,
                  embedding_dim=args.embedding_dim,
                  commitment_cost=args.commitment_cost,
                  decay=args.decay, 
                  restart_threshold=args.restart_threshold,
                  num_channels=input_channels, 
                  init_method=args.init_method,
                  codebook_init=args.codebook_init).to(device)
    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        print(f"    Loaded checkpoint from {checkpoint_path}")
    
    OptClass = getattr(optim, args.optimizer.capitalize())
    optimizer = OptClass(model.parameters(), lr=args.learning_rate)

    model.train()
    if existing_results is not None:
        train_res_recon_error = list(existing_results.get('history_recon_error', []))
        train_res_perplexity = list(existing_results.get('history_perplexity', []))
        train_res_usage = list(existing_results.get('history_usage', []))
        train_res_restarts = list(existing_results.get('history_restarts', []))
        val_res_steps = list(existing_results.get('val_steps', []))
        val_res_recon_error = list(existing_results.get('val_recon_error', []))
        val_res_perplexity = list(existing_results.get('val_perplexity', []))
        val_res_usage = list(existing_results.get('val_usage', []))
    else:
        train_res_recon_error = []
        train_res_perplexity = []
        train_res_usage = []
        train_res_restarts = []
        val_res_steps = [] 
        val_res_recon_error = []
        val_res_perplexity = []
        val_res_usage = []

    steps = start_step
    eval_interval = 100 # Run validation every 100 updates
    
    # print(f"Starting training for {num_training_updates} steps...")
    
    while steps < num_training_updates:
        for i, (data, _) in enumerate(train_loader):
            data = data.to(device)
            optimizer.zero_grad()

            vq_output = model(data)
            data_recon = vq_output['data_recon']
            loss = vq_output['loss']
            perplexity = vq_output['perplexity']
            
            recon_error = F.mse_loss(data_recon, data) / args.data_variance
            total_loss = recon_error + loss

            total_loss.backward()
            optimizer.step()

            # Record Train Metrics
            train_res_recon_error.append(recon_error.item())
            train_res_perplexity.append(perplexity.item())

            unique_codes = torch.unique(vq_output['encoding_indices'])
            num_active = len(unique_codes)
            active_percent = (num_active / args.num_embeddings) * 100
            train_res_usage.append(active_percent)
            train_res_restarts.append(vq_output.get('num_restarts', 0))
            
            if steps % eval_interval == 0:
                val_recon, val_ppx, val_usage = evaluate_on_test_set(
                    model, test_loader, device, args.data_variance, args.num_embeddings
                )
                val_res_steps.append(steps)
                val_res_recon_error.append(val_recon)
                val_res_perplexity.append(val_ppx)
                val_res_usage.append(val_usage)
                
                # if steps % 1000 == 0:
                #    print(f"Step {steps}: Val Loss {val_recon:.4f} | Val Usage {val_usage:.1f}%")

            steps += 1
            if steps >= num_training_updates:
                break
    val_recon, val_ppx, val_usage = evaluate_on_test_set(model, test_loader, device, args.data_variance, args.num_embeddings)
    val_res_steps.append(steps)
    val_res_recon_error.append(val_recon)
    val_res_perplexity.append(val_ppx)
    val_res_usage.append(val_usage)

    return {
        'recon_error': train_res_recon_error,
        'perplexity': train_res_perplexity,
        'usage': train_res_usage,
        'restarts': train_res_restarts,
        'total_restarts': sum(train_res_restarts),
        'val_steps': val_res_steps,
        'val_recon_error': val_res_recon_error,
        'val_perplexity': val_res_perplexity,
        'val_usage': val_res_usage,
        'final_usage': np.mean(train_res_usage[-5:]),
        'final_recon': np.mean(train_res_recon_error[-5:]),
        'model_state': model.state_dict()
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='mnist')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--data_variance', type=float, default=None)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--num_hiddens', type=int, default=128)
    parser.add_argument('--num_residual_hiddens', type=int, default=32)
    parser.add_argument('--num_residual_layers', type=int, default=2)
    parser.add_argument('--embedding_dim', type=int, default=64)
    parser.add_argument('--num_embeddings', type=int, default=512)
    parser.add_argument('--commitment_cost', type=float, default=0.25)
    parser.add_argument('--decay', type=float, default=0.0)
    parser.add_argument('--restart_threshold', type=float, default=None)
    parser.add_argument('--learning_rate', type=float, default=1e-3)
    parser.add_argument('--optimizer', type=str, default='adam')
    parser.add_argument('--init_method', type=str, default='kaiming')
    parser.add_argument('--codebook_init', type=str, default='uniform_small')
    
    args = parser.parse_args()
    set_seed(args.seed)
    train(args)