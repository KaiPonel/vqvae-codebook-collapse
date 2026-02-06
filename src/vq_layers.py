import torch
import torch.nn as nn
import torch.nn.functional as F

class VectorQuantizer(nn.Module):
    """Vector Quantizer with gradient-based codebook update."""
    def __init__(self, num_embeddings, embedding_dim, commitment_cost, 
                 restart_threshold=None, codebook_init='uniform_small'):
        super(VectorQuantizer, self).__init__()
        
        self._embedding_dim = embedding_dim
        self._num_embeddings = num_embeddings
        self._commitment_cost = commitment_cost
        self._restart_threshold = restart_threshold
        
        self._embedding = nn.Embedding(self._num_embeddings, self._embedding_dim)
        
        if codebook_init == 'xavier':
            nn.init.xavier_uniform_(self._embedding.weight)
        elif codebook_init == 'normal':
            nn.init.normal_(self._embedding.weight, mean=0, std=1.0)
        else:
            self._embedding.weight.data.uniform_(-1/self._num_embeddings, 1/self._num_embeddings)
        
        if self._restart_threshold is not None:
             self.register_buffer('_ema_cluster_size', torch.zeros(num_embeddings))
             self._ema_decay = 0.99 

    def forward(self, inputs):
        inputs = inputs.permute(0, 2, 3, 1).contiguous()
        input_shape = inputs.shape
        flat_input = inputs.view(-1, self._embedding_dim)
        
        distances = (torch.sum(flat_input**2, dim=1, keepdim=True) 
                    + torch.sum(self._embedding.weight**2, dim=1)
                    - 2 * torch.matmul(flat_input, self._embedding.weight.t()))
            
        encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)
        encodings = torch.zeros(encoding_indices.shape[0], self._num_embeddings, device=inputs.device)
        encodings.scatter_(1, encoding_indices, 1)
        
        quantized = torch.matmul(encodings, self._embedding.weight).view(input_shape)
        
        e_latent_loss = F.mse_loss(quantized.detach(), inputs)
        q_latent_loss = F.mse_loss(quantized, inputs.detach())
        loss = q_latent_loss + self._commitment_cost * e_latent_loss
        
        quantized = inputs + (quantized - inputs).detach()
        avg_probs = torch.mean(encodings, dim=0)
        perplexity = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10)))
        
        num_restarts = 0
        if self.training and self._restart_threshold is not None:
            with torch.no_grad():
                encodings_sum = encodings.sum(0)
                self._ema_cluster_size = self._ema_cluster_size * self._ema_decay + \
                                       (1 - self._ema_decay) * encodings_sum
                
                usage = (self._ema_cluster_size >= self._restart_threshold).float().unsqueeze(1)
                num_restarts = int((1 - usage).sum().item())
                
                rand_indices = torch.randint(0, flat_input.size(0), (self._num_embeddings,), device=inputs.device)
                random_inputs = flat_input[rand_indices]
                
                self._embedding.weight.data = self._embedding.weight.data * usage + random_inputs * (1 - usage)
                self._ema_cluster_size = self._ema_cluster_size * usage.squeeze(1) + \
                                         self._restart_threshold * (1 - usage.squeeze(1))

        quantized = quantized.permute(0, 3, 1, 2).contiguous()
        
        return {
            'quantize': quantized,
            'loss': loss,
            'perplexity': perplexity,
            'encodings': encodings,
            'encoding_indices': encoding_indices,
            'num_restarts': num_restarts
        }

class VectorQuantizerEMA(nn.Module):
    """Vector Quantizer with EMA codebook update."""
    def __init__(self, num_embeddings, embedding_dim, commitment_cost, decay, epsilon=1e-5,
                 restart_threshold=None):
        super(VectorQuantizerEMA, self).__init__()
        
        self._embedding_dim = embedding_dim
        self._num_embeddings = num_embeddings
        self._decay = decay
        self._commitment_cost = commitment_cost
        self._epsilon = epsilon
        self._restart_threshold = restart_threshold
        
        self._embedding = nn.Embedding(self._num_embeddings, self._embedding_dim)
        self._embedding.weight.data.normal_()
        self._embedding.weight.requires_grad = False
        
        self.register_buffer('_ema_cluster_size', torch.zeros(num_embeddings))
        self._ema_w = nn.Parameter(torch.Tensor(num_embeddings, self._embedding_dim))
        self._ema_w.data.normal_()
        
    def forward(self, inputs):
        inputs = inputs.permute(0, 2, 3, 1).contiguous()
        input_shape = inputs.shape
        
        flat_input = inputs.view(-1, self._embedding_dim)
        
        distances = (torch.sum(flat_input**2, dim=1, keepdim=True) 
                    + torch.sum(self._embedding.weight**2, dim=1)
                    - 2 * torch.matmul(flat_input, self._embedding.weight.t()))
            
        encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)
        encodings = torch.zeros(encoding_indices.shape[0], self._num_embeddings, device=inputs.device)
        encodings.scatter_(1, encoding_indices, 1)
        
        quantized = torch.matmul(encodings, self._embedding.weight).view(input_shape)
        
        if self.training:
            with torch.no_grad():
                encodings_sum = torch.sum(encodings, 0)
                self._ema_cluster_size = self._ema_cluster_size * self._decay + \
                                       (1 - self._decay) * encodings_sum
                
                usage = 1.0
                num_restarts = 0
                if self._restart_threshold is not None:
                     usage = (self._ema_cluster_size >= self._restart_threshold).float().unsqueeze(1)
                     num_restarts = int((1 - usage).sum().item())
                
                dw = torch.matmul(encodings.t(), flat_input)
                self._ema_w.data = self._ema_w.data * self._decay + (1 - self._decay) * dw
                
                if self._restart_threshold is not None:
                    rand_indices = torch.randint(0, flat_input.size(0), (self._num_embeddings,), device=inputs.device)
                    random_inputs = flat_input[rand_indices]
                    
                    self._ema_cluster_size = self._ema_cluster_size * usage.squeeze(1) + \
                                             self._restart_threshold * (1 - usage.squeeze(1))
                    
                    self._ema_w.data = self._ema_w.data * usage + (random_inputs * self._restart_threshold) * (1 - usage)

                n = torch.sum(self._ema_cluster_size.data)
                smoothed_cluster_size = (
                    (self._ema_cluster_size + self._epsilon)
                    / (n + self._num_embeddings * self._epsilon) * n)
                
                normalised_updated_ema_w = (
                    self._ema_w / smoothed_cluster_size.unsqueeze(1))
                
                self._embedding.weight.data = normalised_updated_ema_w

        e_latent_loss = F.mse_loss(quantized.detach(), inputs)
        loss = self._commitment_cost * e_latent_loss
        
        quantized = inputs + (quantized - inputs).detach()
        avg_probs = torch.mean(encodings, dim=0)
        perplexity = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10)))
        
        quantized = quantized.permute(0, 3, 1, 2).contiguous()
        
        return {
            'quantize': quantized,
            'loss': loss,
            'perplexity': perplexity,
            'encodings': encodings,
            'encoding_indices': encoding_indices,
            'num_restarts': num_restarts if self.training else 0
        }