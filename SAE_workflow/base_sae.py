from transformers import AutoModelForCausalLM, BitsAndBytesConfig, AutoTokenizer
from huggingface_hub import hf_hub_download, notebook_login
import numpy as np
import torch
import torch.nn as nn

#torch.set_grad_enabled(False) # we do need our gradients!

#Load model
model = AutoModelForCausalLM.from_pretrained(
    "google/gemma-2-2b",
    device_map='auto',
    torch_dtype = torch.float16

)

tokenizer =  AutoTokenizer.from_pretrained("google/gemma-2-2b")

path_to_params = hf_hub_download(
    repo_id="google/gemma-scope-2b-pt-res",
    filename="layer_20/width_16k/average_l0_71/params.npz",
    force_download=False,
)

device = "cuda" if torch.cuda.is_available() else "cpu"

#Load paramaters and convert to torch
params = np.load(path_to_params)
print("NPZ keys:")
for k in params.files:
    print(f"{k:15s}", params[k].shape, params[k].dtype)
    
pt_params = { 
    k:torch.from_numpy(v).to(device=device, dtype=torch.float16)
    for k, v in params.items()
}


#######  SAE Class#########
class JumpReLUSAE(nn.Module):
    def __init__(self, d_model, d_sae):
        super().__init__() #initialize parent class
        #define all parameters in npz
    
        self.W_enc = nn.Parameter(torch.zeros(d_model, d_sae))
        self.b_enc = nn.Parameter(torch.zeros(d_sae))  
        self.W_dec = nn.Parameter(torch.zeros(d_sae, d_model))
        self.b_dec = nn.Parameter(torch.zeros(d_model)) 
        self.threshold = nn.Parameter(torch.zeros(d_sae))

    def encode(self, input_acts):
        pre_acts = input_acts @ self.W_enc + self.b_enc
        mask = (pre_acts > self.threshold)
        acts = mask * torch.nn.functional.relu(pre_acts)
        return acts
    
    def decode(self, acts):
        #simply the linear reconstruction
        return acts @ self.W_dec + self.b_dec
     
    def forward(self, x):
        z = self.encode(x)
        recon = self.decode(z)
        return recon, z



#initialize and load model    
d_model = pt_params["W_enc"].shape[0]
d_sae = pt_params["W_enc"].shape[1]


#check for any key mismatches
sae = JumpReLUSAE(d_model, d_sae )
missing, unexpected = sae.load_state_dict(pt_params, strict=False)
print("Missing keys:", missing)
print("Unexpected keys:", unexpected)
sae.cuda().half() #move to gpu and fp16 for weight matching


#Flags for debugging
DEBUG_MODE = True
if DEBUG_MODE:
    print("running in debug mode")
    #activations = activations[:10] #just a sklice
    opt_steps = 50

    
else:
    opt_steps = 1000
    device = "cuda"

print("setup complete. Model and sae loaded")

####### Activation extraction #######
def get_activations(model, tokenizer, prompts, layer_idx=20):
    activations = []
    captured = {}

    def hook__fn(module, input, output):
        if isinstance(output, tuple):
            hidden = output[0]
        else:
            hidden = output
        captured["act"] = hidden.detach()

    #hook onto layer itself, to get ouput of the layer
    #basically residual stream after layer_idx has been applied
    handle = model.model.layers[layer_idx].register_forward_hook(hook__fn)

    try:
        for prompt in prompts:
            inputs = tokenizer(prompt, return_tensors = "pt").to(device) # moved to device
            with torch.no_grad():
                model(**inputs)
            #shape : [batch =1, seq_len, d_model]
            #we want the last token [0, -1, :] --> shape[d_model]
            act = captured["act"][0, -1, :].clone()
            activations.append(act)
    finally: 
        handle.remove()
    
    return torch.stack(activations)

### Orthogonal Matching Pursuit #####
def omp(x, D, k, exclude_indices = None): # Fixed arg 'l' to 'k' to match loop
    """
    Args: 
    x: target activation, shape (d_model)
    D: decoder matrix, shape (d_sae, d_model)
    k: number of features to select
    exclude_indices: list of feature indices we're not allowed to use

    returns: 
    z: sparse code, shape (d_sae)
    support: list of selected feature indices
    residual_norm: final reconstruction error

    """
    d_sae, d_model = D.shape

    residual = x.clone() # Fixed: added parentheses
    support = [] #indices of selected features

    exclude_set = set(exclude_indices) if exclude_indices else set()

    for iteration in range(k):
        #1)  we find feature most correlated with residual
        #correlation of feature i with residual = D[i, :] . residual
        correlations = D @ residual #shape (d_sae)

        for idx in support:
            correlations[idx] = -float("inf")
        for idx in exclude_set:
            correlations[idx] = -float("inf")
        
        best_idx = correlations.argmax().item()
        support.append(best_idx)

        #### 2) Solve least squares for all selected features## 
        #We want coeffs such that: sum_{i in support} coeffs[i] * D[i,:] ≈ x

        D_support = D[support, :].T #shape (d_model, len(support))
        #least squares: minimize ||A @ coeffs - x||^2
        # Solution: coeffs = (A^T A)^{-1} A^T x = lstsq(A, x)
        coeffs = torch.linalg.lstsq(D_support, x.unsqueeze(1)).solution
        coeffs = coeffs[:len(support), 0] #shape (len(support))

        #3) update residual
        reconstruction = D_support @ coeffs #shape: (d_model)
        residual = x - reconstruction

    #build full sparse vector
    z = torch.zeros(d_sae, device=x.device, dtype = x.dtype)
    for i, idx in enumerate(support):
        z[idx] = coeffs[i]

    return z, support, residual.norm().item()

#### Gradient Descent ####
def gradient_descent_code(x, sae, num_steps = 500, lr= 0.01, l1_coeff=10.0, 
                          init="encoder", random_seed=None):
    """
    Args: 
    x: target activation, shape(d_model)
    sae: the trained sae
    num_steps: optimization iterations
    lr: learning rate
    l1_coeff: weight on L1 sparsity penalty
    init: how to initialize z
    random_seed: reproducible ranndom initialization

    Returns:
    z: optimized sparse code, shape(d_sae),
    history: dict with loss curves for debugging


    """
    x = x.detach() #don't backprop into x
    d_sae = sae.W_dec.shape[0]

    #initialize z
    if init == "encoder":
        #warm start from what the encoder gives us
        with torch.no_grad():
            z_init = sae.encode(x).clone()
    elif init == "zero":
        z_init = torch.zeros(d_sae, device = x.device, dtype= x.dtype)
    elif init == "random": # Fixed check from 'if init' to explicit string
        if random_seed is not None:
            torch.manual_seed(random_seed)
        #small positive random value
        z_init = torch.rand(d_sae, device=x.device, dtype=x.dtype) * 0.1

    else: 
        raise ValueError(f"Unknown init {init}")
    
    #Make z a learnable parameter
    z = z_init.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([z],lr=lr )

    history = {"recon_loss": [], "l1_loss": [], "total_loss": [], "l0": []} # Fixed typo "l0:"

    for step in range(num_steps):
        optimizer.zero_grad()

        #forward: computer reconstruction
        recon = sae.decode(z)

        #losses
        recon_loss = (x-recon).pow(2).sum()
        l1_loss = z.abs().sum() * l1_coeff
        total_loss = recon_loss + l1_loss

        #backward
        total_loss.backward()
        optimizer.step()

        #project onto non-ngeative orthant to match the non-negativity of the jumpRELU
        with torch.no_grad():
            z.data.clamp_(min=0)
        #reoord history
        with torch.no_grad():
            history["recon_loss"].append(recon_loss.item())
            history["l1_loss"].append(l1_loss.item())
            history["total_loss"].append(total_loss.item())
            history["l0"].append((z > 1e-6).sum().item())
    return z.detach(), history
    
    
def find_alternative_codes(x, sae, n_alternatives=3):
    """
    Find multiple sparse codes for activation x and analyze their differences.
    
    Args:
        x: activation, shape (d_model,)
        sae: trained SAE
        n_alternatives: how many exclusion-based alternatives to try
    
    Returns:
        List of dicts, each containing:
        - method: how this code was found
        - code: the sparse code z
        - support: list of active feature indices
        - recon_loss: ||x - decode(z)||
        - l0: number of active features
    """
    D = sae.W_dec.detach()
    
    results = []
    
    # === 1. Encoder baseline ===
    with torch.no_grad():
        enc_z = sae.encode(x)
    enc_support = (enc_z > 0).nonzero().squeeze(-1).tolist()
    # Handle edge case: single feature returns int, not list
    if isinstance(enc_support, int):
        enc_support = [enc_support]
    enc_recon = sae.decode(enc_z)
    enc_loss = (x - enc_recon).norm().item()
    
    results.append({
        'method': 'encoder',
        'code': enc_z.clone(),
        'support': enc_support,
        'recon_loss': enc_loss,
        'l0': len(enc_support)
    })
    
    k = len(enc_support)  # Target sparsity = match encoder
    
    if k == 0:
        # Edge case: encoder gives empty code (dead activation?)
        return results
    
    # === 2. OMP with no exclusions ===
    # Does greedy search find the same answer?
    # Note: OMP needs x centered (subtract decoder bias)
    x_centered = x - sae.b_dec
    
    omp_z, omp_support, _ = omp(x_centered, D, k)
    omp_recon = sae.decode(omp_z)
    omp_loss = (x - omp_recon).norm().item()
    
    results.append({
        'method': 'omp_free',
        'code': omp_z.clone(),
        'support': omp_support,
        'recon_loss': omp_loss,
        'l0': len(omp_support)
    })
    
    # === 3. OMP excluding encoder's top features ===
    # Can we find good codes WITHOUT the features the encoder chose?
    # Sort encoder features by coefficient magnitude
    enc_z_nonzero = enc_z[enc_support]
    sorted_indices = torch.argsort(enc_z_nonzero, descending=True)
    sorted_support = [enc_support[i] for i in sorted_indices.tolist()]
    
    for i in range(1, min(n_alternatives + 1, k + 1)):
        # Exclude the top i features
        exclude = sorted_support[:i]
        
        alt_z, alt_support, _ = omp(x_centered, D, k, exclude_indices=exclude)
        alt_recon = sae.decode(alt_z)
        alt_loss = (x - alt_recon).norm().item()
        
        results.append({
            'method': f'omp_exclude_top{i}',
            'code': alt_z.clone(),
            'support': alt_support,
            'recon_loss': alt_loss,
            'l0': len(alt_support)
        })
    
    # === 4. Gradient descent from random initializations ===
    # First, find good L1 coefficient to match encoder sparsity
    # (simplified: just use a fixed value that's in the right ballpark)
    for seed in range(3):
        gd_z, _ = gradient_descent_code(
            x, sae, 
            num_steps=300, 
            lr=0.01, 
            l1_coeff=5.0,  # May need tuning
            init='random', 
            random_seed=seed
        )
        gd_support = (gd_z > 1e-6).nonzero().squeeze(-1).tolist()
        if isinstance(gd_support, int):
            gd_support = [gd_support]
        gd_recon = sae.decode(gd_z)
        gd_loss = (x - gd_recon).norm().item()
        
        results.append({
            'method': f'gd_random_seed{seed}',
            'code': gd_z.clone(),
            'support': gd_support,
            'recon_loss': gd_loss,
            'l0': len(gd_support)
        })
    
    return results

def compute_ambiguity_metrics(results):
    """
    Quantify code ambiguity given multiple codes for one activation.
    
    Args:
        results: list from find_alternative_codes()
    
    Returns:
        dict of metrics
    """
    # Encoder is always first
    encoder = results[0]
    enc_support = set(encoder['support'])
    enc_loss = encoder['recon_loss']
    
    metrics = {
        'encoder_loss': enc_loss,
        'encoder_l0': encoder['l0'],
    }
    
    if len(results) == 1:
        # No alternatives found
        metrics['ambiguity_score'] = 0.0
        return metrics
    
    jaccards = []
    relative_losses = []
    
    for r in results[1:]:  # Skip encoder
        alt_support = set(r['support'])
        
        # Jaccard similarity
        intersection = len(enc_support & alt_support)
        union = len(enc_support | alt_support)
        jaccard = intersection / union if union > 0 else 1.0
        jaccards.append(jaccard)
        
        # Relative loss: alt_loss / enc_loss
        # < 1 means alternative is BETTER
        # ≈ 1 means equally good
        # > 1 means worse
        rel_loss = r['recon_loss'] / enc_loss if enc_loss > 1e-8 else float('inf')
        relative_losses.append(rel_loss)
    
    metrics['mean_jaccard'] = np.mean(jaccards)
    metrics['min_jaccard'] = np.min(jaccards)  # Most different alternative
    metrics['max_jaccard'] = np.max(jaccards)  # Most similar alternative
    
    # Ambiguity = 1 - similarity
    # High ambiguity = alternatives are very different from encoder
    metrics['ambiguity_score'] = 1 - metrics['mean_jaccard']
    
    # How many alternatives are "good"? (within 10% of encoder loss)
    n_near_optimal = sum(1 for rl in relative_losses if rl < 1.1)
    metrics['n_near_optimal'] = n_near_optimal
    metrics['frac_near_optimal'] = n_near_optimal / len(relative_losses)
    
    # Best alternative (lowest loss)
    metrics['best_alt_relative_loss'] = min(relative_losses)
    
    # Store per-method details for debugging
    metrics['per_method'] = [
        {'method': r['method'], 'jaccard': j, 'rel_loss': rl}
        for r, j, rl in zip(results[1:], jaccards, relative_losses)
    ]
    
    return metrics

# ================= MAIN DRIVER =================
if __name__ == "__main__":
    print("\n--- Starting Main Driver ---")
    
    # 1. Define prompts to analyze
    test_prompts = [
        "The capital of France is",
        "The quick brown fox jumps",
        "In quantum mechanics, the wavefunction"
    ]
    
    print(f"Analyzing {len(test_prompts)} prompts...")
    
    # 2. Get activations
    # Note: Layer 20 was defined in script loading, matches default arg
    acts = get_activations(model, tokenizer, test_prompts, layer_idx=20)
    print(f"Extracted activations shape: {acts.shape}")
    
    # 3. Analyze each activation
    for i, act in enumerate(acts):
        print(f"\nProcessing Prompt {i+1}: '{test_prompts[i]}'")
        
        # Find alternative codes (OMP, GD, etc.)
        results = find_alternative_codes(act, sae)
        
        # Compute metrics
        metrics = compute_ambiguity_metrics(results)
        
        # Print Summary
        print(f"  Encoder Loss: {metrics['encoder_loss']:.4f}, Sparsity (L0): {metrics['encoder_l0']}")
        print(f"  Ambiguity Score: {metrics['ambiguity_score']:.4f} (Higher = more ambiguous)")
        print(f"  Alternatives found: {len(results) - 1}")
        
        print("  Method Comparison:")
        for m in metrics['per_method']:
            print(f"    - {m['method']:20s} | Rel Loss: {m['rel_loss']:.4f} | Jaccard: {m['jaccard']:.4f}")
            
    print("\n--- Analysis Complete ---")