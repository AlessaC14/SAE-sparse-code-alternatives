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
def get activations(model, tokenizer, prompts, layer_idx=20 ):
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
        inputs = tokenizer(prompt, return_tensors = "pt")
        with torch.no_grad():
            model(**inputs)
        #shape : [batch =1, seq_len, d_model]
        #we want the last token [0, -1, :] --> shape[d_model]
        act = captured["act"][0, -1, :].clone()
        activations.append(act)
finally: 
    handle.remove()
return torch.stack(activations)

### Orthogonal Matching Pursuit ####
def omp(x, D, l, exclude_indices = None):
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

residual = x.clone #?
support = [] #indices of selected features

exclude_set = set(exclude_indices) if exclude_indices else set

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
reconstruction = D_support @coeffs #shape: (d_model)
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
        elif init:
            if random_seed is not None:
                torch.manual_seed(random_seed)
            #small positive random value
            z_init = torch.rand(d_sae, device=x.device, dtype=x.dtype) * 0.1

        else: 
            raise ValueError(f"Unknown init{init}")
        
        #Make z a learnable parameter


        

                     


