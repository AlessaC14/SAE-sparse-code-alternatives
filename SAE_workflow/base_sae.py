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



sae = JumpReLUSAE(d_model, d_sae )
sae.load_state_dict(pt_params)
sae.cuda().half() #move to gpu and fp16 for weight matching


#Flags for debugging
DEBUG_MODE = True
if DEBUG_MODE:
    print("running in debug mode")
    #activations = activations[:10] #just a sklice
    opt_steps = 50

    device = "cuda" if torch.cuda.is_available() else "cpu"
else:
    opt_steps = 1000
    device = "cuda"

print("setup complete. Model and sae loaded")




