from transformers import AutoModelForCausalLM, BitsAndBytesConfig, AutoTokenizer
from huggingface_hub import hf_hub_download, notebook_login
import numpy as np
import torch as nn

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
pt_params = {k: torch.from_numpy(v).cuda().to(dtype=torch.float16 ) for k, v in params.items()}

####### Define SAE Class#########
class JumpReLUSAE(nn.module):
    def __init__(self, d_model, d_sae):
        super().__init__()
        self.W_enc = nn.Parameter(torch.zeros(d_model, d_sae))
        self.W_dec = nn.paramter(torch.zeros(d_sae, d_model))
        self.threshold = nn.Parameter(torch.zeros(d_sae))
        self.b_dec = nn.Parameter(torch.zeros(d_model))

    def encode(self, input_acts):
        pre_acts = input_acts @self.W_enc + self.b_enc
        mask = (pre_acts > self.threshold)
        acts = mask * torch.nn.functional.relu(pre_acts)
        return pre_acts
    
    def forward(self, acts):
        act = self.encode(acts)
        recon = self.decode(acts)
        return recon
    
    sae = JumpReLUSAE(params['W_enc'].shape[0], params['W_enc'].shape[1])
    sae.load_state_dict(pt_params)


