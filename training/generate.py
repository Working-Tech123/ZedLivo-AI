import argparse, torch
from training.model import ByteTokenizer, ModelConfig, ZedLivoLM

def main():
    p=argparse.ArgumentParser(description="Generate using a trained ZedLivo checkpoint.")
    p.add_argument("--checkpoint",default="checkpoints/zedlivo-small.pt")
    p.add_argument("--prompt",required=True); p.add_argument("--tokens",type=int,default=160)
    p.add_argument("--temperature",type=float,default=0.8); a=p.parse_args()
    ckpt=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
    model=ZedLivoLM(ModelConfig(**ckpt["config"])); model.load_state_dict(ckpt["model_state"]); model.eval()
    tok=ByteTokenizer(); ids=torch.tensor([tok.encode(a.prompt)],dtype=torch.long)
    with torch.no_grad(): out=model.generate(ids,a.tokens,a.temperature)
    print(tok.decode(out[0].tolist()))

if __name__=="__main__": main()
