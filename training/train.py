from __future__ import annotations
import argparse, json, random, time
from pathlib import Path
import torch
from training.model import ByteTokenizer, ModelConfig, ZedLivoLM, count_parameters

def read_corpus(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Training corpus missing: {path}. Add your own licensed or created text first.")
    if path.suffix.lower()==".jsonl":
        rows=[]
        with path.open("r",encoding="utf-8") as fh:
            for n,line in enumerate(fh,1):
                if not line.strip(): continue
                item=json.loads(line); text=item.get("text") or item.get("content")
                if not isinstance(text,str): raise ValueError(f"JSONL line {n} needs string field text or content")
                rows.append(text)
        return "\n\n".join(rows)
    return path.read_text(encoding="utf-8")

def batch(data,batch_size,block_size,device):
    if data.numel()<=block_size+1: raise ValueError("Corpus is too short. Add more training text.")
    starts=torch.randint(0,data.numel()-block_size-1,(batch_size,))
    x=torch.stack([data[i:i+block_size] for i in starts])
    y=torch.stack([data[i+1:i+block_size+1] for i in starts])
    return x.to(device),y.to(device)

@torch.no_grad()
def evaluate(model,train,val,c,batch_size,iters,device):
    model.eval(); out={}
    for name,data in (("train",train),("val",val)):
        losses=[]
        for _ in range(iters):
            x,y=batch(data,batch_size,c.block_size,device); _,loss=model(x,y); losses.append(loss.item())
        out[name]=sum(losses)/len(losses)
    model.train(); return out

def main():
    p=argparse.ArgumentParser(description="Train ZedLivo language model from random initialization.")
    p.add_argument("--data",default="training/data/train.txt"); p.add_argument("--out",default="checkpoints/zedlivo-small.pt")
    p.add_argument("--steps",type=int,default=5000); p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--grad-accum",type=int,default=4); p.add_argument("--lr",type=float,default=3e-4)
    p.add_argument("--eval-interval",type=int,default=250); p.add_argument("--eval-iters",type=int,default=20)
    p.add_argument("--seed",type=int,default=42); p.add_argument("--layers",type=int,default=6)
    p.add_argument("--heads",type=int,default=8); p.add_argument("--width",type=int,default=512)
    p.add_argument("--block-size",type=int,default=512); a=p.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(a.seed)
    corpus=read_corpus(Path(a.data)); tok=ByteTokenizer()
    ids=torch.tensor(tok.encode(corpus),dtype=torch.long)
    split=max(a.block_size+2,int(ids.numel()*0.98)); split=min(split,ids.numel()-a.block_size-2)
    train,val=ids[:split],ids[split:]
    if val.numel()<=a.block_size+1: raise ValueError("Corpus is too small for validation split.")
    c=ModelConfig(vocab_size=tok.vocab_size,block_size=a.block_size,n_layer=a.layers,n_head=a.heads,n_embd=a.width)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=ZedLivoLM(c).to(device); opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=0.1)
    amp=device.type=="cuda"; dtype=torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler=torch.amp.GradScaler("cuda",enabled=amp and dtype==torch.float16)
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
    print(f"Device: {device}; parameters: {count_parameters(model):,}")
    print(f"Train bytes: {train.numel():,}; validation bytes: {val.numel():,}")
    print("Random initialization confirmed: no pretrained checkpoint is loaded.")
    print("A small model and small corpus will have limited capabilities.")
    started=time.time()
    for step in range(1,a.steps+1):
        opt.zero_grad(set_to_none=True)
        for _ in range(a.grad_accum):
            x,y=batch(train,a.batch_size,c.block_size,device)
            with torch.autocast(device_type=device.type,dtype=dtype,enabled=amp):
                _,loss=model(x,y); loss=loss/a.grad_accum
            scaler.scale(loss).backward()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        scaler.step(opt); scaler.update()
        if step%a.eval_interval==0 or step==1:
            m=evaluate(model,train,val,c,a.batch_size,a.eval_iters,device)
            print(f"step {step} | train {m['train']:.4f} | val {m['val']:.4f} | {(time.time()-started)/60:.1f} min")
            torch.save({"config":c.to_dict(),"model_state":model.state_dict(),"step":step,
                        "train_loss":m["train"],"val_loss":m["val"],"trained_from_random_init":True},out)
    print(f"Saved checkpoint: {out.resolve()}")

if __name__=="__main__": main()
