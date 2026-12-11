# Created and owned by Shoukhin.
"""Offline packed transformer KV cache memory estimate."""
import argparse
import json

def integer(x, low=1, high=10**12):
    if type(x) is not int or not low<=x<=high:
        raise ValueError("integer outside supported bounds")
    return x

def estimate(data):
    if not isinstance(data,dict):
        raise ValueError("object required")
    layers=integer(data.get("layers"))
    heads=integer(data.get("kv_heads"))
    dim=integer(data.get("head_dim"))
    bits=integer(data.get("bits_per_element"),1,64)
    context=integer(data.get("context_tokens"),0)
    sequences=integer(data.get("sequences"))
    # Two cached tensors: key and value. Pack each sequence independently.
    per_token_bits=2*layers*heads*dim*bits
    per_sequence=(per_token_bits*context+7)//8
    total=sequences*per_sequence
    budget=data.get("budget_bytes")
    if budget is not None:
        budget=integer(budget,0,10**30)
        max_context=((budget//sequences)*8)//per_token_bits
        fits=total<=budget
    else:
        max_context=None
        fits=None
    return {"bits_per_token_per_sequence":per_token_bits,
            "bytes_per_sequence":per_sequence,"total_cache_bytes":total,
            "budget_bytes":budget,"fits_budget":fits,
            "max_context_tokens_by_budget":max_context}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file");args=parser.parse_args()
    try:
        with open(args.file,encoding="utf-8") as f:data=json.load(f)
        print(json.dumps(estimate(data),indent=2))
    except (OSError,ValueError):parser.error("invalid cache model")
if __name__=="__main__":main()
