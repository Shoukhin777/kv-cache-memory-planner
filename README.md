# KV Cache Memory Planner

Created and owned by Shoukhin.

Estimate transformer key-value cache memory for grouped-query attention, context lengths and concurrent sequences using exact byte arithmetic.

## Usage

Python 3.10+; standard library only. Save the following example as input.json:

```json
{
  "layers": 32,
  "kv_heads": 8,
  "head_dim": 128,
  "bits_per_element": 16,
  "context_tokens": 8192,
  "sequences": 2,
  "budget_bytes": 2147483648
}
```

```sh
python tool.py input.json
python -m unittest -v
```

## AI and automation integration

| Field | Details |
| --- | --- |
| Interface | CLI |
| Runtime | Python 3.10+ |
| Input | Layer count, KV heads, head dimension, bits per cached element, context tokens, concurrent sequences and optional memory budget. |
| Output | Per-sequence and aggregate packed KV cache bytes, budget fit and maximum context length under the model. |
| Limitations | The estimate covers densely packed K/V tensors only; excludes model weights, padding, block allocation, quantization metadata, activations, runtime overhead and architecture-specific cache behavior. Not a live GPU measurement or allocation tool. |

The source and documented examples are authoritative; no external execution permission is implied. Use synthetic or authorized inputs. A missing budget produces null budget results. A successful calculation is not a hardware capacity guarantee.

Machine-readable discovery: [project-metadata.json](project-metadata.json), [llms.txt](llms.txt).

## Search topics

#Llm #KvCache #MemoryPlanning #Inference #Transformer #Python #UnlimitedbdLabs #OpenSource #Automation #OfflineTools

## License
MIT. See LICENSE.
