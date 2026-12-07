"""Alternative readouts of a trained pragmatiq model, written from ONE forward pass.

usage: python embed_readout.py <tokenized_dir> <run_dir> <out_prefix>
writes <out_prefix>_usr.parquet, _mean.parquet, _cat.parquet
  usr  = z_h[USR], what `pragmatiq embed` writes today (control)
  mean = average of the per-event history states z_h[event] of each customer
  cat  = usr and mean joined (2 x dim)
"""
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from pragmatiq.core.env import inference_context, resolve_device
from pragmatiq.data.dataset import DynamicBatchSampler, ShardDataLoader, ShardDataset
from pragmatiq.models.pragmatiq import PragmaModel

tok_dir, run_dir, prefix = sys.argv[1:4]
device = resolve_device("auto")
model = PragmaModel.from_pretrained(run_dir, device=device).to(device).eval()

ds = ShardDataset(tok_dir)
sampler = DynamicBatchSampler(ds.index, token_budget=16_384, shuffle=False)
sampler.set_epoch(0)
loader = ShardDataLoader(ds, sampler, prefetch=2, pin_memory=device.startswith("cuda"))

uids, usr_rows, mean_rows = [], [], []
with torch.no_grad():
    for batch in loader:
        batch = batch.to(device)
        with inference_context(device, "auto"):
            out = model(batch)
        n = out.user_repr.shape[0]
        d = out.history_event_repr.shape[1]
        h = out.history_event_repr.float()
        total = torch.zeros(n, d, device=h.device).index_add_(0, out.user_of_event, h)
        count = torch.zeros(n, device=h.device).index_add_(
            0, out.user_of_event, torch.ones(h.shape[0], device=h.device))
        mean = total / count.clamp(min=1).unsqueeze(1)
        uids.extend(batch.user_ids)
        usr_rows.append(out.user_repr.float().cpu().numpy())
        mean_rows.append(mean.cpu().numpy())
ds.close()

usr = np.concatenate(usr_rows)
mean = np.concatenate(mean_rows)
sets = {"usr": usr, "mean": mean, "cat": np.concatenate([usr, mean], axis=1)}
schema = pa.schema([pa.field("user_id", pa.string()),
                    pa.field("embedding", pa.list_(pa.float32()))])
for name, mat in sets.items():
    path = f"{prefix}_{name}.parquet"
    pq.write_table(pa.table({"user_id": uids,
                             "embedding": pa.array([r.tolist() for r in mat],
                                                   type=pa.list_(pa.float32()))},
                            schema=schema), path)
    print(name, mat.shape, "->", path)
