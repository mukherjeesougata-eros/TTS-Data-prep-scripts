import os

from datasets import load_dataset

# Omitting `split` returns a DatasetDict containing every split
# (train / validation / test). streaming=False actually downloads the
# data to cache_dir instead of streaming it lazily.
fleurs = load_dataset(
    "google/fleurs",
    "all",
    streaming=False,
    cache_dir="/workspace/Sougata/dataset_1/ASR_data/FLEURS",
    token=os.environ.get("HF_TOKEN"),  # set: export HF_TOKEN=hf_xxx
)

print(fleurs)
for split_name, split_data in fleurs.items():
    print(f"{split_name}: {len(split_data)} examples")
    print(split_data[0])
