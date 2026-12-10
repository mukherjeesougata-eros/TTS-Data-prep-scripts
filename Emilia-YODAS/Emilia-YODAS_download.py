import os

from datasets import load_dataset

path = "Emilia-YODAS/**/*.tar"  # Same for Emilia; replace "Emilia-YODAS/" with "Emilia/"

dataset = load_dataset(
    "amphion/Emilia-Dataset",
    data_files={"train": path},
    split="train",
    streaming=False,                          # download instead of streaming
    cache_dir="/workspace/Sougata/dataset_1/TTS_data/Emilia-YODAS",  # your target directory
    token=os.environ.get("HF_TOKEN")  # set: export HF_TOKEN=hf_xxx
)

print(dataset)
#print(dataset[0])
print(next(iter(dataset)))