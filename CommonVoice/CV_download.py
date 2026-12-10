
# Test code for connecting to Mozilla Data Collective API

from datacollective import download_dataset
from datacollective import load_dataset

# Download a dataset to your computer
dataset_path = download_dataset("cmqi6ss2y00guo507u3jsgp4i", download_directory="/workspace/Sougata/dataset_1/ASR_data/CV/Assamese/")

# Or load it directly in a Pandas DataFrame
# (if supported)
#dataset = load_dataset("cmqi6ss2y00guo507u3jsgp4i")
    