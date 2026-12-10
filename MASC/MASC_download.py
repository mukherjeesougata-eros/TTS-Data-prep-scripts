import argparse
import os


def main():
    parser = argparse.ArgumentParser(
        description="Download the MASC dataset into a specific directory."
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        required=True,
        help="Directory where everything (downloads, extracts, cache) will be stored.",
    )
    parser.add_argument(
        "--split",
        default="all",
        help="Dataset split to download (default: train).",
    )
    args = parser.parse_args()

    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    # Point every Hugging Face cache at the chosen directory *before* importing
    # datasets, so nothing is ever written to the default ~/.cache location.
    os.environ["HF_HOME"] = output_dir
    os.environ["HF_DATASETS_CACHE"] = os.path.join(output_dir, "datasets")
    os.environ["HF_HUB_CACHE"] = os.path.join(output_dir, "hub")

    from datasets import load_dataset

    masc = load_dataset(
        "pain/MASC",
        split=args.split,
        cache_dir=os.path.join(output_dir, "datasets"),
        token=os.environ.get("HF_TOKEN")  # set: export HF_TOKEN=hf_xxx
    )

    print(masc)
    print(f"Everything downloaded under: {output_dir}")


if __name__ == "__main__":
    main()
