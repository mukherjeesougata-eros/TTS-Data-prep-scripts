for L in Bengali Bodo Dogri Gujarati Hindi Kannada Kashmiri Konkani \
         Maithili Malayalam Manipuri Marathi Nepali Odia Punjabi Sanskrit \
         Santali Sindhi Tamil Telugu Urdu; do
  python extract_indicvoices_r.py --out-dir /workspace/Sougata/dataset_1/TTS_data/IndicVoices-R/ --subsets "$L"
done
