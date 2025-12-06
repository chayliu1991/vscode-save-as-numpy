from modelscope import snapshot_download
model_dir = snapshot_download(
    "facebook/bart-large-cnn", cache_dir="./bart_model")
