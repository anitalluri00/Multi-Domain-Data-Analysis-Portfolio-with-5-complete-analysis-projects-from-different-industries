import tempfile


PREBUILT_DATASETS = {
    "Finance": {
        "name": "Credit Card Fraud Detection",
        "key": "mlg-ulb/creditcardfraud",
        "description": "Detect unusual transaction patterns.",
        "icon": "account_balance",
        "table": "prebuilt_finance",
    },
    "Text and NLP": {
        "name": "Multidomain Sentiment Analysis",
        "key": "jeromeblanchet/multidomain-sentiment-analysis-dataset",
        "description": "Compare sentiment across text domains.",
        "icon": "text_fields",
        "table": "prebuilt_text_nlp",
    },
    "Environment": {
        "name": "Park Biodiversity Inventory",
        "key": "nationalparkservice/park-biodiversity",
        "description": "Explore species and ecosystem records.",
        "icon": "park",
        "table": "prebuilt_environment",
    },
    "Research": {
        "name": "IEEE Papers",
        "key": "neloybarman018/ieee-papers-abstract-and-keywords",
        "description": "Analyze academic abstracts and keywords.",
        "icon": "science",
        "table": "prebuilt_research",
    },
    "Education": {
        "name": "Academic Papers by Subject",
        "key": "arplusman/papers-by-subject",
        "description": "Study subject classifications and paper metadata.",
        "icon": "school",
        "table": "prebuilt_education",
    },
    "Computer vision": {
        "name": "Image Characteristics",
        "key": "grassknoted/multidomain-image-characteristics-dataset",
        "description": "Explore multidomain image characteristics.",
        "icon": "image",
        "table": "prebuilt_computer_vision",
    },
}


def download_kaggle_dataset(dataset_key: str) -> str:
    errors = []
    try:
        import kagglehub
    except ImportError as exc:
        errors.append(exc)
    else:
        try:
            return kagglehub.dataset_download(dataset_key)
        except Exception as exc:
            errors.append(exc)

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        path = tempfile.mkdtemp(prefix="prebuilt-kaggle-")
        api.dataset_download_files(dataset_key, path=path, unzip=True)
        return path
    except Exception as exc:
        errors.append(exc)

    raise RuntimeError(
        f"Unable to download Kaggle dataset {dataset_key!r} using either configured Kaggle client."
    ) from errors[-1]
