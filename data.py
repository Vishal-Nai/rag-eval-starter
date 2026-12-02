from datasets import Dataset, load_dataset

from config import DATASET, SPLIT


def load_squad() -> tuple[Dataset, list[str]]:
    """Return the QA rows and the list of unique passages.

    A passage's index in the returned list is its doc_id, which is how
    evaluation knows which passage is the correct one for each question.
    """
    ds = load_dataset(DATASET, split=SPLIT)
    passages = list(dict.fromkeys(ds["context"]))
    return ds, passages
