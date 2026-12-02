from ingest import chunk_words


def words(n: int) -> str:
    return " ".join(f"w{i}" for i in range(n))


def test_short_text_is_one_chunk():
    assert chunk_words(words(50), size=120, overlap=30) == [words(50)]


def test_no_words_are_lost():
    chunks = chunk_words(words(500), size=120, overlap=30)
    covered = {w for c in chunks for w in c.split()}
    assert covered == set(words(500).split())


def test_chunks_respect_size_and_overlap():
    chunks = chunk_words(words(500), size=120, overlap=30)
    assert all(len(c.split()) <= 120 for c in chunks)
    for prev, nxt in zip(chunks, chunks[1:]):
        assert prev.split()[-30:] == nxt.split()[:30]


def test_no_tiny_trailing_duplicate_chunk():
    # 120 words fit exactly in one chunk; a second chunk would only repeat the overlap.
    assert len(chunk_words(words(120), size=120, overlap=30)) == 1
