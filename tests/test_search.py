from app.search import combine, limit_per_document


def chunk(number, document=1):
    return {"id": number, "document_id": document}


def ids(chunks):
    return [c["id"] for c in chunks]


def test_combine_prefers_chunks_found_by_both_searches():
    by_meaning, by_words = [chunk(1), chunk(2), chunk(3)], [chunk(4), chunk(3)]
    assert ids(combine([by_meaning, by_words])) == [3, 1, 4, 2]


def test_combine_keeps_the_order_of_a_single_search():
    assert ids(combine([[chunk(3), chunk(1), chunk(2)]])) == [3, 1, 2]


def test_limit_makes_room_for_a_second_document_but_loses_nothing():
    chunks = [chunk(1), chunk(2), chunk(3), chunk(4, document=2)]
    assert ids(limit_per_document(chunks, 2)) == [1, 2, 4, 3]
    assert ids(limit_per_document(chunks, None)) == [1, 2, 3, 4]


def test_reranker_puts_the_answer_first():
    from app.rerank import rerank
    chunks = [{"id": 1, "text": "The office is open on Mondays."},
              {"id": 2, "text": "Cats sleep for about fifteen hours a day."}]
    assert ids(rerank("How long do cats sleep?", chunks)) == [2, 1]
    assert rerank("Anything?", []) == []
