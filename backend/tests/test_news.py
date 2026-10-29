"""Offline tests for headline relevance rules (no network)."""
from app.news_llm import _MARKET_WORDS, _about_other_company, _match_terms, _relevant


def test_match_terms_strip_generic_words():
    assert set(_match_terms("Reliance Industries Limited", "RELIANCE")) == {"reliance industries", "reliance"}
    assert "sbin" in _match_terms("State Bank of India", "SBIN")
    assert _match_terms("ETERNAL LIMITED", "ETERNAL") == ["eternal"]


def test_relevance_needs_whole_word():
    terms = _match_terms("ETERNAL LIMITED", "ETERNAL")
    assert _relevant("Emkay raises Eternal stock target to INR 420", terms)
    assert not _relevant("Eternally grateful: markets close flat", terms)


def test_non_finance_headlines_need_market_context():
    assert _MARKET_WORDS.search("Emkay raises Eternal stock target to INR 420")
    assert _MARKET_WORDS.search("Zomato Q3 Results: Eternal Board Meeting in January")
    assert not _MARKET_WORDS.search("The Eternal (Amorphis) Share Their New Single and Video")
    assert not _MARKET_WORDS.search('Marvelous shares "Special Discussion" videos for Eternal Anima')


def test_foreign_namesakes_need_indian_context():
    from app.news_llm import _INDIA_CONTEXT
    assert _INDIA_CONTEXT.search("Emkay raises Eternal stock target to INR 420")
    assert _INDIA_CONTEXT.search("Eternal shares jump 5% on NSE")
    assert not _INDIA_CONTEXT.search("Taiwan's Eternal Materials Posts NT$388 Million September Pretax Profit")
    assert not _INDIA_CONTEXT.search("Eternal Asia Supply Chain Management Ltd. Reports Earnings Results")


def test_look_alike_company_headlines_are_excluded():
    terms = _match_terms("Reliance Industries Limited", "RELIANCE")
    look = ["reliance power", "reliance infrastructure"]
    assert _about_other_company("Reliance Power shares on fire! stock jumps 9%", terms, "reliance industries", look)
    assert not _about_other_company("Reliance overtakes Tata Group to become India's biggest conglomerate", terms,
                                    "reliance industries", look)
    # Mentioning the full own name keeps the headline even if a look-alike is also named.
    assert not _about_other_company("Reliance Industries and Reliance Power both rise", terms, "reliance industries", look)
