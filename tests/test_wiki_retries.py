from unittest.mock import Mock, patch

import pytest
import requests

from utils.tool_search import Search


@pytest.mark.parametrize("attempts", [0, 2, 6])
def test_wiki_search_exhaustion_respects_attempt_budget(attempts):
    with patch("utils.tool_search.requests.post", side_effect=requests.Timeout) as post, \
            patch("utils.tool_search.time.sleep") as sleep:
        result = Search.wiki_search(None, "history", [], [], max_retries=attempts)
    assert "Wiki search Timeout" in result
    assert post.call_count == attempts
    assert sleep.call_count == max(0, attempts - 1)


def test_wiki_search_can_succeed_after_fifth_failure():
    response = Mock()
    response.json.return_value = {"organic": []}
    with patch("utils.tool_search.requests.post", side_effect=[requests.Timeout] * 5 + [response]), \
            patch("utils.tool_search.time.sleep"):
        result = Search.wiki_search(None, "history", [], [], max_retries=6)
    response.json.assert_called_once_with()
    assert "Timeout" not in result
