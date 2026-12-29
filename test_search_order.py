import unittest
from unittest.mock import patch

from utils import tool_search


class SearchOrderTest(unittest.TestCase):
    def test_rank_and_query_order_survive_reverse_completion(self):
        search = tool_search.Search()
        hits = [{"title": name, "link": name, "snippet": "example"}
                for name in ("top", "masked", "next")]
        params = {"query": ["first", "second"], "mask_url_list": ["masked"], "mask_entity_list": []}
        with patch.object(tool_search.requests, "post") as post, \
                patch.object(tool_search, "as_completed", lambda jobs: reversed(list(jobs)), create=True):
            post.return_value.json.return_value = {"organic": hits}
            result = search.call(params)

        first, second = result.split("\n=======\n")
        self.assertIn("'first'", first)
        self.assertIn("'second'", second)
        for block in (first, second):
            self.assertIn("1. [top]", block)
            self.assertIn("2. [next]", block)
            self.assertNotIn("masked", block)
