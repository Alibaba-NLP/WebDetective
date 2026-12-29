import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List
import random
import mwparserfromhell
import requests
from qwen_agent.tools.base import BaseTool, register_tool

from .process_utils import check_entity_in_text, extract_entity_from_url, wiki_page_request

WIKI_URL_PREFIX = os.getenv("WIKI_URL_PREFIX", "https://en.wikipedia.org/wiki/")
SEARCH_API_URL = os.getenv("SEARCH_API_URL", "http://google.serper.dev/search")
RETRIEVAL_SCENE = os.getenv("RETRIEVAL_SCENE", "site:en.wikipedia.org")
SERPER_API_KEY = os.getenv("SERPER_API_KEY", "YOUR_SERPER_API_KEY")
_SENT_SPLIT = re.compile(r'(?<=[。！？!?\.…])\s*')


@register_tool("search", allow_overwrite=True)
class Search(BaseTool):
    name = "search"
    description = "Performs batched wiki searches: supply an array 'query'; the tool retrieves the top 10 related URLs and their snippets for each query in one call."
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Array of query strings. Include multiple complementary search queries in a single call.",
            },
        },
        "required": ["query"],
    }

    def _wiki_findtext(self, url: str, mask_entity_list: List[str], max_retries: int = 3, thorough: bool = False) -> List[str]:
        """
        Read webpage content using Wiki service.
        
        Args:
            url: The URL to read
            
        Returns:
            str: The webpage content or error message
        """
        if not thorough:
            return mask_entity_list

        data = extract_entity_from_url(url).strip()
        for attempt in range(max_retries):
            try:
                webpage_content = wiki_page_request(data, max_retries)
                text_list = []
                for link in mwparserfromhell.parse(webpage_content).filter_wikilinks():
                    if str(link.title).strip() in mask_entity_list:
                        if link.text:
                            text_list.append(str(link.text).strip())
                return list(set(text_list) | set(mask_entity_list))
            except Exception as e:
                print(f"[Search] Error processing title '{data}': {str(e)}")
                time.sleep(2)    
                if attempt == max_retries - 1:
                    return []


    def wiki_search(self, query: str, mask_url_list: List[str], mask_entity_list: List[str], rows=10, max_retries: int = 5, max_workers: int = 10) -> str:
        headers = {
            "Content-Type": "application/json",
            'X-API-KEY': SERPER_API_KEY,
        }
        payload = {
          "q": RETRIEVAL_SCENE + " " + query,
          "num": rows,
          "extendParams": {
              "country": "en",
              "page": 1,
          },
        }

        for i in range(max_retries):
            try:
                response = requests.post(SEARCH_API_URL, headers=headers, json=payload, timeout=60)
                response.raise_for_status()
                break
            except Exception as e:
                print(f"[Search] Error processing request for '{query}': {str(e)}")
                time.sleep(random.uniform(1, 2))

                if i == 4:
                    return (
                        f"[Search] Wiki search Timeout, return None. Please try again later."
                    )
                continue

        result = response.json()
        if result.get("organic") and len(result["organic"]) > 0:
            web_snippets = []
            idx = 0
            try:
                # Filter docs that are not in mask_url_list
                valid_docs = []
                for doc in result["organic"]:
                    if not (doc['link'].strip() in mask_url_list):
                        valid_docs.append(doc)
                
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    future_to_doc = {
                        executor.submit(self._wiki_findtext, doc['link'], mask_entity_list): doc 
                        for doc in valid_docs
                    }
                    
                    # Submit concurrently, then keep the provider ranking after filtering.
                    for future, doc in future_to_doc.items():
                        try:
                            mask_text_list = future.result()
                            idx += 1
                            snippet = " ".join([
                                sent for sent in _SENT_SPLIT.split(doc['snippet'])
                                if not any(check_entity_in_text(mask_text, sent) 
                                for mask_text in mask_text_list)
                            ])
                            
                            redacted_snippet = snippet.replace("Your browser can't play this video.", "")
                            web_snippets.append(
                                f"{idx}. [{doc['title']}]({doc['link']})\n{redacted_snippet}...(Visit for details)"
                            )
                        except Exception as e:
                            print(f"[Search] Error processing doc {doc.get('title', 'unknown')}: {str(e)}")
                            continue
                
                content = (
                    f"[Search] A Wiki search for '{query}' found {idx} related URLs, please visit any URL if needed for more details:\n\n## Web Results\n"
                    + "\n\n".join(web_snippets)
                )
            except:
                content = f"[Search] No related URLs found for '{query}'. Try with another possible query."
        else:
            content = f"[Search] Not successful request for '{query}'. Try with new query, or again later."
        
        
        return content

    def call(self, params: Dict, **kwargs) -> str:
        assert RETRIEVAL_SCENE is not None, (
            "Please set the RETRIEVAL_SCENE environment variable."
        )
        try:
            query = params["query"]
            mask_url_list = params["mask_url_list"]
            mask_entity_list = params['mask_entity_list']
        except:
            return "[Search] Invalid request format: Input must be a JSON object containing 'query' field"

        if isinstance(query, str):
            query = [query]
        response = []
        assert isinstance(query, List)
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = {executor.submit(self.wiki_search, q, mask_url_list, mask_entity_list): q for q in query}
            for future in futures:
                try:
                    response.append(future.result())
                except Exception as e:
                    print(f"[Search] Error fetching {futures[future]}: {str(e)}")
                    response.append("[Search] Not successful request for '{query}'. Try with new query, or again later.")
        response = "\n=======\n".join(response)

        # print(f'Search Length {len(response)}; Search Content {response}')
        return response.strip()
