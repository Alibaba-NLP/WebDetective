import atexit
import difflib
import gzip
import json
import logging
import os
import random
import re
import string
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from functools import lru_cache
from time import sleep
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from urllib.parse import unquote

# Third-party imports
import litellm
import mwparserfromhell
import nltk
import requests
import lmdb
import orjson
import requests
from litellm.exceptions import BadRequestError, APIError
from rapidfuzz import fuzz

# Local imports
from .prompt import JUDGE_PROMPT_GAIA
from .constant import CHECK_MODEL_PATH_LIST, NONTEMP_MODELS, REASONING_MODELS


os.environ["DEBUG_MODE"] = "false"
WIKI_URL_PREFIX = os.getenv("WIKI_URL_PREFIX", "https://en.wikipedia.org/wiki/")
WIKI_REQUEST_URL = os.getenv("WIKI_REQUEST_URL", "EMPTY")
WIKI_REQUEST_AUTH_TOKEN = os.getenv("WIKI_REQUEST_AUTH_TOKEN", "EMPTY")
WIKI_LMDB_PATH = os.getenv("WIKI_LMDB_PATH", "")
nltk.data.path.append(os.getenv("NLTK_DATA", "path/to/nltk_data"))

# 全局模型路径
CHECK_MODEL_PATH = os.getenv("CHECK_MODEL_PATH", "path/to/Qwen2.5-72B-Instruct")
CHECK_MODEL_ADDRESS = os.getenv("CHECK_MODEL_ADDRESS", "http://0.0.0.0:6002/v1")
CHECK_MODEL_APIKEY = os.getenv("CHECK_MODEL_APIKEY", "EMPTY")
# litellm._turn_on_debug()

if WIKI_LMDB_PATH:
    env = lmdb.open(WIKI_LMDB_PATH, readonly=True, lock=False, subdir=True, readahead=False, max_readers=32768)
    atexit.register(env.close)


def add_retries_with_fallbacks(timeout_seconds=60, cooldown_seconds=10, fallbacks=CHECK_MODEL_PATH_LIST):
    """
    Decorator that adds retry logic with model fallbacks and rate limiting.
    
    Args:
        timeout_seconds: Total timeout for all retry attempts (default: 60)
        cooldown_seconds: Cooldown period for rate-limited models (default: 10)
    
    The decorated function should accept kwargs with:
        - model: Primary model to use
        - fallbacks: List of fallback models (optional)
    """
    def decorator(f):
        def wrap(*args, **kwargs):
            response = None
            rate_limited_models = set()
            model_expiration_times = {}
            inappropriate_content_models = set()
            start_time = time.time()

            # Ensure 'model' is in kwargs and update fallbacks accordingly
            if 'model' in kwargs:
                user_model = kwargs['model']
                current_fallbacks = [user_model] + [m for m in fallbacks if m != user_model]
            else:
                raise ValueError("The 'model' argument must be provided in kwargs.")
            
            while response is None and time.time() - start_time < timeout_seconds:
                for model_candidate in current_fallbacks:
                    # Skip models that have inappropriate content errors
                    if model_candidate in inappropriate_content_models:
                        continue
                    
                    # Check if model is currently cooling down
                    if model_candidate in rate_limited_models:
                        if (
                            model_expiration_times.get(model_candidate)
                            and time.time() >= model_expiration_times[model_candidate]
                        ):
                            # Cooldown period has passed, remove from rate limited list
                            rate_limited_models.remove(model_candidate)
                        else:
                            # Model is still cooling down, skip it
                            continue
                    
                    try:
                        print(f"Making completion call with model: {model_candidate}")
                        kwargs['model'] = model_candidate
                        response = f(*args, **kwargs)
                        
                        if response is not None:
                            return response
                            
                    except KeyboardInterrupt:
                        raise KeyboardInterrupt
                    except (BadRequestError, APIError) as e:
                        print(f"Got Error {e} for model {model_candidate}")
                        # Check if it's an inappropriate content error
                        if "reduce the length of the messages" in str(e).lower():
                            print(f"exceed the length of the messages for model {model_candidate}")
                            return None
                        elif "inappropriate content" in str(e).lower():
                            print(f"Inappropriate content error for model {model_candidate}, adding to inappropriate content list")
                            inappropriate_content_models.add(model_candidate)
                            
                            # Check if all models have inappropriate content errors
                            if len(inappropriate_content_models) == len(fallbacks):
                                print(f"All models returned inappropriate content error, returning None")
                                return None
                            # Continue to try other models
                            continue
                        else:
                            print(f"Other BadRequestError for model {model_candidate}, treating as rate limit")
                            print(f"Traceback: {traceback.format_exc()}")
                            # Add model to rate limited list with cooldown for other bad request errors
                            rate_limited_models.add(model_candidate)
                            model_expiration_times[model_candidate] = time.time() + cooldown_seconds
                    except Exception as e:
                        print(f"Got exception {e} for model {model_candidate}")
                        print(f"Traceback: {traceback.format_exc()}")
                        
                        # Add model to rate limited list with cooldown
                        rate_limited_models.add(model_candidate)
                        model_expiration_times[model_candidate] = time.time() + cooldown_seconds
            
            # Timeout reached or all attempts failed
            error_msg = f"Failed to get response after {time.time() - start_time:.1f} seconds with models: {fallbacks}"
            print(error_msg)
            return None
            
        return wrap
    return decorator


class WikiURLMapper:
    """
    Wikipedia content mapper for mapping titles to URLs
    """
    
    def __init__(self, cache_size: int = 10000, only_english: bool = True):
        """
        Initialize the mapper
        
        Args:
            cache_size: Maximum cache size
            only_english: Whether to only process English titles
        """
        self.cache_map: Dict[str, Any] = {}
        self.cache_size = cache_size
        self.request_count = 0
        self.error_count = 0
        
        # Configure logging
        # Control whether to enable debug mode
        debug_mode = os.environ.get("DEBUG_MODE", "false").lower() == "true"
        log_level = logging.DEBUG if debug_mode else logging.INFO
        logging.basicConfig(level=log_level)
        self.logger = logging.getLogger(__name__)
    
        # Only support English titles
        self.only_english = only_english

    def _validate_input(self, title: str) -> bool:
        """Validate input title"""
        if not title or not isinstance(title, str):
            return False
        if len(title.strip()) == 0:
            return False
        if len(title) > 255:  # Title length limit
            self.logger.warning(f"Title too long: {len(title)} characters")
            return False
        if self.only_english and detect_lang_with_regex(title) != "en":
            return False
        return True

    def _manage_cache(self, title: str, saves: Any) -> None:
        """Manage cache size"""
        if len(self.cache_map) >= self.cache_size:
            # Delete oldest entry (simple FIFO strategy)
            oldest_key = next(iter(self.cache_map))
            del self.cache_map[oldest_key]
            self.logger.debug(f"Cache full, removed oldest entry: {oldest_key}")
        
        self.cache_map[title] = saves

    def _make_request_once(self, title: str, num_retries: int = 3) -> str:
        """
        Complete num_retries HTTP requests (including status code check, timeout, 429 retry logic, etc.),
        returns response.text (may be empty or "none").
        """
        if title in self.cache_map:
            self.logger.debug(f"Cache hit for title: {title}")
            content = self.cache_map[title]
        else:
            content = wiki_page_request(title, num_retries)
        
        if content == "none":
            self.logger.warning(f"Empty response for title: {title}")
        
        # Update cache
        self._manage_cache(title, content)

        return content

    def make_request(self, title: str, max_redirects: int = 10) -> str:
        """
        Public interface: Follow #REDIRECT until no more redirects, return final content.
        
        Args:
            title: Wikipedia title to request
            max_redirects: Maximum number of redirects to prevent infinite loops
        """
        # Normalize title
        title = title.strip().replace("_", " ")

        current = title
        visited_titles = set()  # Track visited titles to prevent circular redirects
        redirect_count = 0  # Redirect counter
        
        while True:
            # Check if this title has already been visited (prevent circular redirects)
            if current in visited_titles:
                self.logger.warning(f"Circular redirect detected: '{current}' already visited. Stopping to prevent infinite loop.")
                content = "none"
                break
            
            # Check if redirect count exceeded limit
            if redirect_count >= max_redirects:
                self.logger.warning(f"Maximum redirects ({max_redirects}) exceeded for title: '{title}'. Stopping to prevent infinite loop.")
                content = "none"
                break
            
            # Add current title to visited set
            visited_titles.add(current)
            
            content = self._make_request_once(current)
            # If content is marked as "none", return directly
            if content.lower() == "none":
                break

            # Check for #REDIRECT
            is_redirect = "#REDIRECT" in content and len(content) < 50
            if is_redirect:
                new_title = mwparserfromhell.parse(content).filter_wikilinks()[0].title.strip_code()  # Get first URL by default
                if not self._validate_input(new_title):
                    self.logger.warning(f"Invalid redirect title: {repr(new_title)}")
                    content = "none"
                    break

                self.logger.info(f"Detected redirect: '{current}' -> '{new_title}'")
                current = new_title
                redirect_count += 1
            else:
                break
        
        return content

    def map_title_to_urls(self, title: str) -> List[str]:
        """
        Map title to jump links
        """
        urls_with_evidence_list = self.map_title_to_urls_with_evidence(title)
        return [url for url, _ in urls_with_evidence_list]

    def map_title_to_urls_with_evidence(self, title: str) -> List[Tuple[str, str]]:
        """
        Map title to jump links and their evidence
        
        Args:
            title: Wikipedia title
            
        Returns:
            List[Tuple[str, str]]: List of (URL, evidence) tuples, empty list if failed
        """
        # Normalize title
        title = title.strip().replace("_", " ")

        # Input validation
        if not self._validate_input(title):
            self.logger.warning(f"Invalid title input: {repr(title)}")
            return []
        
        # Make request
        self.logger.debug(f"Fetching content for title: {title}")
        wikitext = self.make_request(title)

        # Parse wikitext and extract evidence
        urls_with_evidence_list = self._extract_urls_with_evidence(wikitext)
        
        return urls_with_evidence_list

    def _extract_urls_with_evidence(self, wikitext: str, use_llm: bool = True) -> List[Tuple[str, str]]:
        """
        Extract URLs and their corresponding evidence from wikitext
        """
        if wikitext.strip().lower() == "none":
            return []

        urls_with_fragments = {}
        urls_with_evidence = []
        wikicode = mwparserfromhell.parse(wikitext)
        sentences = nltk.sent_tokenize(wikicode.strip_code().strip())
        
        for link in wikicode.filter_wikilinks():
            target = str(link.title).strip()
            if target:
                url = WIKI_URL_PREFIX + target
                search_str = f"[[{target}|{str(link.text)}" if link.text else f"[[{target}"
                match = re.search(re.escape(search_str), str(wikicode))
                if match:
                    start = max(0, match.start() - 20)
                    end = min(len(wikicode), match.end() + 20)
                    fragment = mwparserfromhell.parse(
                        str(wikicode)[start:match.start()].split(']]', 1)[-1] + search_str + str(wikicode)[match.end():end].split('[[', 1)[0]
                    ).strip_code().strip()
                    parts = nltk.sent_tokenize(fragment)
                    try:
                        fragment = [part for part in parts if (str(link.text) if link.text else target) in part][0]
                    except Exception as e:
                        pass
                        # print(f"Error in nltk.sent_tokenize: {parts}")
                        # print(f"Saved fragment: {fragment}")
                    if url not in urls_with_fragments:
                        urls_with_fragments[url] = []
                    if fragment and fragment not in urls_with_fragments[url]:
                        urls_with_fragments[url].append(fragment)
                    wikicode = wikicode[match.end():]

        if use_llm:
            for url, fragments in urls_with_fragments.items():
                for fragment in fragments:
                    urls_with_evidence.append((url, fragment))
        else:
            for url, fragments in urls_with_fragments.items():
                for fragment in fragments:
                    for sentence in sentences:
                        if len(sentence) > 10 and check_entity_in_text(fragment, sentence):
                            urls_with_evidence.append((url, sentence))
                            break

        return urls_with_evidence


    def update_urls_with_evidence(self, urls: List[str], evidence_chain: List[str], num_retries: int = 3, fallbacks: List[str] = CHECK_MODEL_PATH_LIST) -> List[Tuple[str, str]]:
        """
        LLM-based evidence extraction method to extract complete contextual evidence around URLs
        """
        new_evidence_chain = []
        title_list = [extract_entity_from_url(url).strip().replace("_", " ") for url in urls][:-1]
        next_title_list = [extract_entity_from_url(url).strip().replace("_", " ") for url in urls][1:]
        ENHANCE_PROMPT = """You are given Context, Evidence, a Focusing entity, and an Excluded entity list. Decontextualize the given evidence by replacing all pronouns and context-dependent references with explicit, self-contained information. Add the minimal necessary information from the context to make the evidence complete while ensuring that no entities from the Excluded entity list are added or reintroduced during the decontextualization process. If the focusing entity appears in the evidence or is inferable from the context, keep it. Do not introduce any information that is not supported by the given context. Output only one concise sentence containing the enhanced evidence.
Example:
Entity: George Baker

Excluded entities: [Binita Borgohain,]

Current evidence: It starred George Baker and Binita Borgohain as leads.

Context: Chameli Memsaab (English: Madame Chameli) is a 1975 Indian Assamese romantic drama film directed by Abdul Majid. A love story set in a tea estate in Assam, between a British tea estate owner and local tea garden worker. It starred George Baker and Binita Borgohain as leads. The film is based on a short story by journalist and writer, Nirode Choudhury.

Enhanced evidence (be concise): Chameli Memsaab starred George Baker as a lead actor.

Now, finish the following task:
Entity: {entity}

Excluded entities: {excluded_entity_list} 

Current evidence: {evidence}  

Context: {context}  

Enhanced evidence (be concise):"""

        for title, next_title, evidence in zip(title_list, next_title_list, evidence_chain):
            wikitext = self.make_request(title)
            plain_text = mwparserfromhell.parse(wikitext).strip_code().strip()
            excluded_entity_list = next_title_list[next_title_list.index(next_title) + 1:]
            prompt = ENHANCE_PROMPT.format(context=plain_text, evidence=evidence, entity=next_title, excluded_entity_list=excluded_entity_list)
            # 调用LLM
            try:
                @add_retries_with_fallbacks(fallbacks=fallbacks)
                def _make_llm_request(model):
                    return litellm.completion(
                        base_url=CHECK_MODEL_ADDRESS,
                        api_key=CHECK_MODEL_APIKEY,
                        model="hosted_vllm/" + model if check_vllm_server(CHECK_MODEL_ADDRESS) else model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.3,
                        max_tokens=500,
                        timeout=300,
                        num_retries=num_retries,
                        enable_thinking=False if "qwen" in model.lower() else None,
                        drop_params=True,
                        # fallbacks=CHECK_MODEL_PATH_LIST
                    )
                
                response = _make_llm_request(model=CHECK_MODEL_PATH)
                
                content = response.choices[0].message["content"].strip()
                new_evidence_chain.append(content)
                # print(content)
                
            except Exception as e:
                # If LLM extraction fails, fall back to rule-based method
                self.logger.info(f"LLM extraction failed, falling back to rule-based method: {str(e)}")
                new_evidence_chain.append(evidence)

        return new_evidence_chain

    def get_stats(self) -> Dict[str, Any]:
        """Get statistics"""
        return {
            "cache_size": len(self.cache_map),
            "max_cache_size": self.cache_size,
            "request_count": self.request_count,
            "error_count": self.error_count,
            "error_rate": self.error_count / max(self.request_count, 1)
        }

    def clear_cache(self) -> None:
        """Clear cache"""
        self.cache_map.clear()
        self.logger.info("Cache cleared")


class RandomSelector:
    """Use uniform random to sort candidates (simplest Selector)."""
    def __init__(self, shuffle: bool = False):
        self.shuffle = shuffle

    def sort(self, urls: Sequence[Tuple[str, int]]) -> List[Tuple[str, int]]:
        result = list(urls)
        if self.shuffle:
            random.shuffle(result)
        return result


class LMSelector(RandomSelector):
    """
    Can connect to any large model to sort candidate URLs by relevance.
    """
    def __init__(self, model=CHECK_MODEL_PATH):
        self.model = model 

    def sort(self, urls: Sequence[Tuple[str, int]], query: str, ground_truth: str, max_tries: int = 5, fallbacks: List[str] = CHECK_MODEL_PATH_LIST) -> List[Tuple[str, int]]:
        """
        Call local vLLM service to sort candidate URLs by relevance.
        Score based on the relevance between URL-corresponding entities and target entities.
        """
        if not urls:
            return []
        if len(urls) == 1:
            return list(urls)
        
        # Mapping with evidence idx
        url2evidence = {url: evidence for url, evidence in urls}
        new_urls = [url for url, _ in urls]

        entities = []
        for idx, url in enumerate(new_urls, 1):
            ent = extract_entity_from_url(url) or url.split('/')[-1].replace('_', ' ')
            entities.append((idx, ent, url))

        entity_lines = "\n".join(f"{idx}. {ent}" for idx, ent, _ in entities)
        prompt_template = f"""
You are an expert entity-linking assistant.

## 1. Question
{query}

## 2. Answer
**{ground_truth}**

## 3. Candidate source entities
Below is a numbered list of candidate entities.  
{entity_lines}

## 4. Task
Re-rank the candidates **from MOST possible to LEAST possible** to find the answer to the question above.  
Think laterally; Don't restrict yourself to surface “relevance”.  

Return **only** a comma-separated list of the numbers in the new order (e.g. `3,1,4,2`).  
Do **not** output anything else.
""".strip()

        messages = [
            {"role": "user", "content": prompt_template.format(query=query, ground_truth=ground_truth, entity_lines=entity_lines)}
        ]

        for attempt in range(max_tries):
            try:
                @add_retries_with_fallbacks(fallbacks=fallbacks)
                def _make_completion(model):
                    return litellm.completion(
                        base_url=CHECK_MODEL_ADDRESS,
                        api_key=CHECK_MODEL_APIKEY,
                        model="hosted_vllm/" + model,
                        messages=messages,
                        temperature=0.6,
                        top_p=0.95,
                        timeout=300,
                        enable_thinking=False if "qwen" in model.lower() else None,
                        drop_params=True,
                    )
                
                resp = _make_completion(model=self.model)
                content = resp.choices[0].message["content"].strip()

                if all(ch.isdigit() or ch in {',', ' ', '\n'} for ch in content):
                    order = [
                        int(tok) for tok in content.replace("\n", ",").split(",") if tok.strip().isdigit()
                    ]
                else:
                    try:
                        order_urls = json.loads(re.search(r"\[.*\]", content).group(0))
                    except Exception:
                        order_urls = [
                            line.split(maxsplit=1)[-1].strip()
                            for line in content.splitlines()
                            if "http" in line
                        ]
                    # Map to numbers
                    url2idx = {u: idx for idx, _, u in entities}
                    order = [url2idx[u] for u in order_urls if u in url2idx]

                # If the number of parsed numbers equals the original URL count → success
                if len(order) == len(new_urls):
                    idx2url = {idx: url for idx, _, url in entities}
                    return [idx2url[i] for i in order]
            except Exception as e:
                if attempt == max_tries - 1:
                    print(f"VLLM server error: {e}")
                    break
                continue
        
        # Map back
        return [(url, url2evidence[url]) for url in list(new_urls)]


def iter_jsonl_dataset(filepath, skip_malformed=True):
    """
    Efficiently read large-scale jsonl files (supports .jsonl and .jsonl.gz), parse line by line into JSON objects.
    
    Args:
        filepath (str): File path.
        skip_malformed (bool): Whether to skip malformed lines (default skip).

    Yields:
        dict: JSON object parsed from each line.
    """
    open_func = gzip.open if filepath.endswith('.gz') else open
    with open_func(filepath, 'rt', encoding='utf-8') as f:
        for i, line in enumerate(f):
            try:
                yield json.loads(line.strip())
            except json.JSONDecodeError as e:
                if skip_malformed:
                    print(f"Skipping malformed line {i+1} in {filepath}: {e}")
                    continue
                else:
                    raise


def extract_entity_from_url(url):
    """
    从 Wikipedia URL 中提取实体名称
    
    Args:
        url (str): Wikipedia页面URL
    
    Returns:
        str: 实体名称
    """
    url = url.replace('_', ' ')
    if WIKI_URL_PREFIX in url:
        entity_raw = url.split('/wiki/')[-1]
        if "/" in entity_raw:
            return ""
        else:
            entity_name = unquote(entity_raw)
            return entity_name
    return ""


def ngram_jaccard(s1, s2, n=3):
    """Character-level similarity: no dictionary needed, cross-language robust"""
    def norm(s):
        # Remove most punctuation, keep alphanumeric and hyphens; compatible with multi-language Latin/extended characters
        s = re.sub(r"['']", "", s)
        s = re.sub(r"[^0-9A-Za-z\u00C0-\u024F\s-]", " ", s)
        s = re.sub(r"\s+", " ", s).strip().lower()
        return f" {s} "  # Keep spaces at both ends to help capture boundary n-grams
    a, b = norm(s1), norm(s2)
    Sa = {a[i:i+n] for i in range(len(a)-n+1)} if len(a) >= n else {a}
    Sb = {b[i:i+n] for i in range(len(b)-n+1)} if len(b) >= n else {b}
    inter = len(Sa & Sb)
    union = len(Sa | Sb) or 1
    return inter / union

def check_entity_in_text(entity, text, normalise=True, fuzzy_threshold=85):
    """
    检查实体是否出现在文本中，使用平衡的匹配策略
    
    Args:
        entity (str): 实体名称
        text (str): 要搜索的文本
        normalise (bool): 是否规范化
        fuzzy_threshold (int): 模糊匹配阈值 (0-100)，默认85
    
    Returns:
        bool: 实体是否在文本中
    """
    
    
    entity = entity.replace('_', ' ')

    if not entity or not text:
        return False
    
    if normalise:
        entity_norm = normalize_answer(entity)
        text_norm = normalize_answer(text)
    else:
        entity_norm = entity
        text_norm = text
    
    # 1. 检查完整匹配 - 最高优先级
    if entity_norm in text_norm:
        return True
    
    entity_words = entity_norm.split()
    text_words = text_norm.split()
    
    # 2. Check characteristic keywords of the entity
    # Extract characteristic words from entity (non-common words)
    stop_words = {'the', 'a', 'an', 'and', 'or', 'of', 'in', 'on', 'at', 'to', 'for', 'with', 'by'}
    
    # Get core identifier words of entity (usually proper nouns)
    entity_key_words = []
    for word in entity_words:
        if len(word) > 2 and word not in stop_words:
            # Proper nouns usually start with capital letters or are special names
            if word.istitle() or len(word) >= 4:
                entity_key_words.append(word)
    
    # 3. For entities with multiple keywords, check keyword combinations
    if len(entity_key_words) >= 2:
        # Check if multiple keywords appear in nearby positions in text
        key_word_positions = {}
        for key_word in entity_key_words:
            positions = []
            for i, text_word in enumerate(text_words):
                if fuzz.ratio(key_word, text_word) >= fuzzy_threshold:  # Allow slight spelling differences
                    positions.append(i)
            if positions:
                key_word_positions[key_word] = positions
        
        # If at least 2 keywords match
        if len(key_word_positions) >= 2:
            # Check if these keywords are relatively concentrated in text
            all_positions = []
            for positions in key_word_positions.values():
                all_positions.extend(positions)
            
            if all_positions:
                left, right = min(all_positions), max(all_positions)
                position_span = right - left + 1
                # If keyword span doesn't exceed 1.5 times entity length, consider it a match
                if position_span <= len(entity_words) * 1.5:
                    # Added: Window-level "full name similarity" secondary verification (general, no dictionary needed)
                    window_text = " ".join(text_words[left:right+1])
                    entity_full = " ".join(entity_words)

                    sim = ngram_jaccard(entity_full, window_text, n=3)
                    # Empirical threshold: ~0.45 can well distinguish false positives that "only match common words"
                    # You can fine-tune to 0.40~0.55 based on data distribution
                    if sim >= 0.45:
                        return True
    
    # 4. For single keyword entities or entities with special identifiers
    elif len(entity_key_words) == 1:
        key_word = entity_key_words[0]
        # Check if this keyword appears in text
        for text_word in text_words:
            if fuzz.ratio(key_word, text_word) >= fuzzy_threshold+5:  # Require higher match for single keywords
                return True
    
    # 4.5 Additional check: For all entities, check the first keyword (usually the most important identifier)
    if entity_key_words:
        primary_key = entity_key_words[0]  # First keyword is usually the primary identifier
        for text_word in text_words:
            if fuzz.ratio(primary_key, text_word) >= fuzzy_threshold+10:  # Require very high match for primary identifier
                return True
    
    # 5. For shorter entity names, use consecutive fragment matching
    if len(entity_words) <= 2:
        for i in range(len(text_words)):
            for j in range(i + 1, min(i + 3, len(text_words) + 1)):
                text_fragment = " ".join(text_words[i:j])
                similarity = fuzz.ratio(entity_norm, text_fragment)
                if similarity >= fuzzy_threshold:
                    return True
    
    # 6. Special case: Check if main parts of entity constitute main content of text
    # This mainly targets long entity names appearing in text in slightly different forms
    else:
        # Use token_set_ratio to check vocabulary set similarity
        similarity = fuzz.token_set_ratio(entity_norm, text_norm)
        if similarity >= fuzzy_threshold-5:  # Slightly lower threshold, but still require high match
            return True
    
    return False


def filter_samples_by_entity_rules(data_item, url_mapper: WikiURLMapper, max_workers: int = 50):
    """
    Filter samples by entity rules
    
    Rules:
    1. entity1 = last part of url
    2. entity2 is one of entity1's jump links
    3. entity1 appears in query/answer
    4. entity2 appears in query/answer
    5. entity2 is not equal to entity1
    6. entity2 is the direct object of QA's core intent
    7. Question deduplication
    
    Args:
        data_item (dict): Single data item
    
    Returns:
        list: List of (entity1, entity2) pairs that meet conditions
    """
    results = []
    
    # Extract basic information
    entity1_url = data_item.get('url', '')
    query = data_item.get('query', '')
    answer = data_item.get('answer', '')
    
    # Merge query and answer as search text
    search_text = f"{query} {answer}"
    
    # 1. Get entity1
    entity1 = extract_entity_from_url(entity1_url)
    if not entity1:
        return results
    
    # 2. Check if entity1 is in query/answer
    if not check_entity_in_text(entity1, search_text):
        return results
    
    # 3. Get entity1's jump links (entity2 candidates)
    entity2_url_list = url_mapper.map_title_to_urls(entity1)
    # Deduplicate URLs
    seen = set()
    unique_urls = []
    for url in entity2_url_list:
        if url and url not in seen:
            seen.add(url)
            unique_urls.append(url)

    # Extract entities, remove None and empty strings
    entity2_candidates = [
        (extract_entity_from_url(url), url)
        for url in unique_urls
    ]
    
    # 4. Check each entity2 candidate: is it in query/answer, is entity2 not equal to entity1, and is entity2 the direct object of QA's core intent
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_meta = {}
        
        for entity2, entity2_url in entity2_candidates:
            # ① First filter: entity2 appears in text, and is different from entity1, mutually exclusive
            if (check_entity_in_text(entity2, search_text) and
                not check_entity_in_text(entity2, entity1) and
                not check_entity_in_text(entity1, entity2)):
                
                # ② Asynchronously check if entity2 is the core intent object of QA
                future = executor.submit(
                    check_entity_relevance,
                    data_item['query'],
                    data_item['answer'],
                    entity2
                )
                future_to_meta[future] = {
                    'entity1'      : entity1,
                    'entity1_url'  : entity1_url,
                    'entity2'      : entity2,
                    'entity2_url'  : entity2_url,
                    'original_data': data_item
                }

        # ③ Collect results
        for future in as_completed(future_to_meta):
            meta = future_to_meta[future]
            try:
                if future.result() == "yes":
                    results.append(meta)
            except Exception as e:
                # If relevance errors, ignore this candidate
                print(f"Error in check_entity_relevance: {e}")
                pass
    # 5. Deduplicate by question in original_data
    seen_querys = set()
    unique_results = []
    for result in results:
        query = result['original_data']['query']
        if query not in seen_querys:
            seen_querys.add(query)
            unique_results.append(result)
    
    return unique_results


def detect_lang_with_regex(text: str) -> str:
    # Precompile regex for better performance
    zh_pattern = re.compile(r'[\u4e00-\u9fa5]')
    en_pattern = re.compile(r'[a-zA-Z]')

    """Use regex to detect language."""
    if not text:
        return "unknown"
        
    # re.findall returns a list of all matches
    zh_count = len(re.findall(zh_pattern, text))
    en_count = len(re.findall(en_pattern, text))

    if zh_count > en_count:
        return "zh"
    elif en_count > zh_count:
        return "en"

    if zh_count == 0 and en_count == 0:
        return "unknown"
    
    return "unknown"


def check_entity_relevance(question: str, answer: str, entity: str, max_tries: int = 5, fallbacks: List[str] = CHECK_MODEL_PATH_LIST) -> str:
    """
    Call local vLLM service to determine if entity is strongly related to QA's core intent.
    Returns "yes" or "no", or error message on failure.
    """

    # Define prompt
    prompt = '''You are given a question (Q), an answer (A), and an entity. Your task is to determine whether the entity is the core subject or object involved in the key action or relationship described in the QA pair, and whether the answer is unique (i.e., there is only one correct or specific answer) to the given question.

Output format:
Return only yes or no (lowercase, with no extra text).

Return yes only if all of the following are true:
1. The entity is the main entity being asked about — either the actor, subject, or direct object of the question’s core intent.
2. The entity is indispensable to the answer (i.e., without it, the question cannot be meaningfully answered).
3. The question has a unique or specific answer (i.e., not one of many plausible or open-ended answers).

Return no if:
1. The entity is only context, background, location, or time.
2. The entity appears in the answer but is not the main thing asked about.
3. The question can be answered meaningfully without knowing or referencing this entity.
4. The answer is not unique — e.g., one among many possibilities, vague, or open-ended for given question.

Illustrative example:
Q: Why did Burwell Boykin Lewis resign from his position in the United States House of Representatives?
A: He resigned to serve as the president of the University of Alabama in Tuscaloosa.
- Entity: United States House of Representatives → no
- Entity: University of Alabama → yes
Explanation: The question appears to be about the resignation from the House, but the real subject being asked about is the reason for resignation, which turns out to be the University of Alabama. That is the actual object of the transition, thus the core subject. Also, the answer is unique to this question.

Q: Which universities awarded Burwell B. Bell III honorary doctorate degrees?
A: University of Maryland, University College; Keimyung University, South Korea; and the University of Tennessee.
- Entity: Keimyung University → no
Explanation: Although entity "Keimyung University" is the core subject involved within this QA pair, the answer to the question is not unique, with three possible answers.

Q: In which year did Linda and Biff announce their engagement on ITV3?
A: 1996.
- Entity: "Biff Fowler" -> no
Explanation: Because the question's core intent is to identify the year of the engagement announcement, not to inquire about Biff himself. “Biff Fowler” is just one participant providing context; he isn’t the main subject of the query, nor is he indispensable to stating the answer (1996). While the answer is unique, the entity fails conditions 1 and 2, so the correct judgment is no.

Below is a new example. Please give your judgement with only "yes" or "no".
Q: {question}
A: {answer}
Entity: {entity}
'''.strip()

    messages = [
        {"role": "user", "content": prompt.format(question=question, answer=answer, entity=entity)}
    ]

    for attempt in range(max_tries):
        try:
            @add_retries_with_fallbacks(fallbacks=fallbacks)
            def _make_completion(model):
                return litellm.completion(
                    base_url=CHECK_MODEL_ADDRESS,
                    api_key=CHECK_MODEL_APIKEY,
                    model="hosted_vllm/" + model  if check_vllm_server(CHECK_MODEL_ADDRESS) else model,
                    messages=messages,  # type: ignore
                    temperature=0.6,
                    top_p=0.95,
                    max_tokens=10,
                    enable_thinking=False if "qwen" in model.lower() else None,
                    timeout=300,
                    drop_params=True,
                    # fallbacks=CHECK_MODEL_PATH_LIST
                )
            
            response = _make_completion(model=CHECK_MODEL_PATH)
            content = response.choices[0].message["content"].strip().lower()
            if content and (content in {"yes", "no"}):
                return content
            else:
                raise Exception("Content is not yes or no")
        except Exception as e:
            if attempt == max_tries - 1:
                print(f"VLLM server error: {e}")
                break
            continue

    return "VLLM server failed to response"


def check_direct_answerable(question: str, ground_truth: str, max_tries: int = 5, fallbacks: List[str] = CHECK_MODEL_PATH_LIST) -> str:
    '''
    Check if the answer is answerable to the question.
    '''

    # Define prompt
    prompt = '''Instruction: Write an accurate, engaging, and concise answer for the given question. Use an unbiased and journalistic tone.
Question: {question}
Answer (be concise and specific):
'''.strip()
    prompt = prompt.format(question=question)

    messages = [
        {"role": "user", "content": prompt}
    ]

    if os.path.basename(CHECK_MODEL_PATH) in NONTEMP_MODELS:
        temperature = None
        top_p = None
    else:
        temperature = 0.6
        top_p = 0.95

    if os.path.basename(CHECK_MODEL_PATH) in REASONING_MODELS:
        max_tokens = 1000
    else:
        max_tokens = 100

    for attempt in range(max_tries):
        try:
            @add_retries_with_fallbacks(fallbacks=fallbacks)
            def _make_completion(model):
                return litellm.completion(
                    base_url=CHECK_MODEL_ADDRESS,
                    api_key=CHECK_MODEL_APIKEY,
                    model="hosted_vllm/" + model if check_vllm_server(CHECK_MODEL_ADDRESS) else model,
                    messages=messages,  # type: ignore
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                    enable_thinking=False if "qwen" in model.lower() else None,
                    timeout=300,
                    drop_params=True,
                    # fallbacks=CHECK_MODEL_PATH_LIST
                )
            
            response = _make_completion(model=CHECK_MODEL_PATH)
            content = response.choices[0].message["content"]
            if content:
                if check_entity_in_text(ground_truth, content):
                    return "yes"
                else:
                    return "no"
            else:
                raise Exception("VLLM server empty response")
        except Exception as e:
            if attempt == max_tries - 1:
                print(f"VLLM server error: {e}")
                break
            continue

    return "VLLM server failed to response"


def validate_path_with_rag(query: str, evidence_list: List[str], ground_truth: str, max_tries: int = 5, fallbacks: List[str] = CHECK_MODEL_PATH_LIST) -> bool:
        """Use RAG to validate if path can correctly answer the question"""
        if not evidence_list:
            return False

        # Concatenate all evidence
        combined_evidence = "\n".join(f"{i+1}. {evidence}" for i, evidence in enumerate(evidence_list))    
        prompt = f"""You will receive several evidence passages. Base your answer **exclusively** on the facts stated in those passages—do **not** draw on parametric knowledge or any outside sources. You may perform logical reasoning, but only with the information explicitly provided.

Question: {query}

Evidence:
{combined_evidence}

Answer (concise and specific; if the evidence is insufficient, reply "Insufficient evidence"):"""

        if os.path.basename(CHECK_MODEL_PATH) in NONTEMP_MODELS:
            temperature = None
            top_p = None
        else:
            temperature = 0.6
            top_p = 0.95

        if os.path.basename(CHECK_MODEL_PATH) in REASONING_MODELS:
            max_tokens = 1000
        else:
            max_tokens = 100

        for attempt in range(max_tries):
            try:
                @add_retries_with_fallbacks(fallbacks=fallbacks)
                def _make_completion(model):
                    return litellm.completion(
                        base_url=CHECK_MODEL_ADDRESS,
                        api_key=CHECK_MODEL_APIKEY,
                        model="hosted_vllm/" + model  if check_vllm_server(CHECK_MODEL_ADDRESS) else model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=temperature,
                        top_p=top_p,
                        max_tokens=max_tokens,
                        enable_thinking=False if "qwen" in model.lower() else None,
                        timeout=300,
                        drop_params=True,
                        # fallbacks=CHECK_MODEL_PATH_LIST
                    )
                
                response = _make_completion(model=CHECK_MODEL_PATH)
                
                answer = response.choices[0].message["content"].strip()
                # print(answer)
                if answer:
                    if "Insufficient evidence" in answer.capitalize():
                        judgement = "Incorrect"
                    else:
                        judgement_prompt = JUDGE_PROMPT_GAIA.format(
                            question=query,
                            correct_answer=ground_truth,
                            response=answer
                        )
                        
                        # Check if answer contains ground truth
                        @add_retries_with_fallbacks(fallbacks=fallbacks)
                        def _make_judgement_completion(model):
                            return litellm.completion(
                                base_url=CHECK_MODEL_ADDRESS,
                                api_key=CHECK_MODEL_APIKEY,
                                model="hosted_vllm/" + model  if check_vllm_server(CHECK_MODEL_ADDRESS) else model,
                                messages=[{"role": "user", "content": judgement_prompt}],
                                temperature=temperature,
                                top_p=top_p,
                                max_tokens=max_tokens,
                                enable_thinking=False if "qwen" in model.lower() else None,
                                timeout=300,
                                drop_params=True,
                                # fallbacks=CHECK_MODEL_PATH_LIST
                            )
                        
                        response = _make_judgement_completion(model=CHECK_MODEL_PATH)

                        judgement = response.choices[0].message["content"].strip()
                        if judgement:
                            judgement = judgement.capitalize()
                        else:
                            raise Exception("VLLM server empty response")
                    
                    # print(judgement)
                    if "Correct" in judgement:
                        return True
                    else:
                        return False
                else:
                    raise Exception("VLLM server empty response")
                
            except Exception as e:
                if attempt == max_tries - 1:
                    print(f"VLLM server error: {e}")
                    break
                continue

        return "VLLM server failed to response"


def mask_wiki_content(wikitext: str, mask_entity_list: List[str], exclude_entity_list: List[str] = [], thoroughly: bool = True) -> str:
    """
    Mask the wiki content by removing the sentences that contain the target titles.
    """
    
    if wikitext.strip().lower() == "none":
        return ""

    # Normalize entity lists
    target_entity = mask_entity_list[-1]
    mask_entity_set = set(entity.lower().strip() for entity in mask_entity_list)
    exclude_entity_set = set(entity.lower().strip() for entity in exclude_entity_list)

    wikicode = mwparserfromhell.parse(wikitext)
    sentences = nltk.sent_tokenize(wikicode.strip_code().strip())

    # Collect linked display texts and surrounding fragments
    text_aliases = set(mask_entity_set)
    link_fragments = []

    for link in wikicode.filter_wikilinks():
        title = str(link.title).lower().strip()
        if title in mask_entity_set:
            # Add alias if display text exists
            if link.text:
                text_aliases.add(str(link.text).lower().strip())

            if not thoroughly:
                # Extract nearby text (context)
                search_str = f"[[{str(link.title)}|{str(link.text)}" if link.text else f"[[{str(link.title)}"
                match = re.search(re.escape(search_str), str(wikicode))
                if match:
                    start = max(0, match.start() - 20)
                    end = min(len(wikicode), match.end() + 20)
                    fragment = mwparserfromhell.parse(
                        str(wikicode)[start:match.start()].split(']]', 1)[-1] + search_str + str(wikicode)[match.end():end].split('[[', 1)[0]
                    ).strip_code().strip()
                    parts = nltk.sent_tokenize(fragment)
                    try:
                        fragment = [part for part in parts if (str(link.text) if link.text else str(link.title)) in part][0]
                    except Exception as e:
                        print(f"Error in nltk.sent_tokenize: {parts}")
                        print(f"Saved fragment: {fragment}")
                    if fragment and fragment not in link_fragments:
                        link_fragments.append(fragment)
                    wikicode = wikicode[match.end():]

    kept_sentences = []

    for sentence in sentences:
        if any(check_entity_in_text(exclude_entity, sentence) for exclude_entity in exclude_entity_set):
            sentence_lower = normalize_answer(sentence)
            target_lower = normalize_answer(target_entity)
            if target_lower in sentence_lower:
                pattern = re.compile(re.escape(target_entity), re.IGNORECASE)
                sentence = pattern.sub("", sentence)
            else:
                # fuzz match
                target_words = target_lower.split()
                if len(target_words) > 1:
                    if all(word in sentence_lower for word in target_words):
                        for word in target_words:
                            pattern = re.compile(r'\b' + re.escape(word) + r'\b', re.IGNORECASE)
                            sentence = pattern.sub("", sentence)
                else:
                    pattern = re.compile(r'\b' + re.escape(target_entity) + r'\b', re.IGNORECASE)
                    sentence = pattern.sub("", sentence)
            
            sentence = re.sub(r'\s+', ' ', sentence).strip()
            has_target = False
        else:
            if thoroughly:
                has_target = any(
                    check_entity_in_text(mask_entity, sentence)
                    for mask_entity in text_aliases
                )
            else:
                has_target = any(
                    check_entity_in_text(fragment, sentence)
                    for fragment in link_fragments
                )

        if not has_target:
            kept_sentences.append(sentence)

    return " ".join(kept_sentences)


def normalize_answer(s):
    """Lower text and remove punctuation, articles and extra whitespace."""
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def add_retries(f):
    def wrap(*args, **kwargs):
        max_retries = 5
        num_retries = 0
        while True:
            try:
                result = f(*args, **kwargs)
                return result
            except KeyboardInterrupt:
                raise KeyboardInterrupt
            except KeyError:
                raise KeyError
            except Exception as e:
                print("Error: ", traceback.format_exc(), "\nRetrying in ", num_retries * 2, "seconds")
                if num_retries == max_retries:
                    traceback.print_exc()
                    return {"completion": traceback.format_exc()}
                num_retries += 1
                sleep(num_retries * 2)
    return wrap


def get_parametric_sequence(gt_path: List[str], visited_path: List[str]) -> List[List[List[str]]]:
    '''
    Get the parametric sequence.
    '''
    if not gt_path or not visited_path:
        return []
    
    seq_dict = {gt_path[i]: gt_path[i + 1] for i in range(len(gt_path) - 1)}
    visited_set = set(visited_path)

    def all_intermediate_nodes_visited(start, end):
        curr = start
        while curr != end:
            if curr not in visited_set:
                return False
            curr = seq_dict.get(curr)
            if curr is None:
                return False
        return True

    output_list = []
    start_node = gt_path[0]

    for idx1 in range(1, len(gt_path) - 1):
        for idx2 in range(idx1 + 1, len(gt_path)):
            tmp_list = []
            tmp1 = gt_path[idx1]
            tmp2 = gt_path[idx2]

            if not all_intermediate_nodes_visited(start_node, tmp1):
                tmp_list.append([start_node, tmp1])

            while True:
                if not all_intermediate_nodes_visited(tmp1, tmp2):
                    tmp_list.append([tmp1, tmp2])

                if tmp2 == gt_path[-1]:
                    break

                tmp1 = tmp2
                tmp2 = seq_dict[tmp2]

            if tmp_list:
                output_list.append(tmp_list)

    return output_list


def check_vllm_server(model_address: str) -> bool:
    '''
    Check if the server is base on vLLM.
    '''
    # Method 1: Check address format - vLLM typically uses local addresses
    # Remove protocol if present (http:// or https://)
    clean_address = re.sub(r'^https?://', '', model_address)
    
    # Check if it contains typical vLLM address patterns
    vllm_patterns = [
        r'0\.0\.0\.0',      # 0.0.0.0
        r'127\.0\.0\.1',    # 127.0.0.1
        r'localhost',       # localhost
    ]
    
    # Check address format
    is_vllm_format = any(re.search(pattern, clean_address) for pattern in vllm_patterns)
    
    # Method 2: Try to check vLLM health endpoint (if it looks like vLLM format)
    if is_vllm_format:
        try:
            # Ensure the address has a protocol
            if not model_address.startswith(('http://', 'https://')):
                test_address = f"http://{model_address}"
            else:
                test_address = model_address
            
            # Remove any trailing path and add health endpoint
            base_url = re.sub(r'/v1.*$', '', test_address)
            health_url = f"{base_url}/health"
            
            # Try to access health endpoint (vLLM servers typically have this)
            response = requests.get(health_url, timeout=5)
            if response.status_code == 200:
                return True
        except (requests.RequestException, Exception):
            # If health check fails, still return True if format matches
            # because the server might be starting up or temporarily unavailable
            pass
    
    return is_vllm_format


@lru_cache(maxsize=32768)
def wiki_page_request(title: str, max_retries: int = 3, timeout: int = 30) -> str:
    '''
    Get the wiki page service content for a given title.
    
    Args:
        title (str): The title to query
        
    Returns:
        str: The content from the wiki service, or 'none' if not found
    '''
    content = None
    title = title.strip().replace(" ", "_")
    
    if WIKI_LMDB_PATH not in ("EMPTY", ""):
        print(f"Using LMDB service: {WIKI_LMDB_PATH}")
        try:
            with env.begin() as txn:
                val = txn.get(title.encode("utf-8"))
                content = str(orjson.loads(val)) if val else None
        except Exception as e:
            print(f"Error in LMDB service: {e}")

    elif (WIKI_REQUEST_URL not in ("EMPTY", "")) and (WIKI_REQUEST_AUTH_TOKEN not in ("EMPTY", "")):
        print(f"Using request service: {WIKI_REQUEST_URL}")
        headers = {
            "Content-Type": "application/json",
            "Authorization": WIKI_REQUEST_AUTH_TOKEN,
        }
        for attempt in range(max_retries):
            try:
                response = requests.post(WIKI_REQUEST_URL, headers=headers, data=title, timeout=timeout)  # Increased timeout

                if response.status_code == 200:
                    content = response.text.strip()
                    break

                elif response.status_code == 429:
                    wait_time = random.uniform(2, 4)  # Increased wait time
                    print(f"Rate limited, waiting {wait_time}s before retry {attempt+1}")
                    time.sleep(wait_time)
                # Other HTTP errors
                else:
                    print(
                        f"HTTP {response.status_code} for title '{title}': {response.text}"
                    )
                    time.sleep(1)  # Add delay for other HTTP errors
            except requests.exceptions.Timeout:
                print(f"Timeout on attempt {attempt+1} for title: {title}")
                time.sleep(2)  # Increased wait time

            except requests.exceptions.ConnectionError as e:
                print(f"Connection error on attempt {attempt+1}: {e}")
                time.sleep(3)  # Increased wait time
            except Exception as e:
                print(f"Unexpected error on attempt {attempt+1}: {e}")
                time.sleep(1)
    else:
        print(f"Using MediaWiki API service")
        for attempt in range(max_retries):
            try:
                response_dict = get_wikicode_raw(title, timeout=timeout)
                content = response_dict['wikicode']
                break
            except requests.exceptions.Timeout:
                print(f"Timeout on attempt {attempt+1} for title: {title}")
                time.sleep(2)  # Increased wait time
            except requests.exceptions.ConnectionError as e:
                print(f"Connection error on attempt {attempt+1}: {e}")
                time.sleep(3)  # Increased wait time
            except Exception as e:
                print(f"Unexpected error on attempt {attempt+1}: {e}")
                time.sleep(1)

    if content:
        webpage_code = mwparserfromhell.parse(content)  # Remove the card content
        for template in webpage_code.filter_templates():
            try:
                webpage_code.remove(template)
            except:
                pass
        webpage_content = str(webpage_code).split("== References ==")[0].split("==References==")[0].strip()  # Remove references links
        return webpage_content
    else:
        return "none"


def get_wikicode_raw(
    title: str,
    lang: str = "en",
    when_utc: Optional[Union[str, datetime]] = "2024-12-31T23:59:59Z",
    timeout: int = 60,
    user_agent: str = "MyResearchBot/1.0 (contact: maojia_song@mymail.sutd.edu.sg)"
) -> Dict[str, Any]:
    """
    Use the official MediaWiki API to fetch the wikitext (action=raw version) of a specified page at a given time.
    """
    headers = {"User-Agent": user_agent}
    api = f"https://{lang}.wikipedia.org/w/api.php"

    # 1. Handle timestamp
    rvstart = None
    if when_utc is not None:
        if isinstance(when_utc, datetime):
            if when_utc.tzinfo is None:
                when_utc = when_utc.replace(tzinfo=timezone.utc)
            rvstart = when_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        elif isinstance(when_utc, str):
            try:
                dt = datetime.fromisoformat(when_utc.replace("Z", "+00:00"))
                rvstart = dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            except Exception:
                rvstart = when_utc

    # 2. Get pageid
    r = requests.get(api, params={
        "action": "query",
        "format": "json",
        "titles": title,
        "redirects": 1
    }, headers=headers, timeout=timeout)
    r.raise_for_status()
    pages = r.json()["query"]["pages"]
    page = next(iter(pages.values()))
    if "missing" in page:
        raise ValueError(f"Page not found: {lang}.wikipedia.org - {title}")
    pageid = page["pageid"]
    normalized_title = page["title"]

    # 3. Get the nearest oldid before the specified time
    params_rev = {
        "action": "query",
        "format": "json",
        "prop": "revisions",
        "pageids": pageid,
        "rvlimit": 1,
        "rvprop": "ids|timestamp",
        "rvdir": "older",
    }
    if rvstart:
        params_rev["rvstart"] = rvstart

    r2 = requests.get(api, params=params_rev, headers=headers, timeout=timeout)
    r2.raise_for_status()
    revs = r2.json()["query"]["pages"][str(pageid)].get("revisions", [])
    if not revs:
        raise ValueError("No revision found before this time.")

    oldid = revs[0]["revid"]
    timestamp = revs[0]["timestamp"]

    # 4. Get the raw wikitext using action=raw
    raw_url = f"https://{lang}.wikipedia.org/w/index.php"
    r3 = requests.get(raw_url, params={"oldid": oldid, "action": "raw"}, headers=headers, timeout=timeout)
    r3.raise_for_status()
    wikicode = r3.text.strip()

    return {
        "title": normalized_title,
        "lang": lang,
        "pageid": pageid,
        "oldid": oldid,
        "timestamp": timestamp,
        "wikicode": wikicode,
    }


def has_duplicate_nodes(entity_title_list: List[str]) -> bool:
    """
    Check whether there are duplicate nodes in entity_title_list.
    Returns True if duplicates exist, otherwise returns False.
    """
    return len(entity_title_list) != len(set(entity_title_list))


def mask_with_underscore(original: str, masked: str) -> str:
    s = difflib.SequenceMatcher(None, original, masked)
    result = []
    for tag, i1, i2, j1, j2 in s.get_opcodes():
        if tag == 'equal':
            result.append(original[i1:i2])
        elif tag == 'replace' or tag == 'delete':
            result.append('_' * (i2 - i1))
        elif tag == 'insert':
            pass
    return ''.join(result)


if __name__ == "__main__":
    import time
    start_time = time.time()
    print(wiki_page_request("New_York_(state)"))
    end_time = time.time()
    print(f"Time taken: {end_time - start_time} seconds")