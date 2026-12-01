"""Runs one function over many items on a thread pool, with a progress bar."""
from concurrent.futures import ThreadPoolExecutor


def map_with_progress(function, items, description, num_threads):
    """Yields `function(item)` for each of `items`, in order, computed on
    `num_threads` worker threads. The caller stays on its own thread, so it can
    own resources the workers must not touch, such as the COLMAP database."""
    from tqdm import tqdm

    with ThreadPoolExecutor(max_workers=num_threads) as pool:
        yield from tqdm(pool.map(function, items), desc=description, total=len(items))
