from setcover.instance import SetCoverInstance
from setcover.exact import solve_exact
from setcover.greedy import greedy_naive, greedy_lazy
from setcover.local_search import remove_redundant
from setcover.metrics import total_cost, is_feasible
import time
import psutil
from concurrent.futures import ProcessPoolExecutor

def run_algorithm(name, inst, time_limit) -> dict:
    if name == "exact":
        selected, status, lower_bound = solve_exact(inst, time_limit)
    elif name == 'greedy_naive':
        selected = greedy_naive(inst)
        status = 'ok'
        lower_bound = None
    elif name == "greedy_lazy":
        selected = greedy_lazy(inst)
        status = 'ok'
        lower_bound = None
    elif name == "greedy_lazy+removal":
        selected = remove_redundant(inst, greedy_lazy(inst))
        status = 'ok'
        lower_bound = None
    else:
        raise ValueError.add_note(f"Unknown algorithm:{name}")

    return {
            "cost": total_cost(inst,selected),
            "n_selected": len(selected),
            "feasible": is_feasible(inst, selected), "status":status,
            "lower_bound": lower_bound 
            }

def _worker(name, instance_path, time_limit) -> dict:
    inst = SetCoverInstance.load(instance_path)
    start = time.perf_counter()
    row = run_algorithm(name, inst, time_limit)
    row["time_s"] = time.perf_counter() - start
    mem_info= psutil.Process().memory_info()
    peak_bytes = getattr(mem_info, "peak_wset", mem_info.rss)
    row["peak_mem_mb"] =  peak_bytes / (1024 ** 2)
    return row

def run_isolated(name, instance_path, time_limit) -> dict : 
    with ProcessPoolExecutor(max_workers=1) as ex:
        return ex.submit(_worker, name, instance_path, time_limit).result()

