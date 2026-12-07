import numpy as np 
from setcover.instance import SetCoverInstance 

def greedy_naive(inst: SetCoverInstance) -> np.ndarray:
    """select candidate sets using naive weighted greedy"""

    #track which targets still need to be covered 
    uncovered = np.ones(inst.m, dtype=bool)
    selected = []
    # continue until every target is covered 
    while np.any(uncovered):
        best_candidate = -1 
        best_score = np.inf
        #examine every available cadidate 
        for candidate_index in range(inst.n):
            targets = inst.targets_of(candidate_index) #inst.targets_of --> retrieves the target indicies from the sparse coverage matrix 
            target_status = uncovered[targets]  # same as uncovered[[1, 2, 3]]
            gain = np.count_nonzero(target_status) # count newly covered targets 
            if gain == 0:
                continue 
            score = inst.costs[candidate_index]/gain
            if score < best_score:
                best_score = score 
                best_candidate = candidate_index
        if best_candidate == -1:
            raise ValueError("Unable to cover all targets.")
        selected.append(best_candidate)
        chosen_targets = inst.targets_of(best_candidate)
        uncovered[chosen_targets] = False 
    return np.array(selected, dtype=int)










