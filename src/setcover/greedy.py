import numpy as np 
from setcover.instance import SetCoverInstance 
import heapq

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

def greedy_lazy(inst: SetCoverInstance) -> np.ndarray:
    """select candidate sets using lazy weighted greedy"""

    #track which targets still need to be covered
    uncovered = np.ones(inst.m, dtype=bool)
    selected = []
    heap = []

    #calculate the initial score for every candidate
    for candidate_index in range(inst.n):
        targets = inst.targets_of(candidate_index)
        gain = len(targets) #all targets are initially uncovered
        if gain == 0:
            continue
        score = inst.costs[candidate_index]/gain
        heap.append((score, candidate_index))

    #convert the list into a min heap
    heapq.heapify(heap)

    #continue until every target is covered
    while np.any(uncovered):
        if not heap:
            raise ValueError("Unable to cover all targets.")

        #retrieve the candidate with the lowest stored score
        old_score, candidate_index = heapq.heappop(heap)

        #recalculate the score based on the remaining uncovered targets
        targets = inst.targets_of(candidate_index)
        target_status = uncovered[targets]
        gain = np.count_nonzero(target_status)

        if gain == 0:
            continue

        score = inst.costs[candidate_index]/gain

        #check if the candidate is still the best after updating its score
        if not heap or (score, candidate_index) <= heap[0]:
            selected.append(candidate_index)
            uncovered[targets] = False
        else:
            #put the candidate back into the heap with its updated score
            heapq.heappush(heap, (score, candidate_index))

    return np.array(selected, dtype=int)








