from typing import Callable

import numpy as np
from torch.nn import Module
from torch.nn.modules import activation
from tqdm import tqdm

Activation = Callable[..., Module]

def get_activation_fn(act: str) -> Activation:
    """
    Get the PyTorch activation function class based on a string name.

    Parameters
    ----------
    act : str
        Name of the activation function (e.g., 'relu', 'tanh').

    Returns
    -------
    Callable
        The PyTorch activation function class.

    Raises
    ------
    ValueError
        If the activation name is not recognized.
    """
    # get list from activation submodule as lower-case
    activations_lc = [str(a).lower() for a in activation.__all__]
    if (act := str(act).lower()) in activations_lc:
        # match actual name from lower-case list, return function/factory
        idx = activations_lc.index(act)
        act_name = activation.__all__[idx]
        act_func = getattr(activation, act_name)
        return act_func
    else:
        raise ValueError(f"Cannot find activation function for string <{act}>")

def compute_mfpt_matrix(vals: np.ndarray, minima: np.ndarray, lag: int = 1):
    """
    Compute Mean First Passage Time (MFPT) matrix between the given minima.

    Step 1: Construct an MSM from the trajectory data on state values
    defined by the given minima using lag time ``lag``.
    Step 2: Compute the MFPT matrix (in trajectory frame units, scaled by
    ``lag``) between the states defined by the minima. States that cannot
    reach a target state almost surely (e.g., reducible chains, absorbing
    traps, or unvisited states) receive ``np.inf``.

    Parameters
    ----------
    vals : numpy.ndarray
        Trajectory data of shape (n_samples, n_features).
    minima : numpy.ndarray
        Array of minima of shape (n_states, n_features).
    lag : int, optional
        Positive integer lag time (in frames) for the MSM (default: 1).

    Returns
    -------
    tuple
        Tuple containing transition counts, transition matrix, and the MFPT matrix.

    Raises
    ------
    ValueError
        If ``lag`` is not a positive integer >= 1.
    """
    assert vals.shape[1] == minima.shape[1], "Dimensionality of vals and minima must match."
    assert minima.shape[0] >= 2, "At least two minima are required to compute MFPT."
    if isinstance(lag, bool) or not isinstance(lag, (int, np.integer)) or int(lag) < 1:
        raise ValueError(f"'lag' must be a positive integer >= 1, got {lag!r}.")

    # Step 1: Assign trajectory points to states based on nearest minima
    traj_data = vals

    # Assign each point to the nearest minimum (state assignment)
    distances = np.linalg.norm(traj_data[:, None, :] - minima[None, :, :], axis=-1)
    state_assignments = np.argmin(distances, axis=-1)

    n_states = len(minima)
    lag_time = int(lag)

    # Build transition count matrix
    transition_counts = np.zeros((n_states, n_states))

    for t in tqdm(range(max(0, len(state_assignments) - lag_time)), desc="Computing transition counts"):
        i = state_assignments[t]
        j = state_assignments[t + lag_time]
        transition_counts[i, j] += 1

    # Convert to transition probability matrix
    raw_row_sums = transition_counts.sum(axis=1)
    safe_row_sums = np.where(raw_row_sums == 0, 1.0, raw_row_sums)
    transition_matrix = transition_counts / safe_row_sums[:, np.newaxis]

    # Step 2: Compute MFPT matrix (in trajectory frame units = lag_time * steps)
    # Use exact graph reachability so reducible/singular chains assign +inf to
    # states that cannot almost surely hit target state j instead of bogus values.
    mfpt_matrix = np.full((n_states, n_states), np.inf, dtype=np.float64)
    np.fill_diagonal(mfpt_matrix, 0.0)

    # Precompute reverse adjacency list for positive-probability transitions
    rev_adj = [[] for _ in range(n_states)]
    for u in range(n_states):
        if raw_row_sums[u] == 0:
            continue
        for v in range(n_states):
            if transition_matrix[u, v] > 0.0:
                rev_adj[v].append(u)

    for j in tqdm(range(n_states), desc="Computing MFPT matrix"):
        # 1. Backward BFS from j to find all states that have a positive-prob path to j
        can_reach_j = {j}
        stack = [j]
        while stack:
            curr = stack.pop()
            for prev_state in rev_adj[curr]:
                if prev_state not in can_reach_j:
                    can_reach_j.add(prev_state)
                    stack.append(prev_state)

        # 2. Any state with no path to j or zero outgoing probability is a trap/unreachable
        bad_states = {
            s for s in range(n_states)
            if s != j and (s not in can_reach_j or raw_row_sums[s] == 0)
        }
        # Any state that can reach a bad state without hitting j first has infinite MFPT
        cannot_hit_as = set(bad_states)
        bad_stack = list(bad_states)
        while bad_stack:
            curr = bad_stack.pop()
            for prev_state in rev_adj[curr]:
                if prev_state != j and prev_state not in cannot_hit_as:
                    cannot_hit_as.add(prev_state)
                    bad_stack.append(prev_state)

        good_states = [s for s in range(n_states) if s != j and s not in cannot_hit_as]
        if not good_states:
            continue

        # On good_states, spectral radius of P[G, G] < 1 so (I - P[G, G]) is nonsingular
        idx = np.array(good_states, dtype=int)
        A = np.eye(len(good_states), dtype=np.float64) - transition_matrix[np.ix_(idx, idx)]
        b = np.full(len(good_states), float(lag_time), dtype=np.float64)
        try:
            tau = np.linalg.solve(A, b)
            tau = np.where(np.isfinite(tau) & (tau >= 0.0), tau, np.inf)
            mfpt_matrix[idx, j] = tau
        except np.linalg.LinAlgError:
            mfpt_matrix[idx, j] = np.inf

    np.fill_diagonal(mfpt_matrix, 0.0)
    return transition_counts, transition_matrix, mfpt_matrix

def check_dict_contains_keys(d: dict,
                             required_keys: list,
                             no_error: bool = False):
    """
    Check if the provided dictionary contains the required keys.

    Parameters
    ----------
    d : dict
        Dictionary to check.
    required_keys : list
        List of required keys.
    no_error : bool, optional
        If True, returns False instead of raising a KeyError when keys are missing.

    Returns
    -------
    bool
        True if all keys are present, False otherwise (if `no_error` is True).

    Raises
    ------
    KeyError
        If required keys are missing and `no_error` is False.
    """
    missing_keys = [key for key in required_keys if key not in d]
    if missing_keys:
        if not no_error:
            raise KeyError(f"Dictionary is missing required keys: {missing_keys}")
        return False
    return True

def get_missing_keys(d: dict, required_keys: list):
    """
    Return a list of missing keys from the dictionary.

    Parameters
    ----------
    d : dict
        The dictionary to inspect.
    required_keys : list
        The list of keys to check for.

    Returns
    -------
    list
        List of keys from `required_keys` that are missing in `d`.
    """
    return [key for key in required_keys if key not in d]
