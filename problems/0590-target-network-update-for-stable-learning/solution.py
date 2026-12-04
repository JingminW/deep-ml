import numpy as np

def target_network_update(
    online_params: list,
    target_params: list,
    tau: float = 0.005,
    update_type: str = 'soft'
) -> list:
    """
    Perform target network parameter update.
    
    Args:
        online_params: List of numpy arrays representing online network weights
        target_params: List of numpy arrays representing target network weights
        tau: Soft update interpolation coefficient (0 < tau <= 1)
        update_type: 'soft' for gradual blending, 'hard' for direct copy
    
    Returns:
        List of updated target network parameter arrays
    """
    if update_type == "soft":
        for online, target in zip(online_params, target_params):
            target[:] = (1 - tau) * target + tau * online

    else:
        for online, target in zip(online_params, target_params):
            target[:] = online

    return target_params