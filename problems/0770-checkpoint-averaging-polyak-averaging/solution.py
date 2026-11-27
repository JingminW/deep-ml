import numpy as np

def average_checkpoints(checkpoints: list) -> dict:
    if not checkpoints:
        return {}

    averaged = {}

    for key in checkpoints[0]:
        parameters = [checkpoint[key] for checkpoint in checkpoints]

        averaged[key] = np.mean(parameters, axis = 0).tolist()

    return averaged
    