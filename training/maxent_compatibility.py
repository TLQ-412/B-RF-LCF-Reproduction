"""Local, recorded elapid 1.0.3 compatibility repair; no installed files are edited."""
import numpy as np

def install_maxent_compatibility(experiment):
    import elapid.features as features

    def left_hinge(x, mn, mx):
        denominator = features.repeat_array(mx, mn.shape[-1], axis=1) - mn
        numerator = x - mn
        output = np.zeros(np.broadcast_shapes(numerator.shape, denominator.shape), dtype=float)
        np.divide(numerator, denominator, out=output, where=denominator > 0)
        return np.clip(output, 0, 1)

    def right_hinge(x, mn, mx):
        repeated_minimum = features.repeat_array(mn, mx.shape[-1], axis=1)
        denominator = mx - repeated_minimum
        numerator = x - repeated_minimum
        output = np.zeros(np.broadcast_shapes(numerator.shape, denominator.shape), dtype=float)
        np.divide(numerator, denominator, out=output, where=denominator > 0)
        return np.clip(output, 0, 1)

    features.left_hinge = left_hinge
    features.right_hinge = right_hinge
    original = experiment.make_baseline
    def make_baseline(model_name, y_train, seed, params=None):
        result = original(model_name, y_train, seed, params)
        if model_name == "MAXENT":
            result.model.set_params(random_state=seed)
        return result
    experiment.make_baseline = make_baseline
