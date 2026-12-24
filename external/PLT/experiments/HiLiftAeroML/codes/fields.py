"""Scalar surface-pressure coefficient layout for the single-angle benchmarks."""


def field_names(c):
    if c['data']['target'] != 'Cp':
        raise ValueError('The HiLift benchmark predicts Cp')
    return ('Cp',)


def target_file(c):
    field_names(c)
    return 'cp.npy'


def unpack_queries(values, c):
    return values[..., :3], values[..., 3], values[..., 4]


def normalize_target(target, data):
    return target


def physical_prediction(prediction, data):
    return prediction.flatten()


def attach_case_metadata(data, info, c, device):
    # Cp is dimensionless and each model has fixed operating conditions.
    return None
