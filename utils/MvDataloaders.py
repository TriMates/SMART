import scipy.io as scio
import scipy.sparse as sp
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader


def _load_view_arrays(data, dataname):
    """Support both X1/X2/... fields and a MATLAB cell field X."""
    raw_views = []
    view = 0
    while f'X{view + 1}' in data:
        raw_views.append(data[f'X{view + 1}'])
        view += 1

    if view == 0 and 'X' in data:
        x_cell = data['X']
        if getattr(x_cell, 'dtype', None) == object:
            raw_views = [_unwrap_mat_array(v) for v in x_cell.ravel()]
        else:
            raw_views = [_to_dense_array(x_cell)]
        view = len(raw_views)

    if view == 0:
        keys = [k for k in data.keys() if not k.startswith('__')]
        raise ValueError(
            f"No views found in {dataname}. Expected X1, X2, ... or a cell field X, "
            f"but got keys: {keys}"
        )

    return raw_views


def _unwrap_mat_array(x):
    while isinstance(x, np.ndarray) and x.dtype == object and x.size == 1:
        x = x.item()
    return _to_dense_array(x)


def _to_dense_array(x):
    if sp.issparse(x):
        x = x.toarray()
    return np.asarray(x)


def _normalize_view_shape(x, n_samples):
    """Return a tensor-like array with samples on the first dimension."""
    x = _to_dense_array(x).squeeze()
    if x.ndim == 0:
        raise ValueError("View is scalar after loading. Please check the .mat data format.")
    if x.ndim == 1:
        x = x.reshape(n_samples, -1)
    elif x.shape[0] != n_samples and x.shape[-1] == n_samples:
        x = x.T

    if x.shape[0] != n_samples:
        raise ValueError(
            f"View sample size mismatch: got shape {x.shape}, expected first "
            f"dimension to be {n_samples}. If this is image data, reshape it "
            f"before passing it to the model."
        )

    if x.ndim == 3:
        # Grayscale image data often arrives as (N, H, W), while Conv2d expects
        # batched NCHW input: (N, 1, H, W).
        x = x[:, None, :, :]
    return x


def _preprocess_view(x, normalize='none'):
    if normalize == 'none' or x.ndim != 2:
        return x.astype(np.float32, copy=False)

    x = x.astype(np.float32, copy=False)
    if normalize == 'l2':
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        return x / np.maximum(norm, 1e-12)

    if normalize == 'standard':
        mean = x.mean(axis=0, keepdims=True)
        std = x.std(axis=0, keepdims=True)
        return (x - mean) / np.maximum(std, 1e-12)

    raise ValueError(f"Unknown normalize mode: {normalize}")


def Get_dataloaders(batch_size=128, path_to_data='./utils/DATA/', DATANAME='MNIST-Sobel.mat',
                    normalize='none'):
    """Load multi-view .mat data into a DataLoader.

    Supported formats:
      1. Separate fields: X1, X2, ..., Y
      2. MATLAB cell field: X with shape 1 x V or V x 1, plus Y
    """
    DATA = scio.loadmat(path_to_data + DATANAME)
    raw_views = _load_view_arrays(DATA, DATANAME)

    y = np.asarray(DATA['Y']).reshape(-1)
    size = len(y)
    print(f"Detected views: {len(raw_views)}")
    print(f"Y size: {size}")

    x_list = []
    view_dims = []
    for i, raw_view in enumerate(raw_views, start=1):
        X_i = _normalize_view_shape(raw_view, size)
        X_i = _preprocess_view(X_i, normalize=normalize)
        print(f"X{i}.shape: {X_i.shape}")

        view_dims.append(X_i.shape[1] if X_i.ndim == 2 else None)
        x_list.append(torch.from_numpy(X_i).float())

    cluster = np.unique(y)
    print('Cluster K: ' + str(len(cluster)))
    print('Normalize: ' + str(normalize))

    y_tensor = torch.from_numpy(y)
    dataset_args = x_list + [y_tensor]
    dataset = TensorDataset(*dataset_args)
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    return train_loader, len(raw_views), len(cluster), size, view_dims
