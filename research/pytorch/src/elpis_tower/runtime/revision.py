def model_revision(model) -> tuple:
    """A cheap identity of every parameter and buffer: (name, object id, storage pointer, version counter,
    dtype, device, shape, requires_grad) plus the training flag. No tensor data is read.

    Detected: in-place operations through the parameter itself (PyTorch advances its version counter), replaced
    tensors, moves between devices or dtypes, reshapes, unfreezing, ``train()``. NOT detected: writes that bypass
    version tracking (``param.data.mul_(...)``, foreign views such as NumPy or DLPack aliases, raw storage
    access). Those need ``ContextSession.verify_digest``, which hashes every tensor and is therefore opt-in."""
    items = [(name, id(t), t.data_ptr(), t._version, t.dtype, str(t.device), tuple(t.shape), t.requires_grad)
             for name, t in (*model.named_parameters(), *model.named_buffers())]
    return (model.training, *items)

